# InTooDeep (engram-graft)

[English](README.md) | [日本語](README.ja.md)

**InTooDeep は、言語モデルが次のトークンを選ぶ直前に、別のモデルが持つ Engram 辞書を参照する仕組みです。**
`engram-graft` コマンドを使って、辞書の抽出、トークナイザー間の対応付け、アダプターの学習、3 条件での評価を行えます。
主要部分は Rust と CUDA で実装しました。
学習済みのアダプターは、[Python ファイル 1 本](scripts/vllm_epca_hook.py)で PyTorch、Transformers、または eager 実行の vLLM ワーカーに取り付けられます。

基準とした組み合わせでは、約 1,966 億パラメーターの $N$-gram 辞書を持つ **DeepSeek V4.1 Flash** をドナーとし、**Hy4.1 Flash** を移植先とします。
両者はトークナイザー、隠れ状態の次元、固有の記憶層、混合エキスパート（MoE）のルーター構成が異なります。
**EPCA v2.1** の正式名称は *Episodic Prompt + Local Engram Cross-Attention* です。
両モデルの本体を固定し、外付けのアダプターだけを学習します。

[ビルドとテスト](#ビルドとテスト) ／ [学習の準備と実行](#学習の準備と実行) ／ [アダプターの取り付け](#アダプターの取り付け) ／ [3 条件での評価](#3-条件での評価) ／ [基準実験の結果](#基準実験の結果)

## EPCA v2.1 から v4.0（先行想起バンク B₀）、v5.1（後半疎 MLA 仮想記憶 KV）への進化

既定の **v2.1** は第 13 層の入力を読み取ります。
**v3.1** は 3 層（Hy4.1 Flash では L11/21/31）の入力を読み取り、各層でトークンごとに RMS が 1 になるよう正規化します。
この 3 つの入力を別々に射影し、記憶バンクのキーを作るときだけ使います。
プロンプトを検索するクエリと各ヘッドのゲートは、正規化済みの最終隠れ状態 `final_h` だけから計算します。
検索は 1 回で済み、`<think>` 内の生成中に中間層の状態が変化しても、その変化がクエリに直接入りません。

**プロンプトバンク**（`B_P`）のキーは、3 層の射影とドナー 2 か所のキー射影に `b_K` を加え、ヘッドごとに RMS 正規化して `gamma_K` を掛けたものです。
位置バイアスは、プロンプト末尾からの距離 `max(0, prompt_len - 1 - q)` を 0、1、2、4、8、16、32、64 で始まる 8 区間に分け、ヘッドごとに学習します。
`prompt_len` が 0 または未指定の場合は、現在のクエリからの距離 `t - q` を使います。
参照できる範囲は生成位置からの距離で決まり、4 ヘッドは 2 トークン以上前、残る 4 ヘッドは現在位置までを参照します。
どのヘッドにも、値がゼロの学習可能な空シンクがあります。

v3.1 では起動時に `W_corr = W_LM × W_out` を計算しておきます。
補正時にはこの行列（語彙数 × 512）を使い、`g_t × W_corr × mix_t` を直接求めます。
CUDA 12.4 以降の条件付きグラフでは、1 トークンずつ生成するとき、ゲートが閉じていれば GPU 側でこの射影を省きます。
本体は従来どおり元のロジットを計算します。

### 思考中の語句を回答に使う設定

`rho_cap` を正にすると、**推論バンク**（`B_R`）に、思考中に確定したトークンから取り出したドナーの正規化 ID 列を最大 64 件保存します。
プロンプトに出たものと重複を除き、直近の候補を残しながら 4-gram、3-gram、2-gram の順に優先します。
最初の 64 トークンが確定した時点、以後 128 トークンごと、最後に `</think>` で参照先を更新します。
投機デコードで棄却した分は残りません。

各ヘッドは推論バンクの検索結果に `cap × sigmoid(W_rho x + b_rho)` を掛けて加えます。
バンクが空なら加算はゼロで、`rho_cap=0` なら候補の選択も検索も省きます。
思考中の倍率 `think_scale` は既定で 0.75、回答中の倍率 `answer_scale` は 1 です。
思考中の閾値 `think_tau` は通常の閾値、上限 `think_rho_cap` は回答時の半分を使います。
これらの値と更新間隔（`first_refresh`、`refresh_every`）は CUDA のプロファイルの `phases` または Python の取り付け時の引数で変更できます。

### EPCA v3.2 の二つの検索経路（Ecphoric Dual-Pathway）

**v3.2** は、v3.1 の非対称マルチタップ、思考と回答の二段階で使う `B_P + B_R`、事前計算した `W_corr` を引き継ぎます。さらに、現在の入力に続くパターンをドナー辞書から直接補う経路を復活させました。次のトークン `t+1` を予測するとき、接尾辞 `s_t` は**現在のトークン t まで**を含みます。最初の予測ではプロンプトの末尾が `t` です。確定済みの接頭辞と候補自身の祖先をたどり、正規化したドナー ID を最大 4 個集めます。境界記号で履歴を切り、2 サイトの 2・3・4-gram から埋め込み `e_t` を取得します。

```text
k_L = RMSNorm(W_K e_t, gamma_K_L)
m_L = RMSNorm(W_V_L [F0 e_t,0 || F1 e_t,1], gamma_V_L)
gamma_t,h = keep_t * sigmoid(dot(q_P,t,h, k_L,t,h) / sqrt(64) + b_L,h)
lambda_L = sigmoid(lambda_L_logit)
m_t = m_P,t + rho_t * m_R,t + (local_scale * lambda_L * gamma_t) * m_L,t
```

`W_K e_t` は両サイトの射影の和、`||` は値の連結を表します。RMSNorm はヘッドごとに 64 次元で計算します。局所経路はプロンプト用クエリを共有し、過去の局所 K/V を保持しません。思考中も回答中も、この経路のために中間層の入力を取り直す必要はありません。`local_scale=0` では局所検索と集約を省略し、共有部分の重みが同じ v3.1 とビット単位で一致します。合成後の補正にもマージンの上限と特殊トークンの保護が適用されます。

### EPCA v3.3 と v4.0（二段有用性ゲートと未出現語句の先行想起バンク B₀）

**v3.3** では単一のマージン閾値に代わり、広めの外枠マージン（$\tau = 3.75$）の内側に「知識要求度と検索整合性を判定する学習型ゲート（$\theta = 0.50$）」を置いた**二段有用性ゲート**を導入しました。計算・コード・文字配置の安全性を保ったまま、ベースモデルが誤答に自信を持っていた事実問題（$2.40 \le M_t < 3.75$）も救済できるようになり、未見文書の非局所固有名詞先頭（`entity_start_nonlocal`）正解率が **50.14%**（v3.2）から **53.84%** へ向上しました。

**v4.0** は、$N$-gram 辞書の本質的な制約だった「すでに出現した語句からしか記憶を引けない壁」を突破します。プロンプトの Prefill 完了時点で、マルチタップの意味要約（`L11/21/31 + final_h`、$4H \to 128$ 次元正規化）から Fit 分割のみで有用性をマイニングした **16,384 件**のドナー語句インベントリを一括照合（GPU 実測 **0.084 ms**）し、**まだ文章中に一度も登場していない関連ドナー $N$-gram 上位 $K$ 件（$K=16$）** を 1,966 億パラメータ辞書から先行取得して独立した**先行想起バンク `B₀`**（信頼度上限 `rho_0_cap = 0.25`）を構築します。思考開始時点から `B_P`・`B_R`・局所補完と並列に追加通信ゼロで参照できます。

### EPCA v5.1（後半疎 MLA 位置非依存・仮想記憶 KV と Philox 共有 Gumbel 投機結合）

**v4.0** が最終出力層でのロジット補正を担うのに対し、**v5.1**（[`cuda/epca_vmem_v5.cuh`](cuda/epca_vmem_v5.cuh)・[`cuda/epca_v5_train.cu`](cuda/epca_v5_train.cu)、形式 `epca-vmem-v50-f32-le-row-major`）は、前半 `L0..36` の MoE ルーターと 64K Prefix KV キャッシュを 1 ビットも汚さないまま、**後半のグローバル疎 MLA 層（`L37`・`L41` およびドラフト `dfly.3`・`dfly.4`）に仮想記憶カプセルを提示し、記憶や解法フレームを参照しながら推論させる**仕組みです。

1. **Decoupled RoPE ゼロ固定による位置減衰なし仮想カプセル（`k_R = 0`）**：MLA の吸収済みクエリ `aq`（576 要素＝内容 512 ＋ RoPE 64）のうち内容 512 次元のみと内積を取るため、`<think>` が何千トークン伸びても距離減衰せず、CUDA Graph 内の `DeviceState` サイドバッファから追加通信ゼロで読み出せます。
2. **希釈ゼロの独立 Null-Sink Softmax と相対 L2 ノルム制限**：ベース MLA の Softmax 分母には混ぜず、各ヘッドが独立した空シンク閾値 $b_{\mathrm{sink},h}$ で開閉し、加算量も元の MLA 出力ノルムの $\rho_h$ 倍以下に制限することで、算術・文字配置の無退行（`dress27` `16/16`）を構造的に保証します。
3. **`Skill Engram`・`Dream at L37 / Compile at L41`・共有 Gumbel 投機結合**：コホート中心化したクエリ鍵と MLA Attention 差分値、Cholesky 双対リッジ初期化の Hindsight InfoNCE 検索器（$12{,}288 \to 128$）、クラスタ SVD 直交化した解法フレーム（`Skill Engram`）、`L37` での反クリシェ Gumbel-MMR 連想カプセル（`CreativePrimitive`）と `L41 + dfly.4` でのスキーマロック（`SchemaLock`）、およびランク 16 の DFly Race Adapter を同時学習します。さらに日常の確率サンプリング（$T > 0, \text{top\_p} = 1$）では、`gumbel_race::perturb` がドラフトとターゲットで同一の非重複 `Philox2x32-10` Gumbel 乱数流（`2 * (token + 1)`）を共有することで、本体の出力分布を 1 ビットも変えずに `T=0.9` の投機受理率を **48.8%** まで引き上げます。

## 出力直前に辞書を参照する理由

川の名前を含む質問を例に考えます。
名前に対応するサブワードが現れるのは、質問を読み込む位置 $q$ です。
回答を書き始める位置 $t$ では、直前のトークンが `<think>` の終了タグだけかもしれません。
そこで直近の文字列だけを引いても、川の名前にはたどり着けません。

ドナーのベクトルを中間層の残差に加える方式 $h'_\ell=h_\ell+\Delta h_\ell$ には、次の 3 つの難点があります。

1. **位置を隔てた情報の伝達**。移植先は、外部から加わった信号を数十層にわたって位置 $q$ から $t$ まで運ぶようには学習していません。
2. **固有の記憶層やルーターへの干渉**。正規化後のクエリが少し変わるだけで、固有の Engram ゲートの開き方や、後続の MoE が選ぶ上位 $K$ 個のエキスパートが変わり得ます。
3. **確信度を判断する情報の不足**。中間層では最終出力の 1 位と 2 位の差が分からず、もともと正解できた問題を取りこぼす場合があります。

EPCA は、中間層の入力を読み取り、ドナーの検索結果とともに本体の外にある記憶バンクへ保存します。
最終層で正規化した隠れ状態から、このバンクを検索します。
元の `lm_head` が出したロジットを確認してから、サンプリングの前に補正するかどうかを決めます。

```mermaid
flowchart LR
    subgraph Target["移植先 LLM 本体（全 42 層＋固有 Engram を完全非改変で固定）"]
        TokB["入力と生成のトークン x_{1..t}"] --> Tap["中間層の読み取り専用タップ h_{tap,q}"]
        Tap --> FinalH["最終層 正規化出力 h_{final,t}"]
        FinalH --> BaseLogits["本来のロジット z_t^base = W_lm_head · h_{final,t}"]
    end
    subgraph Donor["ドナー Engram（約 2,000 億パラメータ辞書 ＋ 学習済み W_V）"]
        TokB --> LUT["UTF-8 文字境界 16B サブワード変換 LUT"]
        LUT --> Hash["2/3/4-gram マルチヘッド辞書参照 e_q"]
        Hash --> DeCol["ドナー W_V と共通語彙による射影"]
    end
    Tap --> Bank["外部エピソード記憶バンク {K_q, V_q}_{q <= t} ＋ 空シンク Ø"]
    DeCol --> Bank
    FinalH --> XAttn["距離バケット付き因果 Cross-Attention"]
    Bank --> XAttn
    BaseLogits --> Margin["マージンゲート M_t = z_(1) - z_(2) >= τ なら Δz_t = 0"]
    XAttn --> Fuse["Δz_t = g_unc(M_t) · g_mem(t) · (W_lm_head · Δh_t)"]
    Margin --> Fuse
    BaseLogits --> Out["最終ロジット z_t = z_t^base + Δz_t"]
    Fuse --> Out
```

### 入力トークンからロジット補正まで

1. **UTF-8 の文字境界を守ります。** 移植先のトークン ID ごとに、ドナーの BPE で得た正規化 ID を末尾から最大 4 個、16 バイトの変換表（LUT）に収めます。
   特殊トークン、途中で切れた文字、元のバイト列に戻せない符号化に出会うと、そこまでの履歴を切ります。
   逐次生成での更新量は 1 トークン当たり $O(1)$ です。
   木構造の投機デコードでは、確定済みの接頭辞と自分の祖先だけを参照するので、隣の枝の履歴は混ざりません。
2. **ドナーの特徴を取り出します。** 新しい順に並べた ID に層ごとの奇数の乗数を掛け、排他的論理和を順に取ります。
   2、3、4-gram の各結果について、8 個の素数でそれぞれ剰余を求めます。
   選んだ FP8 の行を UE8M0 スケールで復元し、ドナーが学習済みの $W_V$ でハッシュ衝突の影響を抑えます。
   シャッフル条件では各ヘッド内で参照行を一定量ずらし、必ず別の行を引きます。
3. **共通語彙で出力空間を対応付けます。** 共通のバイト列に対応する出力行を、移植先の行列 $X$ とドナーの行列 $Y$ に並べます。
   移植先の隠れ次元を $H$ とし、行列積を分割して集計した後、リッジ回帰の方程式をコレスキー分解で解きます。
   $\Pi W_V$ にランダム化特異値分解を適用して値の射影を初期化し、キーの初期化にはドナーの `q_weight` と `k_weight` も使います。

$$
(X^\top X+\lambda I)\Pi = X^\top Y,\qquad
\lambda=0.05\,\operatorname{tr}(X^\top X)/H .
$$

4. **記憶バンクを組み立てます。** 中間層から読み取った文脈とドナーのキーを組み合わせ、2 つの値の射影を残差付き MLP で調整します。
   各ヘッドは現在位置までの有効な $(K_q,V_q)$ と、値がゼロの学習可能な空シンク $(k_\varnothing,0)$ を参照します。
   距離に応じたバイアス、ヘッドごとのシグモイドゲート、空シンクによって、関連の薄い記憶の寄与を抑えます。
5. **確信度の高い位置では補正を止めます。** 元のロジットの上位 2 件の差を $M_t$、特殊トークンの先頭 ID を $S$ とします。
   マージンで補正を止めるゲート（Hard Conformal Base-Margin Gate）の式は次のとおりです。

$$
M_t = z^{\mathrm{base}}_{t,(1)} - z^{\mathrm{base}}_{t,(2)}, \quad
g_t = \alpha\,\mathbf{1}[\arg\max z^{\mathrm{base}}_t < S]\,
\operatorname{clip}\!\left(\frac{\tau-M_t}{\delta}, 0, 1\right).
$$

$$
z_{t,i} = z^{\mathrm{base}}_{t,i} +
\mathbf{1}[i < S]\,g_t\, (W_{\mathrm{lm\_head}}\Delta h_t)_i .
$$

ゲートが閉じた行ではアテンションによる読み出しを省き、元のロジットをビット単位で保持します。
$i\ge S$ の列は常に保護します。
この保証が及ぶのは、同じ接頭辞を与えたときの 1 ステップです。
それより前に選ばれたトークンが変わると、それ以降の出力も変わり得ます。
検証データで校正した閾値が、あらゆる入力分布で正答率を保証するわけではありません。

## 基準構成と運用プロファイル

| 項目 | 基準値 | 意味 |
| --- | --- | --- |
| 移植先の固有 Engram 基数 | **92,620** | 正規化後の最大 ID に 1 を加えた値をハッシュに使います。Hy4.1 の元の語彙数は 120,818 で、層 1、11、21、31 に約 635 億パラメーターの固有記憶があります。 |
| ドナーの Engram 基数 | **99,092** | DeepSeek V4.1 Flash 1214 の層 1 と 14 で、2/3/4-gram を計 48 ヘッドで引きます。E4M3FN の 32 要素ごとに UE8M0 スケールが 1 個あり、学習済みの $W_V$ を使います。 |
| 文脈の読み取り位置 | v2.1 は L13、v3.1 と v3.2 は L11/21/31（0 起算） | 層の入力を変更せず、4 本の iHC ストリームを別のバッファー上で FP32 平均（`mean4`）します。1 本にも対応します。 |
| アテンション | 8 ヘッド × 64 次元、$J=512$、値 MLP は $K=256$ | 4 ヘッドは $t-q\ge2$、残りは $t-q\ge0$ を対象とします。距離区間の下限は 0、1、2、4、8、16、32、64 で、各ヘッドに空シンクがあります。 |
| `tau_margin` | **2.40** | $M_t\ge2.40$ で補正は厳密に `0.0` です。1 位が特殊トークンのときも閉じます。 |
| `delta_margin` | **1.00** | $M_t\le1.40$ で最大となり、2.40 まで線形に減衰します。基準構成の特殊トークンは ID 120,000 以上です。 |
| `prompt_bank` | `true` | 現在のターンの生成中はバンクへの書き込みを止めます。前の応答を次のプロンプトに含めると、その時点でバンクに入ります。 |
| サンプリングと思考 | `temperature=0.9`、`top_p=1.0`、`reasoning_effort="high"` | 対話時の基準設定です。記憶の強度とは独立しており、評価では明示的に `temperature=0` にします。 |

`W_out` には基準倍率 **0.15** が 1 回だけ織り込まれています。
表の最大倍率はゲートが全開のときの係数で、ロジットの絶対値に対する上限は設けていません。

| 用途 | API での指定 | `alpha` | 最大倍率 | 接頭辞の KV キャッシュと記憶バンク |
| --- | --- | ---: | ---: | --- |
| 日常利用 | 初期設定で `ds_engram_alpha` を省略 | 1.0 | **0.15** | 実辞書のキャッシュを共有 |
| 知識の想起を強化 | `"ds_engram_alpha": 3.333333` | 3.333333 | **約 0.50** | 日常利用と同じ接頭辞をバンクごと再利用 |
| 純正対照（Base） | `"ds_engram": false` または `"ds_engram_alpha": 0` | 0.0 | 0.00 | 無効時専用に分離 |
| シャッフル対照 | `"ds_engram_shuffle": true` | 1.0 または 3.333333 | 0.15 または約 0.50 | 参照行を置換した辞書専用に分離 |

基準実験の推論環境では、日常利用と想起強化の間で切り替えた際、プロンプトの **1,567 トークン中 1,564 トークン**を再利用しました。
複数ターンでの再利用率は 90% を超え、配置と計算は 16/16、JSON とツールと画像は 14/14 で、事実想起の検証では 97 問中の正解が 94 問から 95 問に増えました。
これらは、その推論環境での測定値です。
KV キャッシュの再利用は推論エンジンが管理します。
同梱のローカルサーバーはリクエストごとに初期化し、`ds_engram=false` と正の強度を同時に指定した場合は HTTP 400 を返します。

## ビルドとテスト

64 ビットのリトルエンディアン環境で、Rust 1.88 以上、Cargo、C/C++ コンパイラーを用意します。
Rust のテスト、辞書の抽出、語彙の対応付け、HTTP クライアントは CUDA や Python がなくても使えます。
学習と CUDA テストには CUDA 対応 GPU と、その GPU で使える CUDA Toolkit 12.4 以上（`nvcc`、cuBLAS、cuSOLVER）が必要です。
テストに使う小さな入力は実行時に生成します。

```bash
# REPO_URL にこのリポジトリのクローン用 URL を設定します。
git clone "$REPO_URL" InTooDeep
cd InTooDeep
cargo test
cargo build --release
```

Linux では GNU Make と CUDA がサポートする C++20 コンパイラーを使います。

```bash
make -C cuda -j
make -C cuda check
```

Windows では MSVC x64 C++ ビルドツールを導入し、PowerShell から次のコマンドを実行します。
スクリプトがコンパイラーを探し、2 本の実行ファイルをビルドしてテストします。

```powershell
.\cuda\build_windows.cmd
```

どちらも既定では `-arch=native` を使います。
対象の GPU アーキテクチャを明示する場合は `ARCH` を指定してください。
CUDA テストでは、倍精度の損失を使う有限差分勾配検査、全語彙での校正、読み取り前後の入力の一致、逐次生成と投機デコードの接尾辞、シャッフル、ゲートと特殊トークンの保護、接頭辞の復元、バンクの固定、分割実行、学習時と推論時の順伝播の一致を確認します。

### Python との結合テスト（任意）

Python 3.10 以上の環境で、使用するプラットフォームに合った PyTorch を用意します。
フックには NumPy と PyTorch が必要です。
モデルからの状態取得とサンプルサーバーでは Transformers、Accelerate、safetensors も使います。

```bash
python -m pip install numpy torch transformers accelerate safetensors
```

Rust のリリースビルドと CUDA のビルドが終わったら、リポジトリのルートで実行します。

```bash
python -m py_compile scripts/vllm_epca_hook.py
python tests/pipeline.py
python tests/transformers_smoke.py
```

[一連の処理を通すテスト](tests/pipeline.py)では、索引付きの分割ファイルと単一ファイルの両形式で、結合した FP8 射影と単独の FP16 射影をそれぞれ読み込み、小さなアダプターを学習します。
実辞書とシャッフル辞書で校正の全 64 設定を PyTorch の計算結果と照合し、フックの取り付けと解除も検査します。
[Transformers のテスト](tests/transformers_smoke.py)では、ランダムに初期化した小型 Llama をローカルに保存し、状態取得と生成を検証してから、ループバック経由で評価します。
どちらのテストもモデルをダウンロードしません。

## 学習の準備と実行

以下は Bash 用です。
Windows では実行ファイルのパスに `.exe` を付け、PowerShell を使う場合は行末のバックスラッシュを外して 1 行につなぎます。
`/path/to/target-model` と `/path/to/donor-model` はローカルの Hugging Face チェックポイントのディレクトリに置き換えます。
`config.json`、`tokenizer.json`、すべての safetensors ファイル、分割時の索引を用意します。
Python で状態を取得するには、移植先を Transformers で読み込むための設定も必要です。

### 1. ドナーの辞書を抽出し、語彙を対応付ける

```bash
./target/release/engram-graft extract \
  --donor-safetensors /path/to/donor-model \
  --out-dir ./work/donor_engram

./target/release/engram-graft bridge \
  --target-model /path/to/target-model \
  --donor-model /path/to/donor-model \
  --out-dir ./work/bridge
```

- [`extract`](src/extract.rs) はディレクトリ、索引 JSON、単一の safetensors ファイルを受け付けます。
  ヘッダーを直接読み、必要なバイト範囲を順次コピーします。
  対象の 2 層には `layers.<n>.engram.embed.weight` とスケール、結合した `wkv.weight` または単独の `W_V`、`q_weight`、`k_weight` が必要です。
  モデル名の接頭辞や一般的な別名にも対応します。
  ドナーの出力行列には `head.weight` または `lm_head.weight` を使います。
  基準構成では抽出後の辞書だけでディスクを **約 203 GB** 使用します。
  チェックポイント、射影行列、出力行列、系列キャッシュの分も確保してください。
- [`bridge`](src/bridge.rs) はディレクトリまたは個別の `tokenizer.json` を受け付けます。
  移植先の `engram_layer.lookup_table` があればそこから基数を求め、なければトークナイザーの正規化結果を使います。
  基準構成の語彙サイズを検査するほか、`--target-base 92620 --donor-base 99092` で期待値を明示できます。
  固有の対応表を確認するには、移植先のチェックポイント一式を指定します。
  汎用名とモデル別名の LUT は同じ内容です。
  アンカーには出力行列の元の ID を保存し、ハッシュにはドナーの正規化 ID を使います。
- 基準構成のドナーは各層 24 ヘッドで、1 ヘッドが 256 次元です。
  ヘッド幅が 32 の倍数で、素数列とレイアウトが対応していれば、小規模なチェックポイントにも使えます。
  CPU 側で `donor.egm` をメモリーマップし、選択した行だけを CUDA 側で処理します。
  ページの読み込みが頻発する環境では、ストレージの速度が処理時間を左右します。

### 2. 系列の状態を保存し、学習と校正を行う

```bash
./target/release/engram-graft dump \
  --target-model /path/to/target-model \
  --donor-engram ./work/donor_engram \
  --bridge ./work/bridge \
  --corpus ./data/train_sequences.jsonl \
  --out-dir ./work/seq_cache

./target/release/engram-graft train \
  --exe ./cuda/epca_train \
  --cache ./work/seq_cache \
  --bridge ./work/bridge \
  --out ./work/epca_v21.epca

./target/release/engram-graft calibrate \
  --cache ./work/seq_cache/val \
  --weights ./work/epca_v21.epca \
  --max-loss-rate 0.002
```

[`data/train_sequences.jsonl`](data/train_sequences.jsonl) は書式を示すための小さなサンプルです。
実際の学習には、用途を代表する文書を用意し、学習用と検証用で文書が重複しないようにします。

- 1 行に連続する 1 系列を収め、`split` に `train` または `val` を指定し、`text` または `input_ids` を付けます。
  両方の分割に文書が必要です。
  系列長は $2\le L\le4097$ トークンで、任意の `weights` は非負のクロスエントロピー重み $L-1$ 個です。
  `prompt_len` を指定すると、その長さまでバンクを構築して固定します。
  0 または省略時は、教師強制の各位置までの履歴を参照します。
- `dump` は移植先を評価モードで実行し、次のトークンを予測する各位置で、中間層の入力と出力行列の直前の状態を保存します。
  別のモデルに合わせる場合は `--tap-layer` と `--special-base` を指定します。
  `--device` の既定値は `auto` です。
  `--trust-remote-code` はモデルのコードを確認したうえで有効にしてください。
  Python を使わずに取り込む場合は `--states` を付け、各行に `input_ids`、`tap`、`final_h` を用意します。
  各行列は幅 $H$ で $L-1$ 行です。末尾に未使用の 1 行があってもかまいません。
- `train` は固定した出力行列で全語彙のクロスエントロピーを計算し、元の予測が正解だった位置を KL ダイバージェンスとヒンジ損失で保護します。
  シャッフル辞書では KL ダイバージェンス、残差の大きさ、不要な記憶の利用にペナルティーを課します。
  勾配をクリップし、AdamW でアダプターだけを更新します。
  既定値は 24 エポック、`--lr 0.0003`、`--kl-retain 2.5`、`--kl-shuf 1.5` です。
  学習時には滑らかなゲートを使い、校正と推論では閾値で閉じるゲートに切り替えます。
- `calibrate` は $(\tau,\alpha)$ の 63 通りと無効条件を調べます。
  既定では、元のモデルが正解した次トークン予測のうち、失ってよい割合は 0.2% までです。
  平均負の対数尤度は、実辞書では増加を認めず、シャッフル辞書では 0.002 までの増加を認めます。
  両対照に対する改善を評価し、`alpha=0` を採用することもあります。
  結果は `work/epca_v21.epca.calibration.json` に保存します。
  `--out ./work/calibrated.epca` を付けると、採用値を既定にした別のファイルを出力します。
  以下の例では元のプロファイルを使います。

`train` と `calibrate` は `--shards` に `1`（既定）、`2`、`4`、`8` を指定できます。
ドナーの射影行列を列方向に分割し、見えている GPU に順番に割り当てます。
部分射影をホスト経由で先頭の GPU に集めて加算し、全語彙の出力行列とオプティマイザーは先頭の GPU に置きます。
GPU が 1 台でも全分割数を試せます。
状態取得時には指定したデバイス構成に移植先モデルが収まり、学習時には先頭の GPU に出力行列と作業領域が収まる必要があります。

### v3.1 の学習方法

辞書の抽出と語彙の対応付けは共通です。
キャッシュと出力ファイルは v2.1 と分け、上の `dump` に `--arch v31 --tap-layers 11,21,31` を追加します。
`--states` で取り込む場合、`tap` を `taps` に替え、正規化前の行列を層の順に 3 つ並べた配列を渡します。
`final_h` は従来どおりです。
`train` はキャッシュから形式を判別し、明示した指定と照合します。

`train` には `--arch v31 --margin-weight 0.5 --margin-target 0.5` を追加します。
元の予測で正解以外の最上位候補を選び、正解とのロジット差の改善幅が目標に届かない分を損失に加えます。
実辞書とシャッフル辞書でもこの差を比較します。
シャッフル時の補正量を抑える項と、元の予測が正しい場合の KL 項も使います。

推論バンクも学習する場合は `--rho-cap 0.25 --think-open 120029 --think-close 120030` を追加し、開始と終了の ID をトークナイザーに合わせます。
`prompt_len` でプロンプトの境界を指定し、思考と回答のトークンも教師データに含めます。
既定の上限は 0 です。
`calibrate` には学習に使ったキャッシュと対応する重みを指定します。

### v3.2 の学習方法

上の `dump` で `--arch v32 --tap-layers 11,21,31 --out-dir ./work/multi` を指定するか、層が一致する v3.1 の `EPCASEQ3` キャッシュを再利用します。3 層のキャッシュで学習する場合の既定値は従来どおり v3.1 です。v3.2 を学習するときは `--arch v32` を明示し、思考の開始・終了 ID をトークナイザーに合わせてください。

```bash
./target/release/engram-graft train --arch v32 --cache ./work/multi \
  --bridge ./work/bridge --rho-cap 0.25 --think-open 120029 --think-close 120030 \
  --no-order-gate --error-importance 2.5 --out ./work/epca_v32.epca
```

`--error-importance` は、系列の重みが正でベースモデルが誤った位置に限り、交差エントロピーを指定倍にします。事実に関する位置は系列の重みで選びます。KL、マージン損失、正解位置の重みは変わりません。`--order-gate` は局所経路に 6 個のシグモイドゲート（サイト 0・1 × 2・3・4-gram）を学習します。既定の `--no-order-gate` は `SVD(Pi W_V)` の基底の振幅を **1.0 倍**に保ちます。学習と校正で使う `local_scale=0.5` との組み合わせが、精度と安定性のバランスで最も良い結果でした。校正には上の `calibrate` で 3 層のキャッシュと v3.2 の重みを指定します。

### v3.3 固定リーダーと v4.0 先行想起バンク（B₀）の学習方法

学習（Fit）・校正（Cal）・検証（Val）を分離した `EPCASEQ3` キャッシュを使います。語句抽出ツール `epca_cue_inventory` は C++20 のみで動作し、Cal / Val 文書および Val の 16 トークン一致区間を含む語句を厳密に除外してリークを防ぎます。

```bash
cli=./target/release/engram-graft
cache=./work/multi
bridge=./work/bridge
bank=./work/epca_v40_prospective
reader=./work/b1.epca
"$cli" train --arm v33 --cache "$cache" --bridge "$bridge" \
  --import-v32 ./work/epca_v32.epca --freeze-reader --out "$reader"
"$cli" train --cache "$cache" --bridge "$bridge" --import-v33 "$reader" \
  --stage0-ceilings --report "$bank/ceilings.json"
"$cli" extract-cues --prefix "$cache" --lut "$bridge/target_to_donor_lut.bin" \
  --out-dir "$bank" --max-cues 16384 --min-doc-freq 2
for rank in {0..7}; do
  "$cli" project-shard --rank "$rank" --tables ./work/donor_engram \
    --import-v33 "$reader" --out-dir "$bank"
done
"$cli" merge-shards --out-dir "$bank"
"$cli" train --cache "$cache" --bridge "$bridge" --arm v40 --import-v33 "$reader" \
  --cue-inventory "$bank/cue_inventory.bin" --prospective-k 16 --tau-cue 0 \
  --report "$bank/experiment.json" --out "$bank/adapter.epca"
```

推論時は `adapter.epca` と SHA-256 で紐付いた `cues.bin` を同じディレクトリに置きます。環境変数 `EPCA_PROSPECTIVE_K`（`0〜32`）および `EPCA_PROSPECTIVE_RHO`（`0〜0.25`）で先行想起バンク `B₀` の件数と強度を実行時に切り替えられます（`0` で無効化）。

### ファイル形式と互換性

[`include/epca_format.h`](include/epca_format.h) に C と C++ で共用できるリトルエンディアンの形式を定義しています。

| ファイル | 内容 |
| --- | --- |
| `donor_engram/donor.egm` | 素数、乗数、オフセットを含む `EPCAEGM1` ヘッダーの後に、FP8 の表 2 面と UE8M0 の表 2 面が続きます。 |
| `donor_engram/{lm_head,wkv0,wkv1,q0,q1,k0,k1}.bin` | 初期化用に固定した `EPCAMAT1` 行列です。 |
| `bridge/target_to_donor_lut.bin` または `bridge/hy41_to_ds1214_lut.bin` | 16 バイトの `SubwordEntry` の配列で、1 要素に 24 ビットの ID を最大 4 個格納します。 |
| `bridge/anchors.bin` | `EPCAANC1` 形式で、移植先とドナーの元の ID を対にします。学習側は `HY41ANC1` も読み込めます。 |
| `seq_cache/` | `target_head.bin`、`cache.json` と学習用、検証用の `sequences.bin` です。`EPCASEQ1` は 1 層分、`EPCASEQ3` は 3 層分の入力を保存し、その後に最終隠れ状態が続きます。 |
| `*.epca` | 4 KiB のヘッダーに続いて行優先の FP32 テンソルを格納します。`EPCAW001` は 17 個、`EPCAW031` は 19 個（推論バンク付きは 28 個）です。`EPCAW032`（`epca-ecphoric-v32-f32-le-row-major`）は推論用の重みを含めて 33 個、次数別ゲート付きは 34 個です。`EPCAW033` は二段有用性ゲートを、`EPCAW040`（`epca-prospective-v40-f32-le-row-major`）は先行想起バンク `B₀` 用の 13 テンソル（`cues.bin` / `EPCART40` と対）を追加します。 |

ドナー辞書、LUT、アダプターは対応する組み合わせで保管してください。
照合タグの対象は LUT と辞書のヘッダーです。
ファイルの組み合わせの誤りを検出するためのもので、モデルの全データを検証する機能はありません。

## アダプターの取り付け

Python の `attach` と `attach_vllm` は重みの形式を自動判別します。
v3.1 と v3.2 で層を明示する場合は `tap_module` に 3 つのモジュールを渡します。
CUDA では起動時に `session.prepare(lm_head)` を呼ぶか、初回の `apply` で出力行列を合成します。
入力は層ごとに `[n,H]` の行列を 3 枚連続で並べ、`M(n,3*H)` として渡します。
生成中に思考が始まる可能性があれば、入力が必要かどうかを `session.needs_tap(tokens)` で確認します。
プロンプトの境界を固定する場合は、プリフィルの前に `session.set_prompt_length(n)` または `adapter.reset(prompt_len=n)` で全長を指定します。
`adapter.generate` は入力されたプロンプトの長さを自動で設定します。

### CUDA

[`cuda/epca_io.cuh`](cuda/epca_io.cuh) の `epca::Session` を使うと、ファイルを直接読み込んで推論エンジンに組み込めます。
次の抜粋は、プロンプトの ID をベクトルで渡し、中間層の入力、元のロジット、最終隠れ状態、出力行列を行優先の FP32 デバイス行列（`epca::M`）で渡す例です。
デバイスのコンテキストは行列の確保前に作成します。

```cpp
#include "cuda/epca_io.cuh"

epca::Context device;
epca::Session session("work/epca_v21.epca", "work/donor_engram/donor.egm",
                      "work/bridge/target_to_donor_lut.bin", 4096);
session.stage(prompt_ids, tap);
session.apply(base_logits, final_h, lm_head);
session.commit(int(prompt_ids.size()));
auto prefix = session.snapshot();
session.enter_decode();
```

分割数はコンストラクターの第 5 引数に指定できます。
セッションがファイルの照合タグを検査し、確定した ID とバンクを同期させ、対象のロジットだけをその場で補正します。
推論バンクと次ターン用の保存を無効にすると、生成中の層入力は不要です。v3.2 で局所経路の倍率が正なら、ドナー辞書は読み取ります。
投機デコードでは親を子より前に並べ、根の親を `-1` として `stage(ids, tap, parents)` に渡し、採用するスロットの順に `commit(count, path)` で確定します。
`commit(0)` で候補をすべて取り消せます。
新しいリクエストでは `begin(profile)` と `restore(prefix, prompt_ids)` を使います。
既定ではスナップショットを作成したセッションだけが復元できます。

### 確定済みバンクの引き継ぎ（Committed-Bank Continuation）

CUDA のプロファイルで `continuation_enabled=true`、Python の取り付け時に `continuation_enabled=True` を指定します。既定では無効です。有効時は生成中も各層の入力を取得します。現在の `B_P` は読み取り専用で、バックボーンの KV キャッシュを再利用できます。確定後に `flush_continuation()`、続けて `snapshot()` を呼ぶと、採用した行を次のターンに渡せます。バックボーンにまだ入力していない最後の生成トークンは、次のプロンプトに含めて処理します。

- 生成中は `frozen_read_limit == prompt_len` かつ `frozen_read_limit <= bank_materialized_tokens <= committed_tokens` です。保存しても現在のターンのロジットは変わりません。
- Python では `memory.stage(ids, taps, parents=parents)`、`memory.correct(...)`、`memory.commit(count, path)` の順で検証します。直列の候補なら親を省略できます。eager ワーカーでは `feed(..., decode=True)` に `parents` を渡し、`adapter.commit` で確定します。バックボーンでも同じ木構造のマスクを使います。棄却した枝は保存されません。
- 次のターンでは ID が一致する接頭辞だけを復元し、新しいプロンプト長を設定して残りを処理します。単一ユーザー向けのサーバー例では `--continuation-enabled` と `--local-scale` を指定できます。リクエスト単位の倍率は `ds_engram_local_scale` です。直近の EPCA スナップショットを保存し、バックボーンの KV は毎回構築します。

### PyTorch、Transformers、vLLM

[`scripts/vllm_epca_hook.py`](scripts/vllm_epca_hook.py) は、学習後であれば CUDA 実行ファイルなしで使えます。
全語彙を出力する浮動小数点の密な線形層 `lm_head` を持つ因果言語モデルを eager モードで使います。
次の例では読み込み済みの `model` と、埋め込み層と同じデバイス上にあるパディングなしの `input_ids`（形状 `[1, length]`）を使います。

```python
from scripts.vllm_epca_hook import attach

paths = ("work/epca_v21.epca", "work/donor_engram/donor.egm",
         "work/bridge/target_to_donor_lut.bin")
with attach(model.eval(), *paths, alpha=1.0, shuffle=False,
            tau_margin=2.40, delta_margin=1.00) as adapter:
    tokens = adapter.generate(input_ids, max_new_tokens=64, do_sample=False)
    adapter.reset(alpha=3.333333)
    boosted = adapter.generate(input_ids, max_new_tokens=64, do_sample=False)
```

読み取る各層の forward フックで入力をコピーし、出力層の pre-hook で記憶バンクを準備します。
取り外し可能なラッパーが元のロジットを読み、サンプリング前に補正を適用します。
プロファイルの引数を省くと、マニフェストの既定値を使います。
`adapter.generate` は Transformers の KV キャッシュを使い、呼び出すたびに 1 系列の生成を最初から始めます。
PyTorch でループを書く場合は、プロンプトに `adapter(input_ids, use_cache=True)` を使い、続きは `adapter(new_ids, decode=True, past_key_values=kv, use_cache=True)` で 1 ステップずつ進めます。
リクエストの切り替え時にはリセットします。

**vLLM の eager 実行**では、モデルを保持しているワーカー内に組み込みます。
`compute_logits` を直接呼び出すワーカーでは、`attach_vllm` がその呼び出しを包みます。
同じ `paths` を渡し、ワーカーの処理に合わせて次の順で呼び出します。

```python
from scripts.vllm_epca_hook import attach_vllm

adapter = attach_vllm(worker_model, *paths, alpha=1.0)
adapter.feed(prompt_ids)
hidden = worker_model(input_ids=prompt_ids, positions=positions)
logits = worker_model.compute_logits(hidden[-1:])
adapter.remove()
```

続けて生成する場合は、生成終了までアダプターを取り付けたままにし、各 forward の前に `feed(new_ids, decode=True)` を呼びます。
末尾以外の位置を選んで出力する場合は、`feed` の `positions=...` に絶対位置を指定します。
プロンプトの一部を処理した段階でロジットを計算しない場合は、本体の forward 後に `adapter.finish_prefill()` を呼びます。
独自のモジュール配置には `tap_module`、`head_module`、読み取り専用の `tap_input(args, kwargs)` を指定できます。
同梱のフックが扱うのはパディングなしの 1 系列と、分割されていない出力行列です。
バッチ処理、グラフ再生、テンソル並列のロジット、モデル固有の出力変換、サーバー側の振り分けには推論エンジンへの組み込みが必要です。

接頭辞を共有するには、プロンプト処理後に `snap = adapter.snapshot()` で保存します。
`adapter.reset(prefix=snap, reuse=n, alpha=3.333333)` で復元し、続きだけを渡します。
呼び出し側で先頭 $n$ 個のトークン ID の一致を確かめ、本体の KV キャッシュも同じ位置まで復元し、キャッシュキーに `adapter.memory.namespace` を含めます。
実辞書のスナップショットは、別のアダプター、シャッフル条件、無効条件では復元できません。

## 3 条件での評価

`ds_engram`、`ds_engram_alpha`、`ds_engram_shuffle` を処理するエンドポイントを使います。
一般の OpenAI 互換サーバーでは、この 3 項目が拒否または無視される場合があります。
Transformers のチャットテンプレートを使って 1 件ずつ貪欲法でテキストを生成するには、まず端末を 1 つ開いて[サンプルサーバー](scripts/serve_epca.py)を起動します。

```bash
python scripts/serve_epca.py \
  --target-model /path/to/target-model \
  --weights ./work/epca_v21.epca \
  --egm ./work/donor_engram/donor.egm \
  --lut ./work/bridge/target_to_donor_lut.bin
```

別の端末で、同じ問題を純正、シャッフル辞書、実辞書の順に実行します。
辞書を有効にする 2 条件では同じ正の強度を使います。

```bash
./target/release/engram-graft eval --url http://127.0.0.1:8000 --suite ./bench/public_3suite.jsonl --alpha 0.0 --out ./results/base.json
./target/release/engram-graft eval --url http://127.0.0.1:8000 --suite ./bench/public_3suite.jsonl --alpha 3.333333 --shuffle --out ./results/shuffled.json
./target/release/engram-graft eval --url http://127.0.0.1:8000 --suite ./bench/public_3suite.jsonl --alpha 3.333333 --out ./results/epca.json
./target/release/engram-graft compare ./results/base.json ./results/shuffled.json ./results/epca.json
```

[`bench/public_3suite.jsonl`](bench/public_3suite.jsonl) には書式の例として 3 問を収録しました。
基準実験に使った問題一式は含まれていません。
各行に一意の `id` と、`prompt` または `request.messages` を用意します。
`expected` が文字列なら前後の空白を除いて完全一致で判定し、配列なら正規化後にいずれかと一致すれば正解です。
`expected_keywords` は全グループの一致を求め、グループ内の候補はどれか 1 つが一致すれば足ります。
`forbidden_chars` で混入を検出する文字列を指定できます。
ツール呼び出しを評価する場合は、対応するサーバーが必要です。

`eval` は温度を 0、top-p を 1、最初の乱数シードを 1214 に固定し、問題ごとにシードを 1 ずつ増やします。
必要に応じて `--model`、`--max-tokens`、`--seed`、`--timeout`、`--effort omit` を指定します。
Bearer トークンが必要な場合は環境変数 `EPCA_API_KEY` に設定します。
思考強度を反映できるかどうかはサーバーとチャットテンプレートによります。

`eval` は `<think>…</think>` または `reasoning_content` と表示用回答を分け、完了、上限による途中終了、異なる文字体系の混入の疑い、応答時間、取得できたトークン数を記録します。
途中で切れた回答に正解が含まれていても、完了した正解には数えません。
`compare` は問題と生成設定の対応を確認し、勝ち、負け、引き分けを集計します。
完了かつ正解という判定が異なった問題を対象に、二項分布による正確な両側符号検定を行います。
結果ファイルにはプロンプトと生成文が含まれるため、共有前に内容を確認してください。

## 基準実験の結果

### EPCA v3.3・v4.0（先行想起バンク B₀）の 6 条件対照実験と固有 Engram 層別検証

未見の検証用 **1,241 文書**（全 **51,549 トークン**、うち非局所固有名詞先頭 `entity_start_nonlocal` **6,988 トークン**）において、Fit 分割のみから抽出した 16,384 件の語句インベントリ（Cal / Val 重複ゼロ、GPU 上位 32 件検索 **0.084 ms**）を用いて厳密な反事実対照実験（`A〜F`）を行った結果です。

| 条件・世代 | `entity_start_nonlocal` Top-1（NLL） | 全トークン Top-1（NLL） | 対照比較・正確二項両側検定 |
| --- | ---: | ---: | --- |
| 純正（`Hy4.1 Flash`・移植なし） | 36.76%（4.7861） | 46.03%（3.5296） | 凍結本体（固有 63.5B Engram 全 4 層 ON） |
| EPCA v2.1（単一タップ L13） | 40.35% | — | 純正比 +3.59 pt |
| EPCA v3.1（非対称 L11/21/31 + `B_R`） | 48.18%（3.3632） | 48.63% | 純正比 879 勝 81 敗 |
| EPCA v3.2（局所補完併用） | 50.14%（3.1802） | 49.06%（3.2023） | 純正比 999 勝 64 敗 |
| **A · EPCA v3.3**（二段有用性ゲート $\tau=3.75, \theta=0.50$） | **53.84%**（3.0575） | **50.12%**（3.1742） | 純正比 **2,230 勝 126 敗**（文書 NLL 1,073 勝 11 敗） |
| **B' · 正解関連語句 ID のみ・ドナー値ゼロ** | 53.84%（3.0575） | 50.12%（3.1742） | A 比 **0 勝 0 敗**（`p = 1.00`：語句ラベルだけでは効果ゼロ） |
| **C · 正解語除外の未来関連語句 + 実ドナー辞書**（$K=16$） | 54.72%（3.0144） | 50.27%（3.1670） | A 比 105 勝 27 敗（`p = 4.66e-12`） |
| **D · 文書頻度一致ランダム語句 + 実ドナー辞書**（$K=16$） | 53.96%（3.0411） | 50.18%（3.1709） | 頻度一致ディストラクタ対照 |
| **F · v4.0 学習検索器 + シャッフル DeepSeek 辞書**（$K=16$） | 53.79%（3.0529） | 50.12%（3.1734） | A 比 **28 勝 24 敗**（`p = 0.678`：辞書シャッフル時は有意差ゼロ） |
| **E · EPCA v4.0（$K=8$）+ 実 196.6B ドナー辞書** | **55.29%**（2.9845） | **50.41%**（3.1608） | A 比 **211 勝 58 敗**（`p = 1.36e-21`）／シャッフル F 比 **206 勝 62 敗**（`p = 3.12e-19`） |
| **E · EPCA v4.0（$K=16$）+ 実 196.6B ドナー辞書** | **55.34%（2.9734）** | **50.45%（3.1587）** | 純正比 **2,412 勝 138 敗（17.5:1）**／A 比 **235 勝 65 敗**（`p = 9.41e-24`）／シャッフル F 比 **224 勝 58 敗**（`p = 3.49e-24`） |

**v4.0** の意味先行想起（**55.34%**）は、既存の出現済み記憶だけを使う v3.3 の事後オラクル上限（`veto_oracle` 54.72%・`pathway_oracle` 54.95%）を上回り、未出現の N-gram を意味文脈から先回りして引くことで 1,966 億パラメータの DeepSeek 辞書から新しい知識が実際に引き出されていることが確認されました。

**移植先固有 Engram（Hy4.1 Flash 63.5B：Layer 1 / 11 / 21 / 31）の層別アブレーション（思考 `high`・移植なし）：** 固有 Engram 全 4 層を無効化すると `blind_fact34` が **32/34 → 28/34** に低下し、記憶不足を思考で補おうとして平均 `<think>` トークン数が **+30% 増加**（`505.9 → 656.0` トークン）した一方、閉じた算術・文字配置（`dress27`）は **16/16（100%）** を維持しました。単層ミュートでは最深部の Layer 31 無効化が最も影響が大きく（`32/34 → 31/34`）、固有 4 層を 1 ビットも壊さず温存する EPCA の設計根拠を裏付けています。

### 8 ノード TP8 実生成：EPCA v4.0 ＋ Philox 共有 Gumbel ＋ EPCA v5.1（`L37 + L41` 仮想記憶 KV）

8 ノード TP8 Blackwell（`SM121a`）環境において、実測較正済み `DFly2.1` 木構造投機検証（`EPCA` 最有力候補の木構造第 2 枝合流 ＋ 厳密可変長履歴コピー ＋ `Philox2x32-10` 共有 Gumbel 結合、日常設定 `T=0.9, top_p=1.0, reasoning_effort=high`）で測定したエンドツーエンド結果です。

| 評価スイート・指標 | 純正（`Hy4.1 Flash`） | `EPCA v4.0` ＋ 共有 Gumbel | `EPCA v4.0 + v5.1`（`L37+L41` 仮想 KV） | 主な知見 |
| --- | ---: | ---: | ---: | --- |
| `blind97` 盲検知識ホールドアウト（97 問・思考 `high`） | 95.9%（93/97） | **97.9%（95/97）** *(日常)*<br>**99.0%（96/97）** *(強化)* | **97.9%（95/97）**・**125.1 tok/s** | 強化 `alpha=3.333` で過去最高 **96/97**（誤答 4 問 → 1 問） |
| `blind_fact34` 盲検事実ホールドアウト（34 問・思考 `high`） | 91.2%（31/34） | **97.1%（33/34）** | **97.1%（33/34）**・**122.5 tok/s** | 日常 `alpha=1.0` のまま純正比 **+5.9 pt** |
| `novel45` 長尾知識・技術仕様（45 問） | 31.1%（14/45） | **40.0%（18/45）** | *(v4.0 読出継承)* | 全体正答率 **+8.9 pt** |
| `wc2_skill_think` 解法フレーム推論（`Skill Engram`・20 問・`T=0.9`） | — | 95.0%（19/20）・2.42 秒/問<br>*(思考 292.7 tok)* | **100.0%（20/20）・2.25 秒/問**<br>***(思考 275.3 tok・128.3 tok/s)*** | 両方正解での **`<think>` トークン −6.3%**、**完了時間 −7.2%〜−9.1% 短縮** |
| `wc3_creative_schema` 非自明技法連想 ＋ 厳密 JSON/TOML/WGSL/TS スキーマ（16 問・`T=0.9`） | — | 25.0%・スキーマ 62.5%<br>*(5.79 秒/問・108.8 tok/s)* | **62.5%・スキーマ 81.3%**<br>***(5.04 秒/問・116.1 tok/s)*** | スキーマ適合 **+18.8 pt**・**完了時間 −13.0%**（強介入 `rho=0.094` でも実カプセル **50.0%** vs シャッフル **31.3%** で **+18.8 pt**） |
| `L37` 1-Pulse 記憶保持テスト（漏洩ゼロ 2-hop 24 問） | — | $M_{+4}=0.398,\; M_{+8}=0.400$ | **`L37` 1-pulse:** $M_{+4}=0.408,\; M_{+8}=0.412\text{〜}0.428$<br>**`L41` 1-pulse:** $0.398 / 0.400$ *(保持ゼロ)* | `L37` への 1 トークン注入のみで `+4/+8` tok 先の無言対数オッズが対シャッフル `+0.023〜+0.041` 上昇（後続層のない `L41` 単独は変化ゼロ） |
| `dress27` 文字配置・算術回帰テスト（16 問・`T=0.9`・思考 `high`） | 100%（16/16） | **100%（16/16）**・**132.5 tok/s** | **100%（16/16）**・**137.6 tok/s** | 退行ゼロ完全維持・`v3.2`（`123.3 tok/s`）比 **+14.3 tok/s 高速化** |
| 日常 11 課題 生成速度（`T=0.9, top_p=1.0, 思考 high`） | ~95 tok/s | **114.9 tok/s** *(受理率 48.8%)* | **112.1 tok/s** *(散文 88.9・文書改稿 151.7)* | `code_edit 171.2`、`tool_call 165.8〜288.4`、`table 165.5`、`json 130.0〜312.2`、`日本語 80.5 tok/s`。128K Cold Prefill **5,000 tok/s**・Warm 再利用 **0.079 秒（実効 166 万 tok/s）**・32K コード生成 **190.2 tok/s** |

### Hy 4.1 Flash と DeepSeek V4.1 Flash 1214 による EPCA v3.2 の結果

**196.6B Engram** を使った実験の報告値です。リポジトリの小規模テストでは実装間の一致を検証します。**未見の 1,241 文書**での Top-1 正解率と、報告がある場合は NLL を併記します。勝敗はベースモデルとの比較です。思考過程を含まないため `B_R` は空です。

| 対象（トークン数） | ベース | v2.1 | v3.1 | v3.1 勝敗 | v3.2 | v3.2 勝敗 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `entity_start_nonlocal` (6,988) | 36.76% · 4.7861 | 40.35% | 48.18% · 3.3632 | 879W / 81L | **50.14% · 3.1802** | **999W / 64L** |
| `factual_or_entity` (19,063) | 53.06% · 3.3544 | — | 60.35% | 1,563W / 172L | **61.40% · 2.4694** | **1,731W / 141L** |
| 全体 (51,549) | 46.03% · 3.5296 | — | 48.63% | 1,605W / 267L | **49.06% · 3.2023** | **1,752W / 193L** |

`entity_start_nonlocal` の勝敗比は **15.6:1** でした。次数別ゲート付きは 49.46%（948W / 61L）、局所経路のみでは 50.99% でした。高マージンの予測にも介入すると 46.58% に下がり、`tau=2.40` で補正を止める設定を支持する結果となりました。

**実生成**は 8 ノードの TP8、思考モード ON、`reasoning_effort=high`、`tau=2.40` で評価しました。

| 課題 | ベース | EPCA v3.2 |
| --- | ---: | --- |
| `public_x_think_36`（SimpleQA、PopQA、MMLU-ProX-JA） | 55.6%（20/36） | **61.1%〜63.9%**。`local_scale=0.5` では日常用 `alpha=1.0` と強化用 `alpha=3.333` がともに 22/36。日常用で `local_scale=1.0` にすると 23/36（MMLU-ProX-JA 91.7%、SimpleQA 58.3%）。 |
| `novel45` の希少な事実を問う部分集合 | 46.7% | **56.7%**（+10.0 ポイント） |
| `dress27` 文字配置と算術の厳密な回帰テスト、`T=0.9` | — | **16/16（100.0%）**、**123.3 tok/s** |

`T=0` の固定長生成では、出力を変えない FP4 ドラフトと事前計算した `W_corr` を併用して **95.7 tok/s** を記録しました。未接続時は **94.7 tok/s** でした。64K の接頭辞を引き継ぐ場合は **65,512 / 65,533** トークンを再利用し、最初のトークンまでの時間（TTFT）は **66.3 ms** でした。速度は推論エンジンやハードウェアによって変わります。

### v3.1 までの未見文書での予測精度

学習に使っていない **1,241 文書**（全 **51,549 トークン**、うち非局所固有名詞先頭 `entity_start_nonlocal` **6,988 トークン**、事実・固有表現 `factual_or_entity` **19,063 トークン**）で次のトークンの Top-1 正解率を測った結果です。

| 対象サブセット | 純正 Top-1 | シャッフル辞書 | EPCA v2.1 | EPCA v3（2 回検索） | EPCA v3.1 | EPCA v3.1 対 純正（勝敗・正確二項両側検定） |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `entity_start_nonlocal`（6,988 トークン） | 36.76% | 37.21% | 40.35% | 44.96% | **48.18%** | **879 勝 81 敗**（純増 +798、`p = 4.43e-170`／対シャッフル 844 勝 77 敗） |
| `factual_or_entity`（19,063 トークン） | 53.06% | 53.51% | — | — | **60.35%** | **1,563 勝 172 敗**（純増 +1,391、`p = 1.22e-280`／文書 NLL 1,069 勝 19 敗） |
| 全トークン（51,549 トークン） | 46.03% | 46.16% | — | — | **48.63%** | **1,605 勝 267 敗**（純増 +1,338、`p = 2.31e-232`／文書 NLL 1,158 勝 83 敗） |

未見文書には `<think>` ブロックが含まれない（推論バンク `B_R` が空）ため、この表は非対称マルチタップのプロンプトバンク `B_P`（`L11/21/31` 鍵 ＋ `final_h` 1-hop クエリ ＋ プロンプト終端相対位置バイアス ＋ LUT 厳密整合・対照マージン学習）単独の改善効果を表しています。

### 自由生成とアブレーション評価（EPCA v3.1）

`EPCA v3.1`（`tap_layers=[11,21,31]`、`tau_margin=2.40`、`delta_margin=1.00`、`rho_cap=0.25`、`think_rho_cap=0.125`、`first_refresh=64`、`refresh_every=128`、事前畳み込み `W_corr` ＋ CUDA デバイス条件分岐ゲート）によるエンドツーエンド生成評価は次のとおりです。

| ベンチマーク | 設定・モード | 純正（Base） | シャッフル（`v3.1`） | `v3.1`（`B_P` 単体・`B_R` 無効） | **`EPCA v3.1`（`B_P + B_R`、`think_scale=1.0`）** | 知見 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| PopQA + SimpleQA + MMLU-ProX-JA（36 問） | 日常強度（`alpha=1.0`、思考 `high`、`T=0`） | 55.6%（20/36） | — | 55.6%（20/36） | **61.1%（22/36、+2 勝 0 敗）** | 日常強度のまま退行ゼロで SimpleQA **58.3%**・MMLU-ProX-JA **83.3%**（各 +8.3 pt） |
| 長尾知識・技術仕様（`novel45`、全 45 問／事実系 30 問） | 強化強度（`alpha=3.333`、思考 `high`、`T=0`） | 33.3%（15/45）<br>事実系 46.7% | 31.1%（14/45）<br>事実系 46.7% | 31.1%（14/45）<br>事実系 46.7% | **37.8%（17/45）〜 40.0%（18/45）**<br>**事実系 56.7%（+10.0 pt）** | `think_scale=1.0` で完答 17/45（`0.75` / `0.0` で 18/45。旧 `v2.1` の完答は 15/45） |
| 基礎事実ホールドアウト（97 問） | 日常強度（`alpha=1.0`、即答、`T=0.9`） | 96.9%（94/97） | 96.9%（94/97） | — | **97.9%（95/97）** | 101.5 tok/s（`v2.1` 比 +4.1% 高速化） |
| 文字配置・計算（`dress27`、16 問） | 日常強度（`alpha=1.0`、思考 `high`、`T=0.9`） | 100%（16/16） | — | 100%（16/16） | **100%（16/16）** | 退行ゼロ（`tau_margin=3.25` では 15/16 に低下したため `2.40` を採用） |
| 固定長生成スループット（384 トークン × 4 課題） | `T=0` | 92.54 tok/s | — | — | **93.25 tok/s（日常）／ 93.02 tok/s（強化）** | 速度低下ゼロ。64K 接頭辞再利用は 65,496 / 65,499 トークン一致（TTFT 66.3 ms） |

`<think>` 中の介入を止める `think_scale=0`（`</think>` 後の回答のみ介入）では 36 問テストが 21/36（SimpleQA 50.0%）にとどまり、思考中に誤答候補へ高いマージン（$M_t \gg 2.40$）で確定する前の上流想起が必要であることが確認されました。また、`B_R` を無効化して `B_P` のみにすると日常 `think36` が 22/36 → 20/36、`novel45` が 17〜18/45 → 14/45 に低下し、確定接頭辞からの定期的な `B_R` 更新と非対称マルチタップ `B_P` の双方が寄与していることが裏付けられました。

### v2.1 の既報の評価

以下は、上記の 2 モデルを組み合わせた **EPCA v2.1 の当初の実験で報告された値**です。
正答率は各実験で対象とした問題に限った値です。
同梱した小規模テストの目的は実装の検証であり、サンプルの 3 問からこの表の成績を再現することはできません。

| ベンチマーク | モード | 移植前（純正） | シャッフル辞書 | 移植後（EPCA v2.1） | 観測された変化 |
| --- | --- | ---: | ---: | ---: | --- |
| OpenAI SimpleQA | 思考あり | 50.0% | 50.0%（±0.0 pt） | **58.3%（+8.3 pt）** | 年月日や固有名詞の正解が増加 |
| PopQA + SimpleQA + MMLU-ProX-JA | 思考あり | 58.3% | 55.6%（−2.8 pt） | **61.1%** | 純正比 +2.8 pt、シャッフル比 +5.6 pt |
| 美術、映画、地理の希少知識（`novel45_think`） | 思考あり | 46.7% | 46.7%（±0.0 pt） | **53.3%（+6.7 pt）** | *Guareña River* や映画 *Landscape with Invisible Hand* などを完答 |
| GPQA 形式 + MATH-500、82 問 | 思考あり | 100%（82/82） | 98.8%（81/82） | **100%（82/82）** | 純正と実辞書で 82 問すべて正解 |
| GPQA、MMLU-Pro、実装の層別テスト、60 問 | 思考あり | 98.3%（途中終了 1 件） | 96.7% | **98.3%（途中終了 0 件）** | GPQA の思考トークン −6.5%、MMLU-Pro の応答時間 −9.0%、実装 10/10 |
| 未学習の事実想起テスト、盲検 34 問 | 即答 / 思考あり | 97.1% / 595 トークン | 97.1% / — | **100%（34/34）/ 554 トークン** | 思考トークン数の中央値 −6.9% |
| 希少固有名詞の想起（`novel90`） | 直接想起 | 25.6%（23/90） | 23.3%（21/90） | **30.0%（27/90）** | 純正比 +4.4 pt、シャッフル比 +6.7 pt |

**生成速度**について、基準実験の推論エンジンでは、実際のリクエストで候補行の約 72〜78% が補正を省略し、純正の **約 98〜100%** の速度を維持しました。
投機デコードの検証と接頭辞の再利用を併用し、構造化出力で毎秒 240 トークン超、思考モードでの連続生成で毎秒 106〜134 トークンと報告されています。
速度はハードウェア、キャッシュの状態、移植先のモデル、推論エンジンに左右されます。
Python のフックでは、読みやすさと計算結果の一致を優先しています。

## 現在の限界と今後の拡張

静的な辞書が提供できる情報は、ドナーが $N$-gram として持っている範囲に限られます。
たとえば、辞書に含まれない新しい API の知識には改善が見込めない場合があります。
曖昧な一致でゲートが開くと正答率が下がることもあるため、学習に使っていない問題で両方の対照と比較してください。
記憶バンクを本体から分離した構造を生かし、今後は撮影技法、グラフィックデザイン、特定のコードベースの API など、分野ごとの記憶を追加する方法も検討できます。

## 参考文献と関連プロジェクト

- *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models* ([arXiv:2601.07372](https://arxiv.org/abs/2601.07372))
- *Trained Persistent Memory for Frozen Decoder-Only LLMs* ([arXiv:2603.22329](https://arxiv.org/abs/2603.22329))
- *Deep Fusion Memory: Final-Layer Parametric Cross-Attention for Frozen LLMs* ([arXiv:2610.25100](https://arxiv.org/abs/2610.25100))
- SeaKR and conformal logit-margin abstention ([arXiv:2406.19215](https://arxiv.org/abs/2406.19215), [arXiv:2405.01563](https://arxiv.org/abs/2405.01563))
- [NemoSand](https://github.com/RNA4219/NemoSand) · [engram-glimmer](https://github.com/momonja/engram-glimmer)

## ライセンス

[MIT ライセンス](LICENSE)です。
第三者のモデルの重みは同梱していません。
各モデルの配布元のライセンスに従ってチェックポイントを取得してください。
