# InTooDeep (engram-graft)

[English](README.md) | [日本語](README.ja.md)

**InTooDeep lets a frozen language model look up an unrelated model’s Engram memory just before it chooses the next token.** The `engram-graft` CLI builds the tokenizer bridge, extracts the tables, trains the adapter and compares three evaluation arms. The core is Rust and CUDA. A [single Python file](scripts/vllm_epca_hook.py) can attach the result to a PyTorch model, Transformers decoder or eager vLLM worker.

The reference pair is **DeepSeek V4.1 Flash** as donor (about 196.6 billion frozen $N$-gram parameters) and **Hy4.1 Flash** as target. Their tokenizers, hidden dimensions, native memory layers and mixture-of-experts (MoE) routers differ. **EPCA v2.1** stands for *Episodic Prompt + Local Engram Cross-Attention*. Both backbones stay frozen. Only the adapter learns.

[Build and test](#build-and-test) · [Prepare and train](#prepare-and-train) · [Attach the adapter](#attach-the-adapter) · [Run a three-arm evaluation](#run-a-three-arm-evaluation) · [Reference results](#reference-results)

## From EPCA v2.1 through v4.0 to v5.1

The default **v2.1** adapter reads one layer input (L13). **v3.1** reads three (L11/21/31 on Hy4.1 Flash). Each tap is normalized to unit RMS per token and projected separately. Only the bank keys use those projections. The prompt query and head gates use just the final normalized state, `final_h`, in one hop. This keeps changes in intermediate activations during free `<think>` generation out of the query.

For prompt bank `B_P`, the key is the head-wise RMS normalization of the three projected taps plus both donor key projections and `b_K`, scaled by `gamma_K`. Each head learns a bias for the distance from the **prompt end**, `max(0, prompt_len - 1 - q)`. When `prompt_len` is zero or omitted, the bias uses the distance from the current query, `t - q`. The eight buckets start at 0, 1, 2, 4, 8, 16, 32 and 64. Causality still depends on `t - q`. Four heads require a gap of two tokens and four allow the current token. All have a learned zero-value sink.

At attachment, v3.1 folds the frozen output head into `W_corr = W_LM × W_out` of shape `[vocab, 512]`. The correction is `g_t × W_corr × mix_t`. A CUDA 12.4+ conditional graph skips this projection on closed single-token steps. The base model still computes its own logits.

### Optional reasoning bank

With positive `rho_cap`, `B_R` stores up to 64 distinct canonical donor suffixes from committed reasoning tokens. It excludes prompt duplicates and favors 4-grams over 3-grams over 2-grams while protecting recent entries. The first refresh comes after 64 reasoning tokens, then every 128 and at `</think>`. Rejected branches leave no entries. Each head adds its separate read with trust `cap × sigmoid(W_rho x + b_rho)`. An empty bank adds zero. At `rho_cap=0` the selector and reasoning read are disabled.

The phase settings are `think_scale=0.75`, `answer_scale=1`, `think_tau` (defaults to the usual threshold) and `think_rho_cap` (half the answer cap by default). Set these and `first_refresh` / `refresh_every` on the CUDA profile's `phases` or as Python attachment arguments.

### EPCA v3.2 · Ecphoric Dual-Pathway

**v3.2** retains v3.1’s asymmetric multi-tap keys, two-phase `B_P + B_R` reads and pre-folded `W_corr`. It restores a second pathway for pattern completion at the current step. For the prediction of token `t+1`, the suffix `s_t` ends **at token t**, including the last prompt token for the first prediction. Follow the committed prefix and the candidate’s own ancestors to obtain up to four canonical donor IDs. A barrier resets the suffix. The two sites supply the 2-, 3- and 4-gram embeddings `e_t`.

```text
k_L = RMSNorm(W_K e_t, gamma_K_L)
m_L = RMSNorm(W_V_L [F0 e_t,0 || F1 e_t,1], gamma_V_L)
gamma_t,h = keep_t * sigmoid(dot(q_P,t,h, k_L,t,h) / sqrt(64) + b_L,h)
lambda_L = sigmoid(lambda_L_logit)
m_t = m_P,t + rho_t * m_R,t + (local_scale * lambda_L * gamma_t) * m_L,t
```

`W_K e_t` sums both site projections and `||` concatenates their value projections. Each RMSNorm operates on 64 channels per head. The local read reuses the prompt query and keeps no local K/V history. It works during thinking and answering without a new layer tap. Set `local_scale=0` to skip local lookup and reduction and recover v3.1 logits bit for bit with the same shared weights. The hard margin and special-token safeguards still apply to the combined correction.

### EPCA v3.3 and v4.0 · Utility-Supervised Gate & Prospective Semantic Bank B₀

**v3.3** replaces the single flat margin threshold with a **two-stage utility-supervised gate**: a wide conformal outer margin envelope ($\tau = 3.75$) paired with a learned factual-demand and retrieval-coherence inner gate ($\theta = 0.50$). This keeps closed-world arithmetic, code and layout protected while opening on confident factual errors where the target’s base margin exceeded $2.40$, lifting unseen nonlocal entity-start Top-1 from **50.14%** (v3.2) to **53.84%**.

**v4.0** breaks the surface-cue limitation of hash-addressed $N$-gram memory. Earlier versions could only retrieve donor $N$-grams whose tokens had already appeared in the prompt or committed `<think>` prefix. At the end of prompt prefill, **v4.0** projects the multi-tap semantic summary (`L11/21/31 + final_h`, $4H \to 128$, unit-normalized) against a Fit-only utility-mined inventory of **16,384** canonical donor cues (`< 0.1 ms` on GPU), retrieves the top-$K$ ($K=16$) **not-yet-mentioned** donor $N$-grams from the 196.6B table, and materializes an isolated **Prospective Bank `B₀`** (`rho_0_cap = 0.25`) before reasoning or answer decoding begins. During decode, `B₀` is queried alongside `B_P`, `B_R` and local completion with zero extra tensor-parallel collectives.

### EPCA v5.1 · Late Sparse MLA Positionless Virtual Memory KV & Shared-Gumbel Coupling

While **v4.0** reads external donor banks at the final logit head, **v5.1** ([`cuda/epca_vmem_v5.cuh`](cuda/epca_vmem_v5.cuh), [`cuda/epca_v5_train.cu`](cuda/epca_v5_train.cu), format `epca-vmem-v50-f32-le-row-major`) lets the frozen target model **think with retrieved memory inside its late Sparse MLA layers** (`L37` and `L41` on `Hy4.1 Flash`, plus draft `dfly.3` and `dfly.4`) without polluting the 64K Prefix KV Cache or disturbing early MoE routers (`L0..36`):

1. **Positionless Decoupled-RoPE Virtual Capsules (`k_R = 0`).** In Multi-head Latent Attention (MLA), each absorbed head query `aq` (`576` floats) separates content (`512` floats) from decoupled RoPE (`64` floats). `virtual_mla_read` stores up to $M \le 16$ per-request virtual capsules $(k_j, v_j) \in \mathbb{R}^{512} \times \mathbb{R}^{512}$ in a CUDA-Graph-safe `DeviceState` side buffer with $k_{j,R} \equiv \mathbf{0}$, eliminating positional decay across multi-thousand-token `<think>` traces while leaving cached prefix KV rows untouched.
2. **Independent Null-Sink Softmax & Radial L2 Clip.** Instead of mixing virtual capsules into the base MLA softmax denominator (which would dilute closed-world arithmetic attention), each head gates additive injection independently and bounds perturbation relative to the native MLA norm:

$$
u_{t,h} = \sigma\!\left(\operatorname{LSE}_j\!\left(\beta_h \frac{\langle q_{t,h,C}, k_j \rangle}{16} + \eta\,\pi_j\right) - b_{\mathrm{sink},h}\right), \qquad
\Delta \ell_{t,h} = \alpha\,\gamma_h\,u_{t,h}\,\min\!\left(1,\, \frac{\rho_h \|\ell_{t,h}^{\mathrm{base}}\|_2}{\|v_{t,h}\|_2 + \varepsilon}\right) v_{t,h}.
$$

3. **Procedural `Skill Engram`, `Dream at L37 / Compile at L41`, and `DFly2.1` Shared-Gumbel Coupling.** `epca_v5_train` trains cohort-centered query keys and differential MLA latent values alongside a Cholesky-initialized Hindsight InfoNCE retriever ($12{,}288 \to 128$), cluster-SVD orthogonalized answer-free reasoning strategy capsules (`Skill Engram`), 2-hop anti-cliché Gumbel-MMR `CreativePrimitive` capsules at `L37` paired with trigger-promoted `SchemaLock` capsules at `L41 + dfly.4`, and a rank-16 `DFly` Shared-Gumbel Race Adapter. For stochastic speculative decoding ($T > 0, \text{top\_p} = 1$), `gumbel_race::perturb` couples draft and target token draws under identical non-overlapping `Philox2x32-10` Gumbel streams (`2 * (token + 1)`), preserving the exact target marginal distribution $\operatorname{softmax}(z^{\mathrm{target}}/T)$ with zero entropy distortion while raising daily `T=0.9` speculative acceptance to **48.8%**.

## Why read memory at the output?

Consider a question that names a river. The useful sequence of subwords appears in the prompt at position $q$. When the model writes the answer at position $t$, the most recent tokens may just close a `<think>` block. A local dictionary lookup at $t$ misses the name.

Adding a projected donor vector to an early residual, $h'_\ell=h_\ell+\Delta h_\ell$, creates three problems.

1. **Transport across positions.** The target never learned to carry that unfamiliar signal from $q$ to $t$ across dozens of layers.
2. **Interference with native memory and routing.** A small change to a normalized query can affect the target’s own Engram gates or flip a later top-$K$ router decision.
3. **Intervention without confidence information.** An early layer cannot see the final answer margin. A correction can displace a correct, confident prediction.

EPCA reads an intermediate activation once and stores it alongside the donor lookup in a separate bank. The final normalized hidden state queries this bank. The unmodified `lm_head` produces the base logits first, so the gate can abstain before sampling.

```mermaid
flowchart LR
    subgraph Target["Frozen Target LLM (All Backbone Layers & Native Memory Untouched)"]
        TokB["Target Tokens x_{1..t}"] --> Tap["Mid-Layer Read-Only Context Tap h_{tap,q}"]
        Tap --> FinalH["Final Normed Hidden State h_{final,t}"]
        FinalH --> BaseLogits["Base Logits z_t^base = W_lm_head · h_{final,t}"]
    end
    subgraph Donor["Frozen Donor Engram (~200B N-gram Tables + Pretrained W_V)"]
        TokB --> LUT["UTF-8 Character-Boundary 16B Subword LUT"]
        LUT --> Hash["Multi-Head 2/3/4-gram Lookup e_q"]
        Hash --> DeCol["Donor W_V and shared-vocabulary bridge"]
    end
    Tap --> Bank["External Episodic Memory Bank {K_q, V_q}_{q <= t} + Null Sink Ø"]
    DeCol --> Bank
    FinalH --> XAttn["Causal Cross-Attention + Distance-Bucket Bias"]
    Bank --> XAttn
    BaseLogits --> Margin["Hard Base-Margin Gate M_t = z_(1) - z_(2) >= τ => Δz_t = 0"]
    XAttn --> Fuse["Δz_t = g_unc(M_t) · g_mem(t) · (W_lm_head · Δh_t)"]
    Margin --> Fuse
    BaseLogits --> Out["Final Logits z_t = z_t^base + Δz_t"]
    Fuse --> Out
```

### From a target token to a logit correction

1. **Preserve character boundaries.** Each target ID indexes a 16-byte entry containing the last four canonical donor BPE IDs at most. Special tokens, incomplete UTF-8 and lossy re-encodings reset the suffix. The streaming update takes $O(1)$ work per token. A speculative node reads only its ancestors and the committed prefix. Sibling branches cannot supply its suffix.
2. **Recover the donor’s features.** For each site, multiply the newest-first suffix by the donor’s odd multipliers and cumulatively XOR the terms. Use the 2-, 3- and 4-gram results modulo eight different primes per order. Decode the selected FP8 rows with UE8M0 scales. The pretrained $W_V$ separates useful components of the hashed rows. The shuffled control applies a deterministic nonzero cyclic shift within each head, preserving table shapes and changing every row address.
3. **Align the two unembeddings.** Let $X$ and $Y$ contain matching raw output rows from the target and donor, with target width $H$. Stream their sufficient statistics, solve the ridge system by Cholesky and initialize the value projection by randomized SVD of $\Pi W_V$. The key initialization also uses the donor’s `q_weight` and `k_weight`.

$$
(X^\top X+\lambda I)\Pi = X^\top Y,\qquad
\lambda=0.05\,\operatorname{tr}(X^\top X)/H .
$$

4. **Build an episodic bank.** Combine the read-only context tap and projected donor keys. A residual value MLP refines the two value projections. Each head attends causally to live $(K_q,V_q)$ entries and a learned null sink $(k_\varnothing,0)$. Distance biases, per-head sigmoid gates and the sink let individual heads ignore irrelevant matches.
5. **Abstain on confident steps.** With special-token cutoff $S$, compute the top-two margin on the **base** logits. The hard conformal base-margin gate uses the following rule.

$$
M_t = z^{\mathrm{base}}_{t,(1)} - z^{\mathrm{base}}_{t,(2)}, \quad
g_t = \alpha\,\mathbf{1}[\arg\max z^{\mathrm{base}}_t < S]\,
\operatorname{clip}\!\left(\frac{\tau-M_t}{\delta}, 0, 1\right).
$$

$$
z_{t,i} = z^{\mathrm{base}}_{t,i} +
\mathbf{1}[i < S]\,g_t\, (W_{\mathrm{lm\_head}}\Delta h_t)_i .
$$

Closed rows skip the attention read and keep the original logits bit for bit. Columns $i\ge S$ are always protected. This guarantee applies to a single step with the same prefix. An earlier change in the sampled history can still change subsequent predictions. The calibrated threshold is empirical and carries no distribution-free guarantee of task accuracy.

## Reference configuration and profiles

| Setting | Reference value | Meaning |
| --- | --- | --- |
| Target canonical Engram base | **92,620** | Maximum canonical ID plus one. Hy4.1 has 120,818 raw tokens and about 63.5B native memory parameters at layers 1, 11, 21 and 31. The native hash uses the canonical base. |
| Donor canonical Engram base | **99,092** | DeepSeek V4.1 Flash 1214, layers 1 and 14, 48 prime heads across orders 2/3/4, E4M3FN tables with one UE8M0 scale per 32 values and pretrained $W_V$. |
| Layer inputs | L13 (v2.1) or L11/21/31 (v3.1 and v3.2) | Zero-based, read-only. FP32 `mean4` over four iHC streams or a single stream. |
| Geometry | 8 heads × 64, $J=512$, value MLP $K=256$ | Four nonlocal heads require $t-q\ge2$. Four allow $t-q\ge0$. Eight log-distance buckets start at 0, 1, 2, 4, 8, 16, 32 and 64. Each head has a null sink. |
| `tau_margin` | **2.40** | At $M_t\ge2.40$ the correction is exactly `0.0`. A winning special token also closes the gate. |
| `delta_margin` | **1.00** | Full strength at $M_t\le1.40$ with a linear ramp to zero. The reference special cutoff is 120,000. |
| `prompt_bank` | `true` | Freeze bank writes during this turn’s decode. Earlier assistant turns enter the bank when included in the next prompt. |
| Sampling and reasoning | `temperature=0.9`, `top_p=1.0`, `reasoning_effort="high"` | The reference interactive settings are independent of memory strength. The evaluator explicitly uses `temperature=0`. |

`W_out` includes the base factor **0.15** exactly once. The scale below is the maximum nominal multiplier with the uncertainty gate open. It places no absolute bound on a logit.

| Request profile | API field | `alpha` | Max scale | Prefix KV and episodic bank |
| --- | --- | ---: | ---: | --- |
| Daily default | Omit `ds_engram_alpha` with the original defaults | 1.0 | **0.15** | Shared real-table prefix |
| Recall boost | `"ds_engram_alpha": 3.333333` | 3.333333 | **≈0.50** | Same prefix as daily, including the bank |
| Base | `"ds_engram": false` or `"ds_engram_alpha": 0` | 0.0 | 0.00 | Isolated disabled namespace |
| Shuffled control | `"ds_engram_shuffle": true` | 1.0 or 3.333333 | 0.15 or ≈0.50 | Isolated deranged-table namespace |

The reference serving system reused **1,564 of 1,567** prompt tokens across daily and boost. It reported over 90% multi-turn reuse, 16/16 layout and math checks, 14/14 JSON, tool and vision checks, and a move from 94 to 95 correct out of 97 on a factual holdout. These figures describe that deployment. The host engine manages KV reuse. The included loopback server starts fresh for every request and rejects `ds_engram=false` combined with positive strength with HTTP 400.

## Build and test

Use a 64-bit little-endian host, Rust 1.88 or newer with Cargo, and a C/C++ compiler. Rust tests, extraction, bridging and the HTTP client work without CUDA or Python. For training and CUDA tests, use a CUDA GPU and a compatible CUDA 12.4+ toolkit with `nvcc`, cuBLAS and cuSOLVER. The test suites generate their own small inputs.

```bash
# Set REPO_URL to this repository's clone URL.
git clone "$REPO_URL" InTooDeep
cd InTooDeep
cargo test
cargo build --release
```

On Linux, use GNU Make with a CUDA-compatible C++20 compiler (SHA-256 verification is self-contained in C++20 with no OpenSSL dependency).

```bash
make -C cuda -j
make -C cuda check
```

On Windows, install the MSVC x64 C++ build tools and run this from PowerShell. The script locates the compiler, builds both executables and runs both checks.

```powershell
.\cuda\build_windows.cmd
```

Both builds default to `-arch=native`. Override `ARCH` if you need a specific GPU architecture. The CUDA checks include finite differences against a double-precision loss, full-vocabulary calibration, tap immutability, streaming and speculative suffixes, derangement, gate and special-token protection, prefix restoration, prompt freeze, sharding and training/runtime forward parity.

### Optional Python integration tests

Use an environment with Python 3.10+ and a PyTorch build for your platform. The hook needs NumPy and PyTorch. Model capture and the example server also use Transformers, Accelerate and safetensors.

```bash
python -m pip install numpy torch transformers accelerate safetensors
```

After the Rust release and CUDA builds, run these from the repository root.

```bash
python -m py_compile scripts/vllm_epca_hook.py
python tests/pipeline.py
python tests/transformers_smoke.py
```

[The pipeline test](tests/pipeline.py) generates both indexed and single-file checkpoints, tests fused FP8 and standalone FP16 projections, trains small adapters, checks all 64 calibration settings on real and shuffled rows against PyTorch, and exercises reversible hooks. [The Transformers test](tests/transformers_smoke.py) saves a randomly initialized local Llama, verifies state capture and generation, then evaluates it over loopback. Neither test downloads a model.

## Prepare and train

The commands below use Bash. On Windows, use the corresponding `.exe` paths and join continued lines when using PowerShell. Replace `/path/to/target-model` and `/path/to/donor-model` with local Hugging Face checkpoint directories. Include `config.json`, `tokenizer.json` and the complete safetensors files with their index if sharded. The target also needs its normal Transformers configuration for Python capture.

### 1. Extract the donor and build the tokenizer bridge

```bash
./target/release/engram-graft extract \
  --donor-safetensors /path/to/donor-model \
  --out-dir ./work/donor_engram

./target/release/engram-graft bridge \
  --target-model /path/to/target-model \
  --donor-model /path/to/donor-model \
  --out-dir ./work/bridge
```

- [`extract`](src/extract.rs) reads the safetensors headers directly and streams the selected byte ranges. It accepts a directory, an index JSON or a single safetensors file. The two sites need `layers.<n>.engram.embed.weight`, its scale plane, a fused `wkv.weight` or separate `W_V`, `q_weight` and `k_weight`. It accepts common aliases and model prefixes. The donor head can be `head.weight` or `lm_head.weight`. The full reference tables alone occupy **about 203 GB** on disk. Reserve additional space for the checkpoints, projections, heads and sequence cache.
- [`bridge`](src/bridge.rs) accepts directories or individual `tokenizer.json` files. It reads the target’s native `engram_layer.lookup_table` when available, otherwise computes the normalized base. It verifies the reference vocabulary sizes and supports explicit `--target-base 92620 --donor-base 99092` checks. Use the complete target checkpoint to check the native mapping. The generic and model-specific LUT filenames contain identical bytes. Anchors keep the **raw** row IDs, while the hash uses **canonical** donor IDs.
- The reference donor uses 24 heads per site with a width of 256. The extractor also supports compatible smaller checkpoints with a multiple-of-32 width, a configured prime sequence and the same layout. The CPU maps `donor.egm` and reads only selected rows into the CUDA path. Large page misses can dominate runtime.

### 2. Capture frozen states, train and calibrate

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

[`data/train_sequences.jsonl`](data/train_sequences.jsonl) is a small format example. Use representative, disjoint training and validation documents for a real run.

- One line holds one contiguous sequence with `split` set to `train` or `val` and either `text` or `input_ids`. Supply both splits. Each sequence has $2\le L\le4097$ tokens. Optional `weights` are $L-1$ nonnegative cross-entropy weights. Optional `prompt_len` freezes the bank after that prefix. Zero or omission gives a fully causal bank during teacher forcing.
- `dump` runs the local target in evaluation mode and records the tap and final pre-head state for each next-token prediction. Set `--tap-layer` and `--special-base` for another target. `--device` defaults to `auto`. Only enable `--trust-remote-code` for model code you have reviewed. For Python-free import use `--states` with `input_ids`, `tap` and `final_h` on each line. Each matrix contains $L-1$ rows of width $H$ (a final unused row is accepted).
- `train` uses the frozen full-vocabulary head, teacher-forced cross-entropy, a base-hit KL penalty, a preservation hinge and shuffled-table nullification. The latter penalizes shuffled KL, residual energy and unnecessary memory use. Only the adapter receives clipped AdamW updates. Defaults are 24 epochs, `--lr 0.0003`, `--kl-retain 2.5` and `--kl-shuf 1.5`. A soft training gate gives way to the hard gate for calibration and inference.
- `calibrate` checks 63 $(\tau,\alpha)$ pairs and a disabled baseline. By default a candidate may lose at most 0.2% of the base model’s correct next-token predictions. Mean real negative log-likelihood must not increase and the shuffled mean may rise by at most 0.002. The sweep rewards improvement over both controls and can select `alpha=0`. It writes `work/epca_v21.epca.calibration.json`. Add `--out ./work/calibrated.epca` to save a separate adapter with the selected defaults. The examples below use the original profiles.

Both `train` and `calibrate` accept `--shards 1` (default), `2`, `4` or `8`. These are partitions of the donor projection columns. The CUDA code cycles partitions across visible GPUs, sums partial projections on the primary device using host staging and leaves the full head and optimizer on that device. A single GPU can exercise every partition count. The whole target must still fit the chosen capture device map, and the primary GPU needs space for the head and training workspace.

### Training v3.1

Keep the extraction and bridge steps. Use a separate cache and output file for v3.1. Append `--arch v31 --tap-layers 11,21,31` to the `dump` command above. For `--states`, replace `tap` with `taps`, an array of three raw matrices in layer order. Keep `final_h` unchanged. Training infers the architecture and validates explicit overrides.

Add `--arch v31 --margin-weight 0.5 --margin-target 0.5` to `train`. For the strongest non-gold base rival, the hinge penalizes a gold-minus-rival margin gain below the target. A second penalty compares the real and shuffled margins. Shuffled residual energy and base-correct KL retention remain active.

For two-phase training, add `--rho-cap 0.25 --think-open 120029 --think-close 120030`, adjusting the marker IDs to the tokenizer. Set `prompt_len` to the actual prompt boundary and include labeled reasoning and answer tokens. The default cap is zero. Run `calibrate` with the matching cache and weights.

### Training v3.2

Use `dump --arch v32 --tap-layers 11,21,31` with the other dump options above and `--out-dir ./work/multi`, or reuse a matching v3.1 `EPCASEQ3` cache. Select `--arch v32` explicitly for training. A three-tap cache still defaults to v3.1. Adjust marker IDs for your tokenizer.

```bash
./target/release/engram-graft train --arch v32 --cache ./work/multi \
  --bridge ./work/bridge --rho-cap 0.25 --think-open 120029 --think-close 120030 \
  --no-order-gate --error-importance 2.5 --out ./work/epca_v32.epca
```

`--error-importance` multiplies CE on base errors at positive-weight positions. Use the sequence weights to select factual targets. The multiplier leaves KL, margin penalties and correct predictions unchanged. Optional `--order-gate` learns six sigmoid gains (sites 0 and 1 × orders 2, 3 and 4) on the local features. The default `--no-order-gate` preserves **1.0×** amplitude of the `SVD(Pi W_V)` basis. This was the strongest balanced setting with `local_scale=0.5`, the training and calibration scale. Run `calibrate` as above with the multi-tap cache and v3.2 weights.

### Frozen v3.3 reader and prospective v4.0 bank

Use an `EPCASEQ3` cache with separate `train`, `cal` and `val` documents. The optional `cal` split is stored in `cal/sequences.bin`. For older two-way caches the v4.0 tools reserve primary documents by hashing their zero-based ordinal (one bucket of eight, falling back to the last document if needed). For a preregistered run, separate Cal before fitting B1. Set `prompt_len` to the reasoning boundary or zero for prose. Prose windows start at target 8 and advance by 32 tokens.

Run from the repository root. The inventory builder only needs a C++20 compiler (`make -C cuda epca_cue_inventory` or `cuda\build_windows.cmd --inventory-only`). Run `python tests/pipeline.py --host-check` after building the release CLI and the inventory builder to check split isolation and raw rank projections. The remaining stages require the CUDA build.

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

Use identical supplemental Fit paths and reasoning marker IDs for extraction and training. Pass `--pad-id` to extraction if the donor pad differs from 2. Imports accept a file or a directory containing a single `.epca`. A raw `--rank-file` holds F then W_K for each site, row-major FP32, with that rank's columns in order 2, 3, 4. The trainer verifies all eight projection fingerprints, the LUT and the admitted document frequencies.

Stage 0 measures per-token veto, amplitude and pathway ceilings on Val. Fit credits each cue by its NLL gain over frozen B1 after subtracting any positive shuffled gain. Cal selects the trust cap from 0, 0.0625, 0.125, 0.20 and 0.25. E and D must preserve top-1 hits, D must preserve NLL and E must improve NLL to enable `B₀`. The Val report pairs every arm with Base and compares `B'` through F with A. C also compares against `B'` and E against F. `B'` zeros both donor projections. D uses frequency-matched distractors. F shuffles only the prospective donor.

Keep `adapter.epca` and its SHA-256-bound `cues.bin` together in a dedicated directory. `EPCAW040` stores the frozen selective reader and 13 additional tensors. `EPCART40` stores the canonical grams and 128-dimensional embeddings. Set the prompt length before chunked prefill and include the last prompt predictor in the logits call. CUDA and Python build `B₀` once at that boundary. Prefix snapshots keep raw tap history for reusing a prefix with a different suffix. Runtime overrides `EPCA_PROSPECTIVE_K` (`0–32`) and `EPCA_PROSPECTIVE_RHO` (`0–0.25`) take precedence over their `HY41_` aliases. Zero disables `B₀`.

### Files and interoperability

[`include/epca_format.h`](include/epca_format.h) defines the little-endian, versioned C and C++ layout.

| File | Contents |
| --- | --- |
| `donor_engram/donor.egm` | `EPCAEGM1` header with prime sizes, multipliers and offsets, followed by two FP8 planes and two UE8M0 planes |
| `donor_engram/{lm_head,wkv0,wkv1,q0,q1,k0,k1}.bin` | `EPCAMAT1` frozen matrices for initialization |
| `bridge/target_to_donor_lut.bin` or `bridge/hy41_to_ds1214_lut.bin` | Raw 16-byte `SubwordEntry` array, four packed 24-bit IDs per entry |
| `bridge/anchors.bin` | `EPCAANC1` raw target/donor pairs. The trainer also reads `HY41ANC1`. |
| `seq_cache/` | `target_head.bin`, `cache.json` and `sequences.bin` for each split. `EPCASEQ1` has one tap plane, `EPCASEQ3` has three. The final state follows. |
| `*.epca` | 4 KiB header then row-major FP32 tensors. `EPCAW001` has 17 tensors, `EPCAW031` has 19 or 28 with reasoning. `EPCAW032` (`epca-ecphoric-v32-f32-le-row-major`) has 33 including the reasoning weights, or 34 with order gating. `EPCAW033` adds the two-stage utility gate, and `EPCAW040` (`epca-prospective-v40-f32-le-row-major`) adds the 13 prospective `B₀` tensors paired with `cues.bin` (`EPCART40`). |

Keep the matching donor table, LUT and adapter together. The tags cover the LUT and table header. They help detect mismatched layouts and do not verify the full model payload.

## Attach the adapter

Both Python entry points detect the version. For custom v3.1 or v3.2 layouts pass three modules in `tap_module`. In CUDA call `session.prepare(lm_head)` at startup or let the first `apply` fold it. Pass three consecutive `[n,H]` tap planes as one `M(n,3*H)` buffer in layer order. Check `session.needs_tap(tokens)` before decode chunks that may open a reasoning block. For a fixed prompt boundary, call `session.set_prompt_length(n)` or `adapter.reset(prompt_len=n)` before prefill. `adapter.generate` uses the supplied prompt length automatically.

### CUDA

[`cuda/epca_io.cuh`](cuda/epca_io.cuh) provides a file-backed `epca::Session` for engine integrations. This excerpt assumes a vector of prompt IDs and row-major FP32 device matrices (`epca::M`) for the tap, base logits, final hidden states and output head. Create the device context before allocating the matrices.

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

Pass a fifth constructor argument to select a shard count. The session checks the file tags, keeps accepted IDs in sync with the bank and applies corrections in place to eligible logits. With reasoning and continuation off, decode needs no taps. v3.2 still reads the local donor when its scale is positive. For a speculative tree, pass topologically ordered parents to `stage(ids, tap, parents)` with `-1` for the root, then `commit(count, path)` with the accepted slot indices. `commit(0)` rolls back the entire step. Use `begin(profile)` and `restore(prefix, prompt_ids)` for a new request. By default snapshots stay within their originating session.

### Committed-Bank Continuation

Set `continuation_enabled=true` on the CUDA profile or `continuation_enabled=True` at Python attachment. The default is off. Capture all decode taps when enabled. The current `B_P` stays read-only and the backbone KV remains reusable. Accepted rows beyond the prompt become available to future turns through `flush_continuation()` followed by `snapshot()`. Only tokens already processed by the backbone have taps. Feed any remaining sampled token with the next prompt.

- During decode, `frozen_read_limit == prompt_len` and `frozen_read_limit <= bank_materialized_tokens <= committed_tokens`. Flushing leaves current logits unchanged.
- Python supports `memory.stage(ids, taps, parents=parents)`, `memory.correct(...)` and `memory.commit(count, path)`. Omit parents for a linear prefix. In the eager worker pass `parents` to `feed(..., decode=True)` and call `adapter.commit`. The backbone must apply the same tree mask. Rejected siblings never reach a snapshot.
- For the next turn, restore only matching token IDs, set the new prompt length and process the remaining suffix. The single-user example server accepts `--continuation-enabled` and `--local-scale` (request override `ds_engram_local_scale`). It caches the last EPCA snapshot and rebuilds backbone KV on each request.

### PyTorch, Transformers and vLLM

[`scripts/vllm_epca_hook.py`](scripts/vllm_epca_hook.py) works without the CUDA binaries after training. Use an eager causal LM with a full, dense, floating-point linear `lm_head`. The following example assumes `model` is loaded and `input_ids` has shape `[1, length]` on the embedding device, without padding.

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

A read-only hook copies the input to each selected layer. One pre-head hook prepares the bank. A reversible wrapper reads the original logits and fuses the correction before sampling. Omit the profile arguments to use the manifest defaults. `adapter.generate` starts a new, single-sequence cached Transformers generation. For a custom PyTorch loop, call `adapter(input_ids, use_cache=True)` for prefill and `adapter(new_ids, decode=True, past_key_values=kv, use_cache=True)` for each incremental step. Reset between requests.

For **eager vLLM**, integrate inside the worker that owns the model. Some workers call `compute_logits` directly. `attach_vllm` wraps that boundary and takes the same paths. In the worker’s forward loop, the sequence of calls is as follows.

```python
from scripts.vllm_epca_hook import attach_vllm

adapter = attach_vllm(worker_model, *paths, alpha=1.0)
adapter.feed(prompt_ids)
hidden = worker_model(input_ids=prompt_ids, positions=positions)
logits = worker_model.compute_logits(hidden[-1:])
adapter.remove()
```

Keep the adapter installed through decode and call `feed(new_ids, decode=True)` before each subsequent forward. Pass `positions=...` to `feed` for selected absolute query rows other than the last rows. If a worker skips logits on a prefill chunk, call `adapter.finish_prefill()` after its backbone forward. Supply `tap_module`, `head_module` or a read-only `tap_input(args, kwargs)` for custom layouts. The reference hook supports one unpadded sequence and an unsharded output projection. Batched scheduling, graph replay, tensor-parallel logits, model-specific logit transforms and server routing need engine integration.

For shared prefixes, save `snap = adapter.snapshot()` after prefill. Restore with `adapter.reset(prefix=snap, reuse=n, alpha=3.333333)` and feed only the suffix. The caller must check the matching first $n$ token IDs, restore the same backbone KV prefix and include `adapter.memory.namespace` in the cache key. A different adapter or a switch between the real, shuffled and disabled classes cannot restore the real snapshot.

## Run a three-arm evaluation

Use an endpoint that honors `ds_engram`, `ds_engram_alpha` and `ds_engram_shuffle`. A stock OpenAI-compatible endpoint may reject or ignore them. For single-request greedy text evaluation with a Transformers chat template, start the [local example server](scripts/serve_epca.py) in one terminal.

```bash
python scripts/serve_epca.py \
  --target-model /path/to/target-model \
  --weights ./work/epca_v21.epca \
  --egm ./work/donor_engram/donor.egm \
  --lut ./work/bridge/target_to_donor_lut.bin
```

In a second terminal, run the same cases first with the donor disabled, then with deranged rows, then with real rows. Use the same positive strength for the two active arms.

```bash
./target/release/engram-graft eval --url http://127.0.0.1:8000 --suite ./bench/public_3suite.jsonl --alpha 0.0 --out ./results/base.json
./target/release/engram-graft eval --url http://127.0.0.1:8000 --suite ./bench/public_3suite.jsonl --alpha 3.333333 --shuffle --out ./results/shuffled.json
./target/release/engram-graft eval --url http://127.0.0.1:8000 --suite ./bench/public_3suite.jsonl --alpha 3.333333 --out ./results/epca.json
./target/release/engram-graft compare ./results/base.json ./results/shuffled.json ./results/epca.json
```

[`bench/public_3suite.jsonl`](bench/public_3suite.jsonl) contains three illustrative questions. The historical benchmark records are separate. Give every case a unique `id` and a `prompt` or `request.messages`. A string `expected` matches trimmed text exactly. An array accepts any normalized alternative. With `expected_keywords` every group must match and alternatives within a group are ORed. Optional `forbidden_chars` flag unwanted output. Tool-call cases require a server that supports tools.

`eval` fixes temperature at zero, top-p at one and the first seed at 1214. It increments the seed per case. Use `--model`, `--max-tokens`, `--seed`, `--timeout` or `--effort omit` as needed. Set `EPCA_API_KEY` for a server that requires a bearer token. The server and chat template determine support for reasoning effort.

`eval` separates `<think>…</think>` or `reasoning_content` from the visible answer and records completion, truncation, script diagnostics, latency and available token counts. A truncated partial hit does not count as a completed hit. `compare` checks the paired cases and decoding settings, reports wins, losses and ties, and computes the exact two-sided binomial sign test on discordant completed-hit outcomes. Review reports before sharing, as they include prompts and generated text.

## Reference results

### EPCA v3.3 & v4.0 (Prospective Bank B₀) Six-Arm Counterfactual Evaluation & Native Engram Ablation

Evaluated on the locked **1,241 unseen validation documents** (**51,549 tokens**, **6,988** `entity_start_nonlocal` tokens) using strictly Fit-only mined cues (`16,384` cues, zero Cal/Val document or 16-token span overlap; GPU top-32 cue scoring measured **0.084 ms**):

| Arm / Generation | `entity_start_nonlocal` Top-1 (NLL) | Overall Top-1 (NLL) | Paired Comparison & Exact Two-Sided Sign Test |
| --- | ---: | ---: | --- |
| Base (`Hy4.1 Flash`, ungrafted) | 36.76% (4.7861) | 46.03% (3.5296) | Reference frozen backbone (native 63.5B Engram active) |
| EPCA v2.1 (single-tap L13) | 40.35% | — | +3.59 pt over Base |
| EPCA v3.1 (asymmetric L11/21/31 + `B_R`) | 48.18% (3.3632) | 48.63% | 879W / 81L vs Base |
| EPCA v3.2 (ecphoric dual-pathway) | 50.14% (3.1802) | 49.06% (3.2023) | 999W / 64L vs Base |
| **A · EPCA v3.3** (two-stage utility gate, $\tau=3.75, \theta=0.50$) | **53.84%** (3.0575) | **50.12%** (3.1742) | **2,230W / 126L** vs Base (doc NLL 1,073W / 11L) |
| **B' · Oracle cues, zero donor** ($F_0 = F_1 = 0$) | 53.84% (3.0575) | 50.12% (3.1742) | **0W / 0L** vs A (`p = 1.00` — cue IDs alone carry zero gain without donor values) |
| **C · Gold-excluded oracle future cues + real donor** ($K=16$) | 54.72% (3.0144) | 50.27% (3.1670) | 105W / 27L vs A (`p = 4.66e-12`) |
| **D · DF-matched random cues + real donor** ($K=16$) | 53.96% (3.0411) | 50.18% (3.1709) | Frequency-matched distractor control |
| **F · Learned v4.0 cues + shuffled DeepSeek donor** ($K=16$) | 53.79% (3.0529) | 50.12% (3.1734) | **28W / 24L** vs A (`p = 0.678` — null when donor rows are deranged) |
| **E · EPCA v4.0 ($K=8$) + real 196.6B donor** | **55.29%** (2.9845) | **50.41%** (3.1608) | **211W / 58L** vs A (`p = 1.36e-21`); **206W / 62L** vs Shuffled F (`p = 3.12e-19`) |
| **E · EPCA v4.0 ($K=16$) + real 196.6B donor** | **55.34% (2.9734)** | **50.45% (3.1587)** | **2,412W / 138L (17.5:1)** vs Base; **235W / 65L** vs A (`p = 9.41e-24`); **224W / 58L** vs Shuffled F (`p = 3.49e-24`, doc NLL `p = 3.71e-50`) |

Notably, prospective semantic retrieval in **EPCA v4.0** ($55.34\%$) surpassed both retrospective Stage-0 single-step ceilings on frozen v3.3 (`veto_oracle` $54.72\%$ and `pathway_oracle` $54.95\%$, within $2.60\text{ pt}$ of the unconstrained `amplitude_oracle` $57.94\%$), proving that pre-activating unmentioned donor $N$-grams from semantic context unlocks strictly new parametric knowledge from the 196.6B DeepSeek table rather than merely re-weighting retrospective cues.

**Target Native Engram Layer-by-Layer Ablation (`Hy4.1 Flash`, 63.5B across Layers 1, 11, 21, 31, Thinking `high`, ungrafted):** Disabling all four native Engram layers dropped `blind_fact34` from **32/34** to **28/34** and inflated average `<think>` length by **+30%** (`505.9 → 656.0` tokens) as the model compensated via longer chain-of-thought search, while closed-world arithmetic and character layout (`dress27`) stayed **16/16 (100%)**. Layer 31 carried the largest single-layer factual impact when muted (`32/34 → 31/34`), motivating EPCA’s non-destructive preservation of all four native Engram layers.

### Live TP8 Generation: EPCA v4.0 + Philox Shared-Gumbel + EPCA v5.1 (`L37 + L41` Virtual Memory KV)

Evaluated end-to-end on an eight-node TP8 Blackwell (`SM121a`) cluster with calibrated `DFly2.1` speculative tree verification (`EPCA` top candidate injected as speculative tree branch + strict adaptive history lookup + `Philox2x32-10` Shared-Gumbel coupling at `T=0.9, top_p=1.0, reasoning_effort=high`):

| Suite / Metric | Base (`Hy4.1 Flash`) | `EPCA v4.0` + Shared-Gumbel | `EPCA v4.0 + v5.1` (`L37+L41` Virtual KV) | Key Observations |
| --- | ---: | ---: | ---: | --- |
| `blind97` factual holdout (97 items, Thinking `high`) | 95.9% (93/97) | **97.9% (95/97)** *(daily)*<br>**99.0% (96/97)** *(boost)* | **97.9% (95/97)** at **125.1 tok/s** | All-time high **96/97** at boost `alpha=3.333`; cuts errors 4 → 1 |
| `blind_fact34` factual holdout (34 items, Thinking `high`) | 91.2% (31/34) | **97.1% (33/34)** | **97.1% (33/34)** at **122.5 tok/s** | **+5.9 pt** over Base right at daily `alpha=1.0` |
| `novel45` long-tail factual + technical (45 items) | 31.1% (14/45) | **40.0% (18/45)** | *(v4.0 readout retained)* | **+8.9 pt** overall recall lift |
| `wc2_skill_think` procedural reasoning (`Skill Engram`, 20 items, `T=0.9`) | — | 95.0% (19/20) · 2.42 s/item<br>*(292.7 `<think>` tok)* | **100.0% (20/20) · 2.25 s/item**<br>***(275.3 `<think>` tok, 128.3 tok/s)*** | **−6.3% matched `<think>` tokens**, **−7.2% to −9.1% wall-clock time** |
| `wc3_creative_schema` lateral concept + strict JSON/TOML/WGSL/TS schema (16 items, `T=0.9`) | — | 25.0% · schema 62.5%<br>*(5.79 s/item, 108.8 tok/s)* | **62.5% · schema 81.3%**<br>***(5.04 s/item, 116.1 tok/s)*** | **+18.8 pt** schema validity, **−13.0% wall time**; at stronger `rho=0.094`, real beat shuffled **50.0% vs 31.3% (+18.8 pt)** |
| `L37` One-Pulse Memory Carry Test (24 leak-free 2-hop items) | — | $M_{+4}=0.398,\; M_{+8}=0.400$ | **`L37` 1-pulse:** $M_{+4}=0.408,\; M_{+8}=0.412\text{–}0.428$<br>**`L41` 1-pulse:** $0.398 / 0.400$ *(0 carry)* | Single token pulse at `L37` shifts silent log-odds `+0.023..+0.041` over shuffled at `+4/+8` tok; `L41`-only has zero downstream MLA carry |
| `dress27` strict character layout & arithmetic (16 items, `T=0.9`, Thinking `high`) | 100% (16/16) | **100% (16/16)** at **132.5 tok/s** | **100% (16/16)** at **137.6 tok/s** | Zero regressions; **+14.3 tok/s** faster than `v3.2` (`123.3 tok/s`) |
| Daily 11-workload decode speed (`T=0.9, top_p=1.0, Thinking high`) | ~95 tok/s | **114.9 tok/s** *(48.8% accept)* | **112.1 tok/s** *(prose 88.9, doc_rewrite 151.7)* | `code_edit 171.2`, `tool_call 165.8–288.4`, `table 165.5`, `json 130.0–312.2`, `ja 80.5 tok/s`; 128K Cold Prefill **5,000 tok/s**, Warm Cache **0.079 s** (**1.66M eff tok/s**), 32K code decode **190.2 tok/s** |

### EPCA v3.2 on Hy 4.1 Flash + DeepSeek V4.1 Flash 1214

The reported runs used the **196.6B Engram** donor. The miniature tests check parity separately. On **1,241 unseen documents**, cells show Top-1 and, where reported, NLL. Wins and losses count changes against the base model. These documents contain no reasoning trace, so `B_R` is empty.

| Subset (tokens) | Base | v2.1 | v3.1 | v3.1 W/L | v3.2 | v3.2 W/L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `entity_start_nonlocal` (6,988) | 36.76% · 4.7861 | 40.35% | 48.18% · 3.3632 | 879W / 81L | **50.14% · 3.1802** | **999W / 64L** |
| `factual_or_entity` (19,063) | 53.06% · 3.3544 | — | 60.35% | 1,563W / 172L | **61.40% · 2.4694** | **1,731W / 141L** |
| All tokens (51,549) | 46.03% · 3.5296 | — | 48.63% | 1,605W / 267L | **49.06% · 3.2023** | **1,752W / 193L** |

For nonlocal entity starts, v3.2 won **15.6:1**. Order gating reached 49.46% (948W / 61L). Local-only reached 50.99% on this subset. Allowing high-margin rescue reduced accuracy to 46.58%, supporting the hard cutoff `tau=2.40`.

**Live generation** used eight nodes, TP8, Thinking ON, `reasoning_effort=high` and `tau=2.40`.

| Test | Base | EPCA v3.2 |
| --- | ---: | --- |
| `public_x_think_36` (SimpleQA, PopQA, MMLU-ProX-JA) | 55.6% (20/36) | **61.1%–63.9%**. Balanced `local_scale=0.5` scored 22/36 at both daily `alpha=1.0` and strong `alpha=3.333`. Daily with `local_scale=1.0` scored 23/36, including 91.7% MMLU-ProX-JA and 58.3% SimpleQA. |
| `novel45` rare factual subset | 46.7% | **56.7%** (+10.0 pt) |
| `dress27` strict character layout and arithmetic, `T=0.9` | — | **16/16 (100.0%)** at **123.3 tok/s** |

Fixed-length `T=0` decode with a lossless FP4 draft and pre-folded `W_corr` reached **95.7 tok/s** versus **94.7 tok/s** ungrafted. The 64K continuation reused **65,512 / 65,533** prefix tokens with **66.3 ms** time to first token. These timings depend on the serving engine and hardware.

### Unseen documents through v3.1

Reported offline teacher-forced prediction across **1,241 held-out documents** (**51,549 tokens** total, including **6,988** `entity_start_nonlocal` positions and **19,063** `factual_or_entity` positions):

| Subset | Base Top-1 | Shuffled Top-1 | EPCA v2.1 | EPCA v3 (2-hop) | EPCA v3.1 | EPCA v3.1 vs Base (wins / losses, two-sided sign test) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `entity_start_nonlocal` (6,988 tokens) | 36.76% | 37.21% | 40.35% | 44.96% | **48.18%** | **879W / 81L** (+798 net, `p = 4.43e-170`; vs Shuffled: 844W / 77L, `p = 5.76e-164`) |
| `factual_or_entity` (19,063 tokens) | 53.06% | 53.51% | — | — | **60.35%** | **1,563W / 172L** (+1,391 net, `p = 1.22e-280`; doc NLL 1,069W / 19L) |
| All tokens (51,549 tokens) | 46.03% | 46.16% | — | — | **48.63%** | **1,605W / 267L** (+1,338 net, `p = 2.31e-232`; doc NLL 1,158W / 83L) |

Because held-out documents contain no `<think>` reasoning trace (`B_R` is empty during offline scoring), this table isolates the prompt-bank (`B_P`) asymmetric multi-tap reader (`L11/21/31` keys + 1-hop `final_h` query + prompt-relative position bias + LUT-aligned contrastive margin training).

### Live generation and ablations (EPCA v3.1)

End-to-end generation with `EPCA v3.1` (`tap_layers=[11,21,31]`, `tau_margin=2.40`, `delta_margin=1.00`, `rho_cap=0.25`, `think_rho_cap=0.125`, `first_refresh=64`, `refresh_every=128`, pre-folded `W_corr` and CUDA device conditional gate):

| Benchmark | Profile / Mode | Base | Shuffled (`v3.1`) | `v3.1` (`B_P` only, `B_R` muted) | **`EPCA v3.1` (`B_P + B_R`, `think_scale=1.0`)** | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| PopQA + SimpleQA + MMLU-ProX-JA (36 items) | Daily (`alpha=1.0`, Thinking `high`, `T=0`) | 55.6% (20/36) | — | 55.6% (20/36) | **61.1% (22/36, +2W / 0L)** | Zero regressions at daily strength; SimpleQA **58.3%**, MMLU-ProX-JA **83.3%** (+8.3 pt each) |
| Long-tail factual + technical (`novel45`, 45 items / 30 factual) | Boost (`alpha=3.333`, Thinking `high`, `T=0`) | 33.3% (15/45)<br>Factual 46.7% | 31.1% (14/45)<br>Factual 46.7% | 31.1% (14/45)<br>Factual 46.7% | **37.8% (17/45) – 40.0% (18/45)**<br>**Factual 56.7% (+10.0 pt)** | 17/45 clean completed hits at `think_scale=1.0` (18/45 at `think_scale=0.75` / `0.0`; `v2.1` had 15/45 completed hits) |
| Blind factual holdout (97 items) | Daily (`alpha=1.0`, Direct, `T=0.9`) | 96.9% (94/97) | 96.9% (94/97) | — | **97.9% (95/97)** | 101.5 tok/s (+4.1% over `v2.1`) |
| Character layout & arithmetic (`dress27`, 16 items) | Daily (`alpha=1.0`, Thinking `high`, `T=0.9`) | 100% (16/16) | — | 100% (16/16) | **100% (16/16)** | Zero regressions (`tau_margin=3.25` dropped to 15/16, confirming `2.40`) |
| Fixed-length decode throughput (384 tok × 4 tasks) | `T=0` | 92.54 tok/s | — | — | **93.25 tok/s (daily) / 93.02 tok/s (boost)** | Zero throughput penalty; 64K prefix replay reused 65,496 / 65,499 tokens (66.3 ms TTFT) |

Ablating `think_scale=0` (post-`</think>` answer-only intervention) left the 36-item reasoning suite at 21/36 (SimpleQA 50.0%), confirming that upstream lookup *inside* `<think>` is required before the model commits to an incorrect candidate with high logit margin ($M_t \gg 2.40$). Conversely, muting `B_R` while keeping `B_P` dropped daily `think36` from 22/36 to 20/36 and `novel45` from 17–18/45 to 14/45, confirming that periodic committed-prefix `B_R` refresh contributes alongside asymmetric multi-tap `B_P`.

### Earlier v2.1 evaluations

These are **reported results from the original EPCA v2.1 experiments** with the reference pair. They provide context for the design. The bundled miniature tests verify implementation behavior and the included example questions do not reproduce these scores. Accuracy is specific to the evaluated subsets.

| Benchmark | Mode | Before · Base | Shuffled table | After · EPCA v2.1 | Observed change |
| --- | --- | ---: | ---: | ---: | --- |
| OpenAI SimpleQA | Thinking on | 50.0% | 50.0% (±0.0 pt) | **58.3% (+8.3 pt)** | More exact dates and names |
| PopQA + SimpleQA + MMLU-ProX-JA | Thinking on | 58.3% | 55.6% (−2.8 pt) | **61.1%** | +2.8 pt over base, +5.6 pt over shuffled |
| Long-tail art, film and geography (`novel45_think`) | Thinking on | 46.7% | 46.7% (±0.0 pt) | **53.3% (+6.7 pt)** | Examples include *Guareña River* and *Landscape with Invisible Hand* |
| GPQA-style + MATH-500, 82 items | Thinking on | 100% (82/82) | 98.8% (81/82) | **100% (82/82)** | Both base and real memory retained all 82 hits |
| Stratified GPQA, MMLU-Pro and coding, 60 items | Thinking on | 98.3% (1 truncation) | 96.7% | **98.3% (0 truncations)** | GPQA thinking tokens −6.5%, MMLU-Pro latency −9.0%, coding 10/10 |
| Blind factual holdout, 34 items | Instant / thinking on | 97.1% / 595 tokens | 97.1% / — | **100% (34/34) / 554 tokens** | Median thinking length −6.9% |
| Long-tail parametric probe (`novel90`) | Direct | 25.6% (23/90) | 23.3% (21/90) | **30.0% (27/90)** | +4.4 pt over base, +6.7 pt over shuffled |

**Throughput.** The original inference engine skipped about 72–78% of candidate rows on real workloads and retained roughly **98–100%** of native decode throughput. The report records 240+ tokens/s for structured output and 106–134 tokens/s during sustained thinking with speculative verification and prefix reuse. Speed varies with hardware, cache residency, the target model and the serving engine. The Python hook prioritizes readability and parity.

## Limits and next steps

A static dictionary can only contribute information represented by its surface $N$-grams. A new API absent from the donor may see no improvement. Accuracy can also fall when an ambiguous match opens the gate. Evaluate on held-out prompts and compare against both controls. The separate bank makes it possible to explore additional domain-specific memories, for example cinematography, graphic design or a codebase’s API.

## References and related work

- *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models* ([arXiv:2601.07372](https://arxiv.org/abs/2601.07372))
- *Trained Persistent Memory for Frozen Decoder-Only LLMs* ([arXiv:2603.22329](https://arxiv.org/abs/2603.22329))
- *Deep Fusion Memory: Final-Layer Parametric Cross-Attention for Frozen LLMs* ([arXiv:2610.25100](https://arxiv.org/abs/2610.25100))
- SeaKR and conformal logit-margin abstention ([arXiv:2406.19215](https://arxiv.org/abs/2406.19215), [arXiv:2405.01563](https://arxiv.org/abs/2405.01563))
- [NemoSand](https://github.com/RNA4219/NemoSand) · [engram-glimmer](https://github.com/momonja/engram-glimmer)

## License

[MIT](LICENSE). The repository contains no third-party model weights. Obtain the checkpoints from their distributors under the respective licenses.
