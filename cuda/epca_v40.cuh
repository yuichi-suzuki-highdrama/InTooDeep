#pragma once
// Included in epca::fit after the selective reader and calibration code.
using Ids = vector<int>;
using Results = vector<Prediction>;
using Docs = vector<Doc>;
inline M clone_matrix(M x) {
    M y(x.r,x.c);
    CU(cudaMemcpyAsync(y.p,x.p,4*x.size(),cudaMemcpyDeviceToDevice));
    return y;
}
struct Inventory {
    const Tables *tables = nullptr;
    vector<Cue> cues;
    map<Gram, int> ids;
    map<uint32_t, Ids> bins;
    map<int, map<int, int>> lexical;
    M real, shuf;
    int size() const { return int(cues.size()); }
    int add(Cue c) {
        int i = size();
        require(c.df && all_of(c.gram.begin(), c.gram.end(), [&](int x) { return unsigned(x) < tables->h.donor_base; }) &&
                    specificity(c.gram,tables->h.pad_id,tables->h.donor_base) && ids.emplace(c.gram, i).second,
                "invalid cue");
        cues.push_back(c);
        bins[c.df].push_back(i);
        return i;
    }
    void load(const fs::path &path, const fs::path &adapter, const Tables &t) {
        tables = &t;
        Mapping data(path), model(adapter);
        require(data.size >= sizeof(CueHeader), "truncated inventory");
        auto h = field<CueHeader>(data.p);
        require(!memcmp(h.magic, EPCA_CUE_INVENTORY, 8) && h.count && h.count <= MaxCues &&
                h.rank == UINT32_MAX && data.size == sizeof(h)+8212ull*h.count && h.lut_hash == t.lut_tag,
                "inventory header or LUT mismatch");
        for (int rank = 0; rank < 8; ++rank) {
            auto w = rank_projection(model,rank,t.table_tag,t.h.width);
            require(tag(w.data(),w.size()*4) == h.weights[rank], "inventory projection mismatch");
        }
        set<unsigned> endings;
        for (auto &x : t.lut)
            if (x.count) endings.insert(subword(x,x.count-1));
        auto p = data.p + sizeof(h);
        for (unsigned i=0; i<h.count; ++i,p+=sizeof(Cue)) {
            auto c = field<Cue>(p);
            require(endings.contains(c.gram[0]), "cue has no target");
            add(c);
        }
        for (M *m : {&real,&shuf}) {
            auto a = reinterpret_cast<const float *>(p);
            vector<float> values(a,a+1024*h.count);
            require(all_of(values.begin(),values.end(),[](float x){return isfinite(x);}), "nonfinite packed cue");
            *m = M(h.count,1024,values);
            p += values.size()*4;
        }
    }
    Suffix gram(const Doc &d,int pos) const {
        return suffix(tables->lut.data(),int(tables->lut.size()),d.tokens,pos,tables->h.pad_id);
    }
    template<class Fn> void each(const Doc &d,int a,int b,Fn fn) const {
        for (int j=a; j<b; ++j)
            cue_suffixes(gram(d,j),tables->h.pad_id,tables->h.donor_base,[&](Gram g){
                auto it = ids.find(g);
                if (it != ids.end()) fn(it->second,j);
            });
    }
    int anchor(const Doc &d,int p) const {
        for (int j=p-1; j>=max(0,p-64); --j) {
            auto x = gram(d,j);
            if (x.keep) return x.id[0];
        }
        return -1;
    }
    void index_fit(const Docs &docs) {
        vector<int> df(size());
        for (auto &doc_view : docs) {
            auto d = &doc_view;
            set<int> seen, doc;
            int prev = 0;
            for (int p = d->cot ? d->prompt : 8; p < (d->n+1); p += d->cot ? (d->n+1) : 32) {
                each(*d, prev, p, [&](int id, int) { seen.insert(id); });
                prev = p;
                set<int> future;
                each(*d, p, d->cot ? (d->n+1) : min((d->n+1), p + 32), [&](int id, int) {
                    if (!seen.contains(id))
                        future.insert(id);
                });
                auto &counts = lexical[anchor(*d, p)];
                for (int id : future)
                    counts[id]++;
            }
            each(*d, 0, (d->n+1), [&](int id, int) { doc.insert(id); });
            for (int id : doc)
                df[id]++;
        }
        for (int i = 0; i < size(); i++)
            require(unsigned(df[i]) == cues[i].df, "inventory DF differs from admitted Fit documents");
    }
};
bool disjoint(const Gram &g, const SubwordEntry &x) {
    if (!x.count) return false;
    for (int i=0; i<x.count; ++i)
        if (find(g.begin(),g.end(),int(subword(x,i))) != g.end()) return false;
    return true;
}
// The predictor at j sees input j and scores target j+1.
inline pair<int, int> bounds(const Doc &d, int target) {
    if (d.cot && target < d.prompt) return {0,0};
    if (d.cot)
        return {d.prompt, (d.n+1)};
    if (target < 8)
        return {0, 0};
    int p = 8 + (target - 8) / 32 * 32;
    return {p, min((d.n+1), p + 32)};
}
struct Window {
    const Doc *d;
    int p, end, first, limit;
    set<int> seen;
    Ids future, learned, noise, candidates;
};
struct Windows {
    vector<Window> rows;
    M psi, taps;
    Windows() = default;
    Windows(Batch &b, const Inventory &inv, bool fit, int k) {
        int H = b.x.c;
        vector<float> summary;
        for (int i = 0, j; i < b.n; i = j) {
            auto d = b.doc;
            int target = i+1;
            j = i + 1;
            auto [p, end] = bounds(*d, target);
            if (!p)
                continue;
            while (j < b.n && j+1 < end)
                ++j;
            auto &w = rows.emplace_back(Window{d, p, end, i, j});
            inv.each(*d, 0, p, [&](int id, int) { w.seen.insert(id); });
            if (fit) {
                set<int> used = w.seen;
                inv.each(*d, p, end, [&](int id, int) {
                    if (used.insert(id).second)
                        w.future.push_back(id);
                });
                auto it = inv.lexical.find(inv.anchor(*d, p));
                vector<pair<int, int>> lex;
                if (it != inv.lexical.end())
                    for (auto [id, n] : it->second)
                        if (!used.contains(id))
                            lex.emplace_back(-n, id);
                sort(lex.begin(), lex.end());
                // Sample a fresh bounded shortlist from the whole suffix set each epoch.
                shuffle(w.future.begin(), w.future.end(), rng);
                if (int(w.future.size()) > k)
                    w.future.resize(k);
                w.candidates = w.future;
                for (int a = 0; a < min(4, int(lex.size())); a++)
                    w.candidates.push_back(lex[a].second);
            }
            int n = min(p, 64);

            size_t off = summary.size();
            summary.resize(off + 4 * H);
            auto v = summary.data() + off;
            for (int s = 0; s < 3; s++)
                for (int h = 0; h < H; h++) {
                    float sum = 0;
                    for (int r=p-n; r<p; ++r)
                        sum += d->tap[(size_t(s)*d->n+r)*H+h];
                    v[s * H + h] = sum / n;
                }
            copy_n(d->hidden + size_t(p-1)*H, H, v + 3 * H);
        }
        if (!rows.empty()) {
            psi = M(int(rows.size()), 4 * H, summary);
            taps = M(psi.r, 3 * H);
            CU(cudaMemcpy2DAsync(taps.p, 12 * H, psi.p, 16 * H, 12 * H, psi.r, cudaMemcpyDeviceToDevice));
        }
    }
    void select(const Inventory &inv, M logits, int k, float tau, bool fit) {
        auto scores = logits.cpu();
        for (int i = 0; i < int(rows.size()); i++) {
            auto &w = rows[i];
            auto s = scores.data() + i * inv.size();
            for (int id = 0; id < inv.size(); id++)
                if (s[id] >= tau && !w.seen.contains(id))
                    w.learned.push_back(id);
            auto &top = w.learned;
            int n = min(k, int(top.size()));
            partial_sort(top.begin(), top.begin() + n, top.end(),
                         [&](int a, int b) { return s[a] == s[b] ? a < b : s[a] > s[b]; });
            top.resize(n);
            mt19937 gen(doc_bucket(int(tag(w.d->tokens,w.p*4))) ^ unsigned(w.p));
            auto &source = fit ? w.future : w.learned;
            set<int> used = w.seen;
            used.insert(source.begin(), source.end());
            for (int id : source) {
                auto &pool = inv.bins.at(inv.cues[id].df);
                int start = gen() % pool.size();
                for (int j = 0; j < int(pool.size()); ++j) {
                    int x = pool[(start + j) % pool.size()];
                    if (used.insert(x).second) {
                        w.noise.push_back(x);
                        break;
                    }
                }
            }
        }
    }
};
enum class CueMode { Oracle, Noise, Learned, Future, Single };
struct Selection {
    M spans, ids, owners, taps;
    int count = 0;
    Selection(Batch &b, const Windows &ws, const Inventory &inv, CueMode mode, int arg = 0,
              const Tables *lut = nullptr) {
        taps = ws.taps;
        vector<int2> layout(b.n);
        Ids cue, owner;
        auto append = [&](int row, int id) {
            cue.push_back(id);
            owner.push_back(row);
        };
        for (int i = 0; i < int(ws.rows.size()); ++i) {
            auto &w = ws.rows[i];
            int start = int(cue.size());
            if (mode == CueMode::Single) {
                if (arg < int(w.candidates.size()))
                    append(i, w.candidates[arg]);
            } else if (mode != CueMode::Oracle)
                for (int id : mode == CueMode::Learned ? w.learned
                              : mode == CueMode::Noise ? w.noise
                                                       : w.future)
                    append(i, id);
            for (int r = w.first; r < w.limit; r++) {
                if (mode == CueMode::Oracle) {
                    // Select independently per predictor, after removing every
                    // cue sharing ANY canonical piece with the next token.
                    start = int(cue.size());
                    auto d = b.doc;
                    int target = d->tokens[r+1];
                    auto gold = target < lut->lut.size() ? lut->lut[target] : SubwordEntry{};
                    set<int> selected;
                    for (int j = r+1; j < w.end && int(selected.size()) < arg; j++)
                        inv.each(*d, j, j + 1, [&](int id, int) {
                            if (int(selected.size()) < arg && !w.seen.contains(id) &&
                                disjoint(inv.cues[id].gram, gold) && selected.insert(id).second)
                                append(i, id);
                        });
                }
                layout[r].x = start;
                layout[r].y = int(cue.size()) - start;
            }
        }
        count = int(cue.size());
        if (count) {
            spans = upload(layout);

            ids = upload(cue);
            owners = upload(owner);
        }
    }
};
__global__ void cue_inputs(const float *packed, const int *ids, const int *owner, const float *ctx,
                           const float *bias, float *key, float *value) {
    int i = blockIdx.x, j = threadIdx.x;
    auto p = packed ? packed + ids[i] * 2 * J : nullptr;
    key[i * J + j] = ctx[owner[i] * J + j] + ((p ? p[j + J] : 0) + bias[j]);
    value[i * J + j] = p ? p[j] : 0;
}
template <bool back>
__global__ void prospective_mix(const float *mix, const float *rho, const float *bias, float cap, float *out,
                                float *dg = nullptr, float *db = nullptr) {
    int a = threadIdx.x / 32, id = blockIdx.x * A + a, l = threadIdx.x % 32, i = id * B + l;
    float s = sigmoid(rho[id] + bias[a]), trust = cap * s;
    if constexpr (back) {
        float d = warp_sum(mix[i] * out[i] + mix[i + 32] * out[i + 32]) * trust * (1 - s);
        if (!l) {
            dg[id] = d;
            atomicAdd(db + a, d);
        }
        out[i] *= trust;
        out[i + 32] *= trust;
    } else {
        out[i] = mix[i] * trust;
        out[i + 32] = mix[i + 32] * trust;
    }
}
__global__ void cue_context_grad(const int *owner, const float *dk, float *dctx, float *db) {
    int i = blockIdx.x, j = threadIdx.x;
    atomicAdd(dctx + owner[i] * J + j, dk[i * J + j]);
    atomicAdd(db + j, dk[i * J + j]);
}
struct ReadZero {
    M key, compressed;
    M raw, q, gate, rho, k, v, mix, logz, ps, out;
};
struct Prospective {
    int count, k;
    float tau, rho;
    vector<pair<string,Param *>> tensors;
    struct QueryParams { Param WQ, gQ, Wg, bg, sink, sb; };
    Param ret, embedding, wrho, brho, down, up, gk, bk;
    QueryParams q;
    M bias;
    int step = 0;
    Prospective(Model &m, int n, int width, float threshold) {
        int H = m.H;
        count = n;
        k = width;
        tau = threshold;
        rho = .25f;
        ret = normal(RetRank, 4 * H, 1.f / sqrtf(4.f * H));
        embedding = normal(n, RetRank, 1.f / sqrtf(RetRank));
        auto &p = m;
        q.WQ = clone_matrix(p.WQ.x);
        q.gQ = clone_matrix(p.gQ.x);
        q.Wg = clone_matrix(p.Wg.x);
        q.bg = clone_matrix(p.bg.x);
        q.sink = clone_matrix(p.sink.x);
        q.sb = clone_matrix(p.sb.x);
        wrho = constant(A, H, 0);
        brho = constant(1, A, 0);
        // A zero-initialized rank-16 residual starts exactly at the frozen tap constructor.
        down = normal(16, 3 * H, 1.f / sqrtf(3.f * H));
        up = constant(J, 16, 0);
        gk = clone_matrix(m.gK.x);
        bk = clone_matrix(m.bk->x);
        bias = constant(A, 8, 0);
        tensors = {{"W_ret", &ret},    {"W_Q_0", &q.WQ},        {"gamma_Q_0", &q.gQ},   {"W_g_0", &q.Wg},
                   {"b_g_0", &q.bg},   {"sink_key_0", &q.sink}, {"sink_bias_0", &q.sb}, {"W_rho_0", &wrho},
                   {"b_rho_0", &brho}, {"U_K_0_down", &down},   {"U_K_0_up", &up},      {"gamma_K_0", &gk},
                   {"b_K_0", &bk}};
    }
    void update(float lr) {
        ++step;
        auto apply = [&](Param &p) {
            adam<<<blocks(p.x.size()), 256>>>(p.x.p, p.g.p, p.m.p, p.v.p, p.x.size(), 1, lr,
                                              1 - powf(.9f, float(step)), 1 - powf(.999f, float(step)));
        };
        for (auto &[name, p] : tensors)
            apply(*p);
        apply(embedding);
    }
    M scores(M psi) { return mm(mm(psi, ret.x, false, true), embedding.x, false, true); }
    // Weighted multi-positive cross entropy over the entire unseen inventory.
    double retrieve(Windows &ws, M logits, const vector<vector<float>> &credit, bool back) {
        auto z = logits.cpu();
        double loss = 0;
        for (int i = 0; i < logits.r; i++) {
            auto &w = ws.rows[i];
            auto x = z.data() + i * count;
            for (int j : w.seen)
                x[j] = -INFINITY;
            double total = accumulate(credit[i].begin(), credit[i].end(), 0.);
            if (!total) {
                fill_n(x, count, 0.f);
                continue;
            }
            double peak = *max_element(x, x + count), den = 0;
            for (int j = 0; j < count; j++)
                den += exp(x[j] - peak);
            for (int j = 0; j < int(credit[i].size()); j++)
                loss += credit[i][j] * (peak + log(den) - x[w.candidates[j]]);
            for (int j = 0; j < count; j++)
                x[j] = float(total * exp(x[j] - peak) / den);
            for (int j = 0; j < int(credit[i].size()); j++)
                x[w.candidates[j]] -= credit[i][j];
        }
        if (back) {
            M dz(logits.r, count, z);
            mm(dz, mm(ws.psi, ret.x, false, true), true, false, 1.f / logits.r, embedding.g);
            mm(mm(dz, embedding.x), ws.psi, true, false, 1.f / logits.r, ret.g);
        }
        return loss / logits.r;
    }
    Attn fields(ReadZero &f, const Selection &s) {
        return {f.q.p,
                f.k.p,
                f.v.p,
                f.gate.p,
                q.bg.x.p,
                bias.p,
                q.sink.x.p,
                q.sb.x.p,
                f.mix.p,
                f.logz.p,
                f.ps.p,
                (const int2 *)s.spans.p};
    }
    ReadZero forward(Model &m, Batch &b, const Selection &s, M ctx, M packed) {
        ReadZero f;
        int n = b.n;
        f.out = M(n, J).zero();
        if (!s.count || !rho)
            return f;
        M value(s.count, J), act;
        f.key = M(s.count, J);
        f.compressed = mm(s.taps, down.x, false, true);
        ctx = mm(f.compressed, up.x, false, true, 1, clone_matrix(ctx), 1);
        cue_inputs<<<s.count, J>>>(packed.p, (int *)s.ids.p, (int *)s.owners.p, ctx.p, bk.x.p, f.key.p,
                                   value.p);
        f.k = M(s.count, J);
        rms<<<s.count * A, B>>>(f.key.p, gk.x.p, f.k.p, nullptr, nullptr);
        act = mm(value,m.V1.x,false,true);
        rt::activate<<<blocks(act.size()),256>>>(act.p,act.size());
        f.v = mm(act,m.V2.x,false,true,1,value,1);
        f.raw = mm(b.x, q.WQ.x, false, true);
        f.q = M(n, J);
        rms<<<n * A, B>>>(f.raw.p, q.gQ.x.p, f.q.p, nullptr, nullptr);
        f.gate = mm(b.x, q.Wg.x, false, true);
        f.rho = mm(b.x, wrho.x, false, true);
        f.mix = M(n, J);
        f.logz = M(n, A);
        f.ps = M(n, A);
        attention<false><<<n, 256>>>(fields(f, s), {}, (Target *)b.labels.p, n, false, 0);
        prospective_mix<false><<<n, 256>>>(f.mix.p, f.rho.p, brho.x.p, rho, f.out.p);
        return f;
    }
    void backward(Batch &b, const Selection &s, ReadZero &f, M grad) {
        if (!s.count || !rho)
            return;
        int n = b.n;
        M dq(n, J), dg(n, A), dr(n, A), dk(s.count, J), dv(s.count, J), db(A, 8);
        dk.zero();
        dv.zero();
        db.zero();
        prospective_mix<true><<<n, 256>>>(f.mix.p, f.rho.p, brho.x.p, rho, grad.p, dr.p, brho.g.p);
        Adj adj{dq.p, dk.p, dv.p, dg.p, q.bg.g.p, db.p, q.sink.g.p, q.sb.g.p, grad.p};
        attention<true><<<n, 256>>>(fields(f, s), adj, (Target *)b.labels.p, n, false, 0);
        M dkey(s.count, J), dctx(s.taps.r, J);
        dctx.zero();
        rms<<<s.count * A, B>>>(f.key.p, gk.x.p, dk.p, dkey.p, gk.g.p);
        cue_context_grad<<<s.count, J>>>((int *)s.owners.p, dkey.p, dctx.p, bk.g.p);
        mm(dctx, f.compressed, true, false, 1, up.g, 1);
        mm(mm(dctx, up.x), s.taps, true, false, 1, down.g, 1);
        M raw(n, J);
        rms<<<n * A, B>>>(f.raw.p, q.gQ.x.p, dq.p, raw.p, q.gQ.g.p);
        mm(raw, b.x, true, false, 1, q.WQ.g, 1);
        mm(dg, b.x, true, false, 1, q.Wg.g, 1);
        mm(dr, b.x, true, false, 1, wrho.g, 1);
    }
    void save(const fs::path &file, const Inventory &inv, rt::Weights &w) {
        ofstream f(file, ios::binary);
        f.exceptions(ios::failbit | ios::badbit);
        int h[] = {count, RetRank};
        f.write("EPCART40", 8).write((char *)h, 8);
        for (auto &c : inv.cues)
            f.write((char *)&c.gram, 16);
        auto e = embedding.x.cpu();
        require(all_of(e.begin(), e.end(), [](float x) { return isfinite(x); }), "nonfinite E_cue");
        f.write((char *)e.data(), 4 * e.size());
        f.close();
        Mapping payload(file);
        w.cues_sha256 = cue_digest(payload.p,payload.size);
        w.prospective = true;
        w.prospective_k = k;
        w.rho_0_cap = rho;
        w.tau_cue = tau;
        for (auto &c : inv.cues) w.grams.push_back(c.gram);
        auto all = w.tensors();
        auto it = all.end()-tensors.size();
        for (auto &[name,p] : tensors) {
            require(name == it->first, "prospective tensor order");
            *it->second = p->x;
            ++it;
        }
    }
};

__global__ void relevant(float *x, const float *coh, const float *base) {
    int i = blockIdx.x * J + threadIdx.x;
    x[i] = x[i] * coh[blockIdx.x * 12 + 11] + (base ? base[i] : 0.f);
}
// The original gate and its coherence features are stop-gradient throughout.
// Only the independent B0 trust gate can change its own correction.
struct Reader {
    const Tables &t;
    EpcaManifest meta;
    rt::Weights &w;
    M head;
    Projector projection;
    template<class Fn> void batches(const Docs &docs, Fn fn) const {
        for (auto &doc : docs) {
            Features f;
            f.init(doc,{},t,projection,head,meta.special_base,meta);
            auto b = f.batch(doc,meta.special_base);
            fn(b);
        }
    }
};
__global__ void cue_ce(float *z, int vocab, int special, const Target *labels, float inv) {
    int r = blockIdx.x;
    z += size_t(r)*vocab;
    auto y = labels[r];
    float peak = best_two(z,vocab).first.z, den = 0;
    for (int j=threadIdx.x; j<vocab; j+=256) den += expf(z[j]-peak);
    den = sum256(den);
    for (int j=threadIdx.x; j<vocab; j+=256)
        z[j] = j < special ? (expf(z[j]-peak)/den - float(j==int(y.gold)))*inv*y.u*(1+y.weight) : 0;
}
struct FrozenBatch {
    Batch &b;
    Model &m;
    const Reader &reader;
    Cache f;
    M ctx;
    FrozenBatch(Batch &batch, Model &model, const Reader &h, const Windows &ws)
        : b(batch), m(model), reader(h), f(m.forward(b,b.real)) {
        auto &w = h.w;
        vector<DemandInput> inputs;
        for (auto s : b.base) inputs.push_back({s.margin,s.first,s.second});
        M pre(b.n,16), prob(b.n,2), in = upload(inputs);
        demand_hidden<<<b.n,256>>>(b.x.p,w.demand.p,pre.p,m.H);
        fact_predict<<<blocks(b.n),256>>>(w.fact(),pre.p,(DemandInput*)in.p,f.coherence.p,(float2*)prob.p,b.n);
        auto p = prob.cpu();
        for (int i=0; i<b.n; ++i) {
            auto cfg = profile(h.meta);
            if (!b.phases.empty()) {
                cfg.alpha *= b.phases[i].scale;
                if (b.phases[i].tau) cfg.tau_margin = b.phases[i].tau;
            }
            auto s = b.base[i];
            b.y[i].u = rt::margin_gate(s.margin,int(s.top),b.special,cfg)*fact_power(p[2*i+1],w.threshold,w.power);
        }
        b.labels = upload(b.y);
        if (ws.psi.p) {
            int i = 0;
            for (auto u : {w.uk,w.uk1,w.uk2}) {
                ctx = mm(columns(ws.psi,i*m.H,m.H),u,false,true,1,ctx,float(i!=0));
                ++i;
            }
        }
    }
    Results predict(M side = {}, M grad = {}, float scale = 1, int pathway = 0) {
        auto read = f.combined;
        if (side.p || pathway) {
            // The pathway ceiling isolates prompt attention or local completion.
            auto z = clone_matrix(pathway == 1 ? f.mix : pathway == 2 ? f.episode : side);
            relevant<<<b.n,J>>>(z.p,f.coherence.p,pathway ? nullptr : f.combined.p);
            if (pathway == 2) {
                float minus = -1;
                BL(cublasSscal(blas,z.size(),&minus,z.p,1));
                float one = 1;
                BL(cublasSaxpy(blas,z.size(),&one,f.combined.p,1,z.p,1));
            }
            read = z;
        }
        Cache prediction;
        prediction.delta = mm(read,m.Wo.x,false,true,scale);
        Results result;
        for (int first=0; first<b.n; first+=256) {
            int n = min(256,b.n-first);
            auto z = logits(b,prediction,reader.head,first,n);
            auto y = b.labels.view(n,8,first*8);
            if (grad.p) {
                cue_ce<<<n,256>>>(z.p,z.c,b.special,(Target*)y.p,1.f/b.n);
                mm(mm(z,reader.head),m.Wo.x,false,false,1,grad.view(n,J,first*J));
            } else
                for (auto a : scores(z,y)) {
                    require(isfinite(a.nll), "nonfinite v40 prediction");
                    result.push_back({a.nll,a.top});
                }
        }
        if (grad.p) relevant<<<b.n,J>>>(grad.p,f.coherence.p,nullptr);
        return result;
    }
};
inline float hindsight_credit(double real, double shuffled) {
    require(isfinite(real) && isfinite(shuffled), "nonfinite hindsight utility");
    return float(max(0.,real-max(0.,shuffled)));
}
void train_v40(Model &m, Prospective &p, Docs fit, const Reader &heads, const Options &o,
               const Inventory &inv) {
    mt19937 gen(400);

    for (int epoch = 0; epoch < o.epochs; epoch++) {
        shuffle(fit.begin(), fit.end(), gen);
        double loss = 0, mass = 0;
        int measured = 0, positive = 0;
        heads.batches(fit, [&](Batch &b) {
            Windows ws(b, inv, true, p.k);
            if (ws.rows.empty())
                return;
            auto scores = p.scores(ws.psi);
            ws.select(inv, scores, p.k, p.tau, true);
            FrozenBatch frozen(b, m, heads, ws);
            auto base = frozen.predict();
            vector<vector<float>> credit(ws.rows.size());
            for (int j = 0; j < p.k + 4; j++) {
                Selection single(b, ws, inv, CueMode::Single, j);
                if (!single.count)
                    break;
                auto real = frozen.predict(p.forward(m, b, single, frozen.ctx, inv.real).out);
                auto shuf = frozen.predict(p.forward(m, b, single, frozen.ctx, inv.shuf).out);
                for (int i = 0; i < int(ws.rows.size()); i++) {
                    auto &w = ws.rows[i];
                    if (j >= int(w.candidates.size()))
                        continue;
                    double u = 0, v = 0;
                    for (int t = w.first; t < w.limit; t++) {
                        u += base[t].nll - real[t].nll;
                        v += base[t].nll - shuf[t].nll;
                    }
                    float gain = hindsight_credit(u,v);
                    credit[i].push_back(gain);
                    mass += gain;
                    positive += gain > 0;
                    measured++;
                }
            }
            for (auto &[name, a] : p.tensors)
                a->g.zero();
            loss += p.retrieve(ws, scores, credit, true);
            auto supervise = [&](CueMode mode, M packed, float penalty) {
                Selection s(b, ws, inv, mode);
                if (!s.count)
                    return;
                auto f = p.forward(m, b, s, frozen.ctx, packed);
                M g(b.n, J);
                if (penalty < 0)
                    frozen.predict(f.out, g);
                else {
                    // Gradient of penalty * ||m0||^2 / (2 * tokens * width).
                    float scale = penalty / g.size();
                    g = clone_matrix(f.out);
                    BL(cublasSscal(blas, g.size(), &scale, g.p, 1));
                }
                p.backward(b, s, f, g);
            };
            supervise(CueMode::Future, inv.real, -1);
            supervise(CueMode::Learned, inv.real, -1);
            supervise(CueMode::Learned, inv.shuf, o.kl_shuf);
            supervise(CueMode::Noise, inv.real, o.kl_retain);
            p.update(o.lr);
        });
        cerr << "v40 epoch " << epoch + 1 << " positive=" << positive << "/" << measured << " utility=" << mass
             << " retrieval CE=" << loss << endl;
    }
}
constexpr float caps0[] = {0, .0625f, .125f, .20f, .25f};
using Arms = array<Results, 6>;
Arms prospective_eval(Model &m, Prospective &p, const Docs &docs, const Reader &heads,
                      const Inventory &inv, const Tables &lut, ostream *cal) {
    Arms arms;
    double gains[5]{}, noise_nll[5]{};
    int noise_hits[5]{}, hits[5]{};
    heads.batches(docs, [&](Batch &b) {
        Windows ws(b, inv, false, p.k);
        FrozenBatch frozen(b, m, heads, ws);
        auto a = frozen.predict();
        if (ws.psi.p)
            ws.select(inv, p.scores(ws.psi), p.k, p.tau, false);
        Selection learned(b, ws, inv, CueMode::Learned), noise(b, ws, inv, CueMode::Noise);
        auto predict = [&](Selection &s, M packed) {
            if (!s.count || !p.rho)
                return a;
            return frozen.predict(p.forward(m, b, s, frozen.ctx, packed).out);
        };
        if (cal) {
            for (int i = 1; i < 5; i++) {
                p.rho = caps0[i];
                auto e = predict(learned, inv.real), d = predict(noise, inv.real);
                for (int t = 0; t < b.n; ++t) {
                    float gold = b.y[t].gold;
                    gains[i] += a[t].nll - e[t].nll;
                    noise_nll[i] += d[t].nll - a[t].nll;
                    hits[i] += int(e[t].top == gold) - int(a[t].top == gold);
                    noise_hits[i] += int(d[t].top == gold) - int(a[t].top == gold);
                }
            }
            return;
        }
        auto append = [&](int i, const Results &r) { arms[i].insert(arms[i].end(), r.begin(), r.end()); };
        Selection oracle(b, ws, inv, CueMode::Oracle, p.k, &lut);
        append(0, a);
        append(1, predict(oracle, {}));
        append(2, predict(oracle, inv.real));
        append(3, predict(noise, inv.real));
        append(4, predict(learned, inv.real));
        append(5, predict(learned, inv.shuf));
    });
    if (cal) {
        int best = 0;
        *cal << ",\"grid\":[";
        for (int i = 0; i < 5; i++) {
            bool feasible = hits[i] >= 0 && noise_hits[i] >= 0 && noise_nll[i] <= 0;
            *cal << (i ? "," : "") << "{\"rho_0_cap\":" << caps0[i]
                 << ",\"E_gain\":" << gains[i] << ",\"D_delta_nll\":" << noise_nll[i]
                 << ",\"E_delta_hits\":" << hits[i] << ",\"D_delta_hits\":" << noise_hits[i]
                 << ",\"feasible\":" << (feasible ? "true" : "false") << "}";
            cerr << "Cal rho=" << caps0[i] << " E gain=" << gains[i] << " hits=" << hits[i]
                 << " D hits=" << noise_hits[i] << " D delta NLL=" << noise_nll[i] << endl;
            if (feasible && gains[i] > gains[best])
                best = i;
        }
        *cal << "]";
        p.rho = caps0[best];
    }
    return arms;
}
// Exact two-sided paired sign test. Ties do not enter the denominator.
double sign_p(int wins,int losses) {
    int n = wins+losses, k = min(wins,losses);
    double p = 0;
    for (int j=0; j<=k; ++j)
        p += exp(lgamma(n+1.)-lgamma(j+1.)-lgamma(n-j+1.)-n*log(2.));
    return min(1.,2*p);
}
void run_v40(const Options &o, Corpus &data, const Tables &t, const Frozen &target) {
    Splits split(data,o.cache.parent_path(),o.supplements,t.lut,o.think_open,o.think_close);
    bool training = !o.inventory.empty();
    require(!split.cal.empty() || (!training && !o.import_v33.empty()), "missing Cal documents");
    EpcaManifest meta{};
    rt::Weights w;
    M head = target.load();
    if (!o.import_v33.empty()) {
        w = load(o.import_v33,meta);
        require(meta.version==33 && meta.hidden==data.h.hidden && meta.vocab==data.h.vocab &&
                meta.site_dim==t.site_dim() && meta.lut_tag==t.lut_tag && meta.table_tag==t.table_tag &&
                meta.special_base==data.h.special_base && meta.target_base==data.h.target_base &&
                meta.donor_base==data.h.donor_base && meta.tap_layer==data.h.tap_layer &&
                meta.tap_1==uint16_t(data.h.reserved) && meta.tap_2==data.h.reserved>>16,
                "incompatible v33 reader");
    } else {
        Options gate = o;
        gate.arch = "v33";
        gate.freeze = true;
        w = train(gate,data,t,target,meta);
        data.docs.swap(split.cal);
        calibrate(gate,data,t,head,&w,&meta);
        data.docs.swap(split.cal);
    }
    Model m(false,constant(meta.hidden,J,0),true,true,true,w.order_gate,meta.value_hidden);
    import_reader(m,w);
    m.selective = true;
    Reader reader{t,meta,w,head,Projector(w.f,w.wk,o.shards,true)};
    if (o.report.has_parent_path()) fs::create_directories(o.report.parent_path());
    ofstream out(o.report);
    out.exceptions(ios::failbit|ios::badbit);
    out << setprecision(10) << "{\"cal\":{\"tau_margin\":" << meta.tau_margin;
    Arms arms;
    if (training) {
        Inventory inv;
        inv.load(o.inventory,o.import_v33.empty()?o.import_v32:o.import_v33,t);
        inv.index_fit(data.docs);
        Prospective p(m,inv.size(),o.prospective_k,o.tau_cue);
        train_v40(m,p,data.docs,reader,o,inv);
        prospective_eval(m,p,split.cal,reader,inv,t,&out);
        out << ",\"rho_0_cap\":" << p.rho << ",\"prospective_k\":" << p.k << ",\"tau_cue\":" << p.tau;
        arms = prospective_eval(m,p,split.val,reader,inv,t,nullptr);
        if (o.out.has_parent_path()) fs::create_directories(o.out.parent_path());
        p.save(o.cues_out.empty() ? o.out.parent_path()/"cues.bin" : o.cues_out,inv,w);
        memcpy(meta.magic,"EPCAW040",8);
        meta.version = 40;
        meta.tensor_count += EPCA_PROSPECTIVE_TENSORS;
        save(o.out,meta,w);
    }
    Results base, veto, amp, path, frozen;
    Ids gold;
    reader.batches(split.val,[&](Batch &b) {
        FrozenBatch f(b,m,reader,{});
        auto a = f.predict();
        frozen.insert(frozen.end(),a.begin(),a.end());
        Results original;
        for (int i=0; i<b.n; ++i) {
            original.push_back({b.base[i].nll,b.base[i].top});
            gold.push_back(int(b.y[i].gold));
        }
        base.insert(base.end(),original.begin(),original.end());
        if (!o.ceilings) return;
        auto best = [&](Results &x, const Results &y) {
            for (int i=0; i<b.n; ++i) {
                auto score = [&](Prediction p){return pair{p.top == b.y[i].gold,-p.nll};};
                if (score(y[i]) > score(x[i])) x[i] = y[i];
            }
        };
        best(original,a);
        veto.insert(veto.end(),original.begin(),original.end());
        auto z = original;
        for (float scale : {.15f,.30f,.50f,.75f,1.5f}) best(z,f.predict({},{},scale));
        amp.insert(amp.end(),z.begin(),z.end());
        for (int i : {1,2}) best(original,f.predict({},{},1,i));
        path.insert(path.end(),original.begin(),original.end());
    });
    if (training)
        require(arms[0].size()==frozen.size() && !memcmp(arms[0].data(),frozen.data(),frozen.size()*sizeof(Prediction)),
                "B1 parity");
    out << "},\"val\":{";
    bool first = true;
    auto report = [&](const char *name,const Results &x,int arm) {
        double nll = 0;
        int hits = 0;
        for (size_t i=0; i<gold.size(); ++i) {
            nll += x[i].nll;
            hits += x[i].top==gold[i];
        }
        out << (first?"":",") << "\"" << name << "\":{\"tokens\":" << x.size()
            << ",\"nll\":" << nll/x.size() << ",\"hits\":" << hits << ",\"top1\":" << double(hits)/x.size();
        first = false;
        auto compare = [&](const char *label,const Results &y) {
            int wins=0, losses=0, dw=0, dl=0, i=0;
            for (auto &doc : split.val) {
                double gain=0;
                for (int j=0; j<doc.n; ++j,++i) {
                    int delta=int(x[i].top==gold[i])-int(y[i].top==gold[i]);
                    wins += delta>0;
                    losses += delta<0;
                    gain += y[i].nll-x[i].nll;
                }
                dw += gain>0;
                dl += gain<0;
            }
            out << ",\"" << label << "\":{\"wins\":" << wins << ",\"losses\":" << losses
                << ",\"p\":" << sign_p(wins,losses) << ",\"doc_wins\":" << dw
                << ",\"doc_losses\":" << dl << ",\"doc_p\":" << sign_p(dw,dl) << "}";
        };
        compare("vs_base",base);
        if (arm) compare("vs_A_b1_frozen",frozen);
        if (arm==2) compare("vs_B_prime",arms[1]);
        if (arm==4) compare("vs_shuffled",arms[5]);
        out << "}";
    };
    report("A_b1_frozen",frozen,0);
    if (o.ceilings) {
        report("veto_oracle",veto,-1);
        report("amplitude_oracle",amp,-1);
        report("pathway_oracle",path,-1);
    }
    const char *names[] = {"A_b1_frozen","B_prime_oracle_cue_nodonor","C_oracle_cue_real_donor",
                           "D_noisy_cue_real_donor","E_v40_learned_real_donor","F_v40_learned_shuf_b0"};
    if (training)
        for (int i=1; i<6; ++i) report(names[i],arms[i],i);
    out << "}}\n";
    out.close();
}

void check_v40_grad() {
    rng.seed(40);
    constexpr int H = 768;
    Model m(false, normal(H, J, .01f),true,true,true);
    m.bk->x = constant(1, J, 0);
    m.sink.x = normal(A,B,.4f);
    m.V2.x = normal(J,K,.02f);
    Prospective p(m, 5, 8, 0);
    Batch b;
    b.n = 3;
    b.x = normal(3, H, .25f);
    b.labels = upload(vector<Target>(3, Target{}));
    p.up.x = normal(J, 16, .02f);
    Windows ws;
    ws.psi = normal(1, 4 * H, .25f);
    ws.taps = ws.psi.view(1, 3 * H);
    auto &w = ws.rows.emplace_back(Window{nullptr, 0, 0, 0, 3});
    w.candidates = w.learned = {0, 1, 2};
    w.seen.insert(4);
    Inventory inv;
    inv.real = normal(5, 1024, .4f);
    Selection s(b, ws, inv, CueMode::Learned);
    M ctx = normal(1, J, .4f), probe = normal(3, J, .2f);
    vector<vector<float>> labels = {{.5f, .3f, 0}};
    auto objective = [&](bool backward) {
        auto f = p.forward(m, b, s, ctx, inv.real);
        if (backward)
            p.backward(b, s, f, clone_matrix(probe));
        auto a = f.out.cpu(), v = probe.cpu();
        return inner_product(a.begin(), a.end(), v.begin(), 0.) +
               p.retrieve(ws, p.scores(ws.psi), labels, backward);
    };
    for (auto &[name, a] : p.tensors)
        a->g.zero();
    objective(true);
    auto params = p.tensors;
    params.emplace_back("E_cue", &p.embedding);
    for (auto &[name, a] : params) {
        auto x = a->x.cpu(), g = a->g.cpu();
        double norm = sqrt(inner_product(g.begin(), g.end(), g.begin(), 0.));
        require(norm > 0 && isfinite(norm), "v40 missing gradient " + name);
        auto eval = [&](double step) {
            auto y = x;
            for (size_t i = 0; i < x.size(); i++)
                y[i] += float(step * g[i] / norm);
            CU(cudaMemcpy(a->x.p, y.data(), y.size() * 4, cudaMemcpyHostToDevice));
            return objective(false);
        };
        double eps = a->x.c >= H ? .001 : .01;
        double numeric = (eval(eps) - eval(-eps)) / (2 * eps);
        CU(cudaMemcpy(a->x.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        require(abs(numeric - norm) < .02 * norm + 2e-5,
                "v40 gradient " + name + " numeric=" + to_string(numeric) + " analytic=" + to_string(norm));
    }
    cout << "PASS v40 reader, trust and retriever finite differences\n";
}
