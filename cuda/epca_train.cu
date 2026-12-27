// Contiguous teacher-forced sequence training. All GEMMs are row-major.
// No model files are required for --grad-check.
#include "epca_io.cuh"
#include <cusolverDn.h>
#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <sstream>

namespace epca::fit {
using namespace std;
cusolverDnHandle_t solver;
mt19937 rng(314159);

struct Options {
    fs::path cache, head, bridge, donor, out, weights, report;
    int shards = 1, epochs = 24;
    float lr = 3e-4f, kl_shuf = 1.5f, kl_retain = 2.5f;
    string arch, taps;
    bool order_gate = false;
    float error_importance = 2.5f;
    int think_open = 120029, think_close = 120030;
    float cap = 0, margin_weight = .5f, margin_target = .5f;
    double max_loss_rate = .002;
    Options(int argc, char **argv) {
        set<string> seen;
        for (int i = 1; i < argc;) {
            string key = argv[i++];
            require(seen.insert(key).second, "duplicate " + key);
            if (key == "--order-gate" || key == "--no-order-gate") {
                require(seen.insert("order").second, "conflicting order gates");
                order_gate = key == "--order-gate";
                continue;
            }
            require(i < argc, "missing value " + key);
            string v = argv[i++];
            size_t used = v.size();
            if (key == "--arch")
                arch = v;
            else if (key == "--tap-layers")
                taps = v;
            else if (key == "--error-importance")
                error_importance = stof(v, &used);
            else if (key == "--rho-cap")
                cap = stof(v, &used);
            else if (key == "--margin-weight")
                margin_weight = stof(v, &used);
            else if (key == "--margin-target")
                margin_target = stof(v, &used);
            else if (key == "--think-open")
                think_open = stoi(v, &used);
            else if (key == "--think-close")
                think_close = stoi(v, &used);
            else if (key == "--cache")
                cache = v;
            else if (key == "--head")
                head = v;
            else if (key == "--bridge")
                bridge = v;
            else if (key == "--donor")
                donor = v;
            else if (key == "--out")
                out = v;
            else if (key == "--weights")
                weights = v;
            else if (key == "--report")
                report = v;
            else if (key == "--shards")
                shards = stoi(v, &used);
            else if (key == "--epochs")
                epochs = stoi(v, &used);
            else if (key == "--lr")
                lr = stof(v, &used);
            else if (key == "--kl-shuf")
                kl_shuf = stof(v, &used);
            else if (key == "--kl-retain")
                kl_retain = stof(v, &used);
            else if (key == "--max-loss-rate")
                max_loss_rate = stod(v, &used);
            else
                throw runtime_error("unknown argument " + key);
            require(!v.empty() && used == v.size(), "invalid " + key);
        }
        require(arch == "v32" || (!seen.count("order") && !seen.count("--error-importance")),
                "local training options require --arch v32");
        require(isfinite(error_importance) && error_importance >= 0, "invalid error importance");
        require(cap >= 0 && cap <= 1 && isfinite(margin_target + margin_weight) && margin_target >= 0 &&
                    margin_weight >= 0,
                "invalid margin or trust cap");
        require(!cache.empty() && !head.empty() && !bridge.empty() && !donor.empty() &&
                    (weights.empty() ? !out.empty() : !report.empty()) && valid_shards(shards) &&
                    epochs > 0 && isfinite(lr) && lr > 0 && isfinite(kl_shuf) && kl_shuf >= 0 &&
                    isfinite(kl_retain) && kl_retain >= 0 && max_loss_rate >= 0 && max_loss_rate <= 1,
                "use --grad-check or --cache FILE --head FILE --bridge DIR --donor DIR "
                "(--out FILE | --weights FILE --report FILE) [--shards 1|2|4|8]");
    }
};

M normal(int r, int c, float stddev) {
    vector<float> v(r * c);
    normal_distribution<float> gen(0, stddev);
    for (float &x : v)
        x = gen(rng);
    return M(r, c, v);
}
M tr(M a) {
    M b(a.c, a.r);
    float one = 1, zero = 0;
    BL(cublasSgeam(blas, CUBLAS_OP_T, CUBLAS_OP_T, a.r, a.c, &one, a.p, a.c, &zero, a.p, a.c, b.p, b.c));
    return b;
}
__global__ void regularize(float *a, int n) {
    float trace = 0;
    for (int i = threadIdx.x; i < n; i += 256)
        trace += a[size_t(i) * n + i];
    float reg = .05f * sum256(trace) / n;
    for (int i = threadIdx.x; i < n; i += 256)
        a[size_t(i) * n + i] += reg;
}
__global__ void clear_lower(float *a, int n) {
    EACH(i, size_t(n) * n) if (i / n > i % n) a[i] = 0;
}
void info(M status) {
    int x;
    CU(cudaMemcpy(&x, status.p, 4, cudaMemcpyDeviceToHost));
    require(x == 0, "solver info " + to_string(x));
}
// Cholesky of regularized X^T X in column-major lower = row-major upper U.
M chol(M a) {
    int n = a.c;
    regularize<<<1, 256>>>(a.p, n);
    int l;
    BL(cusolverDnSpotrf_bufferSize(solver, CUBLAS_FILL_MODE_LOWER, n, a.p, n, &l));
    M work(1, l), status(1, 1);
    BL(cusolverDnSpotrf(solver, CUBLAS_FILL_MODE_LOWER, n, a.p, n, work.p, l, (int *)status.p));
    info(status);
    clear_lower<<<blocks(size_t(n) * n), 256>>>(a.p, n);
    return a;
}
M solve(M u, M rhs, bool transpose = false) {
    require(rhs.r == u.r, "solve shape");
    float one = 1;
    BL(cublasStrsm(blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, transpose ? CUBLAS_OP_T : CUBLAS_OP_N,
                   CUBLAS_DIAG_NON_UNIT, rhs.c, rhs.r, &one, u.p, u.c, rhs.p, rhs.c));
    return rhs;
}
M spd(M u, M rhs) {
    return solve(u, solve(u, rhs, true));
}
// Orthogonal rows (QR of the column-major view).
M qr(M x) {
    int m = x.c, n = x.r, l, k;
    M tau(1, n), status(1, 1);
    BL(cusolverDnSgeqrf_bufferSize(solver, m, n, x.p, m, &l));
    BL(cusolverDnSorgqr_bufferSize(solver, m, n, n, x.p, m, tau.p, &k));
    M work(1, max(l, k));
    BL(cusolverDnSgeqrf(solver, m, n, x.p, m, tau.p, work.p, l, (int *)status.p));
    info(status);
    BL(cusolverDnSorgqr(solver, m, n, n, x.p, m, tau.p, work.p, k, (int *)status.p));
    info(status);
    return x;
}
__global__ void scale_left(float *x, int width, int rank, const float *s) {
    EACH(i, size_t(rank) * width) x[i] *= s[i / width];
}
pair<M, M> randomized_svd(M a, int rank) {
    int q = min({rank + 32, a.r, a.c});
    int requested = rank;
    rank = min(rank, q);
    M basis = qr(mm(normal(q, a.c, 1), a, false, true));
    for (int it = 0; it < 4; it++)
        basis = qr(mm(qr(mm(basis, a)), a, false, true));
    // Z = basis * A. gesvd factors Z^T = right * diag(s) * rotation^T.
    M z = mm(basis, a), s(1, q), right(q, a.c), rotation(q, q), status(1, 1);
    int l;
    BL(cusolverDnSgesvd_bufferSize(solver, a.c, q, &l));
    M work(1, l);
    BL(cusolverDnSgesvd(solver, 'S', 'S', a.c, q, z.p, a.c, s.p, right.p, a.c, rotation.p, q, work.p, l,
                        nullptr, (int *)status.p));
    info(status);
    M left = mm(rotation, basis, true);
    scale_left<<<blocks(size_t(rank) * a.r), 256>>>(left.p, a.r, rank, s.p);
    if (rank == requested)
        return {tr(left.view(rank, a.r)), right.view(rank, a.c)};
    // Small models may have a lower intrinsic rank. Keep the same ABI.
    M lpad(requested, a.r), rpad(requested, a.c);
    lpad.zero();
    rpad.zero();
    CU(cudaMemcpyAsync(lpad.p, left.p, size_t(rank) * a.r * 4, cudaMemcpyDeviceToDevice));
    CU(cudaMemcpyAsync(rpad.p, right.p, size_t(rank) * a.c * 4, cudaMemcpyDeviceToDevice));
    return {tr(lpad), rpad};
}

// X and Y are the target and donor unembedding rows of identical byte
// strings. Stream the two sufficient statistics in chunks, then solve
// (X^T X + lambda I) Pi = X^T Y by Cholesky. No explicit inverse.
M ridge(const fs::path &file, const Frozen &target, const Frozen &donor) {
    ifstream in(file, ios::binary);
    AnchorHeader h{};
    read_exact(in, &h);
    require((!memcmp(h.magic, "EPCAANC1", 8) || !memcmp(h.magic, "HY41ANC1", 8)) && h.count > 0 &&
                h.count <= target.h.rows && fs::file_size(file) >= 12 + 8ull * h.count,
            "invalid anchor header");
    int H = target.h.cols, D = donor.h.cols;
    M gram(H, H), rhs(H, D);
    gram.zero();
    rhs.zero();
    constexpr int chunk = 1024;
    vector<float> x(chunk * H), y(chunk * D);
    int n = 0, kept = 0;
    auto flush = [&] {
        if (!n)
            return;
        M a(n, H), b(n, D);
        CU(cudaMemcpy(a.p, x.data(), a.count * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(b.p, y.data(), b.count * 4, cudaMemcpyHostToDevice));
        mm(a, a, true, false, 1, gram, 1);
        mm(a, b, true, false, 1, rhs, 1);
        kept += n;
        n = 0;
    };
    auto norm2 = [](const float *v, int d) { return inner_product(v, v + d, v, 0.0); };
    for (uint32_t i = 0; i < h.count; ++i) {
        AnchorPair pair{};
        read_exact(in, &pair);
        target.row(pair.target, x.data() + n * H);
        donor.row(pair.donor, y.data() + n * D);
        if (norm2(x.data() + n * H, H) > 1e-8 && norm2(y.data() + n * D, D) > 1e-8)
            ++n;
        if (n == chunk)
            flush();
    }
    flush();
    require(kept >= 2, "too few usable anchors");
    cerr << "ridge anchors=" << kept << " H=" << H << " D=" << D << '\n';
    return spd(chol(gram), rhs);
}

__global__ void key_mean(float *out, const float *w, const float *q, const float *k, int D, int E,
                         bool fused) {
    EACH(i, size_t(D) * E) {
        float sum = 0;
        for (int j = 0; j < 4; ++j) {
            size_t u = size_t(j) * D + i / E;
            sum += q[u] * k[u] * w[(fused ? size_t(j) * D * E : 0) + i];
        }
        out[i] = .25f * sum;
    }
}

struct Basis {
    M P, F[2], G[2], C, mean;
    Basis() = default;
    Basis(const fs::path &root, M pi, int E) {
        int H = pi.r, D = pi.c;
        P = M(H, J);
        for (int s = 0; s < 2; ++s) {
            auto get = [&](string name) { return Frozen(root / (name + to_string(s) + ".bin")).load(); };
            M wkv = get("wkv"), q = get("q"), k = get("k");
            bool fused = wkv.r == 5 * D;
            require((fused || wkv.r == D) && wkv.c == E && q.r == 4 && q.c == D && k.r == 4 && k.c == D,
                    "donor W_KV / normalization dimensions");
            // Native column order is [order, head, channel] throughout.
            // The fifth block of fused W_KV is V. Never average it into K.
            M value = wkv.view(D, E, (wkv.r - D) * E);
            auto [p, f] = randomized_svd(mm(pi, value), K);
            F[s] = f;
            place(P, s * K, p);
            M key(D, E);
            key_mean<<<blocks(key.size()), 256>>>(key.p, wkv.p, q.p, k.p, D, E, fused);
            G[s] = randomized_svd(key, K / 2).second;
        }
    }
};

struct Doc {
    int n, prompt;
    const int *tokens;
    const float *weights, *tap, *hidden;
    M final_state() const {
        M x(n, width);
        CU(cudaMemcpy(x.p, hidden, x.count * 4, cudaMemcpyHostToDevice));
        return x;
    }
    int width;
};

struct Corpus {
    Mapping file;
    SequenceHeader h{};
    vector<Doc> docs;
    explicit Corpus(const fs::path &path, const Tables &t) : file(path) {
        require(file.size >= sizeof(h), "truncated sequence cache");
        h = field<SequenceHeader>(file.p);
        check_pair(h, t);
        size_t off = sizeof(h);
        while (off < file.size) {
            require(file.size - off >= 8, "truncated document");
            int len = field<int>(file.p + off), prompt = field<int>(file.p + off + 4);
            off += 8;
            require(len >= 2 && len <= 4097 && prompt >= 0 && prompt <= len, "document length");
            int n = len - 1;
            size_t bytes = 4ull * (len + n + (h.version + 1ull) * n * h.hidden);
            require(bytes <= file.size - off, "truncated states");
            auto ids = reinterpret_cast<const int *>(file.p + off);
            auto weights = reinterpret_cast<const float *>(ids + len);
            auto tap = weights + n;
            for (int i = 0; i < len; ++i)
                require(unsigned(ids[i]) < h.vocab, "target token range");
            for (int i = 0; i < n; ++i)
                require(isfinite(weights[i]) && weights[i] >= 0, "invalid CE weight");
            docs.push_back({n, prompt, ids, weights, tap, tap + h.version * n * h.hidden, int(h.hidden)});
            off += bytes;
        }
        require(!docs.empty(), "empty sequence cache");
    }
};

__global__ void center(float *x, const float *mean, size_t size, int width) {
    EACH(i, size) x[i] -= mean[i % width];
}

// Fit the read-only context subspace on training documents only.
void fit_context(const Corpus &data, Basis &b) {
    int H = data.h.hidden;
    M cov(H, H), sum(1, H);
    cov.zero();
    sum.zero();
    int64_t total = 0;
    for (const auto &d : data.docs) {
        M x(d.n, H);
        CU(cudaMemcpy(x.p, d.tap, x.count * 4, cudaMemcpyHostToDevice));
        mm(x, x, true, false, 1, cov, 1);
        mm(constant(1, d.n, 1), x, false, false, 1, sum, 1);
        total += d.n;
    }
    float scale = 1.f / total;
    BL(cublasSscal_64(blas, H, &scale, sum.p, 1));
    mm(sum, sum, true, false, -float(total), cov, 1);
    b.mean = sum;
    int r = min(K, H);
    M basis = qr(normal(r, H, 1));
    for (int it = 0; it < 5; ++it)
        basis = qr(mm(basis, cov));
    b.C = M(K, H);
    b.C.zero();
    CU(cudaMemcpyAsync(b.C.p, basis.p, basis.count * 4, cudaMemcpyDeviceToDevice));
}

struct Param {
    M x, g, m, v;
    Param(M a) : x(a), g(a.r, a.c), m(a.r, a.c), v(a.r, a.c) {
        m.zero();
        v.zero();
    }
};
__global__ void adam(float *x, const float *g, float *m, float *v, size_t n, float clip, float lr, float b1,
                     float b2) {
    EACH(i, n) {
        float d = g[i] * clip;
        m[i] = .9f * m[i] + .1f * d;
        v[i] = .999f * v[i] + .001f * d * d;
        x[i] -= lr * ((m[i] / b1) / (sqrtf(v[i] / b2) + 1e-8f) + .01f * x[i]);
    }
}

struct Target {
    float gold, weight, base_nll, correct, u, keep, start, margin;
};
struct Score {
    float nll, top, margin, rival;
};
static_assert(sizeof(Target) == 32 && sizeof(Score) == 16);
struct Best {
    float z;
    int id;
    __device__ bool beats(Best b) const { return z > b.z || (z == b.z && id < b.id); }
};
struct Two {
    Best first, second;
    __device__ void add(Best x) {
        if (x.beats(first)) {
            second = first;
            first = x;
        } else if (x.beats(second))
            second = x;
    }
};
template <class T> M upload(const vector<T> &v) {
    static_assert(sizeof(T) % 4 == 0);
    M x(int(v.size()), sizeof(T) / 4);
    CU(cudaMemcpy(x.p, v.data(), 4 * x.size(), cudaMemcpyHostToDevice));
    return x;
}
template <class T> vector<T> download(M x) {
    require(x.c * 4 == sizeof(T), "download shape");
    vector<T> out(x.r);
    CU(cudaMemcpy(out.data(), x.p, x.size() * 4, cudaMemcpyDeviceToHost));
    return out;
}

// Deterministic ties favor the lower ID. Softmax includes every output row,
// even rows whose logit is protected from a memory update.
__device__ Two best_two(const float *z, int vocab) {
    int l = threadIdx.x;
    Best empty{-CUDART_INF_F, vocab};
    Two top{empty, empty};
    for (int j = l; j < vocab; j += 256)
        top.add({z[j], j});
    __shared__ Two reduce[256];
    reduce[l] = top;
    __syncthreads();
    for (int stride = 128; stride; stride /= 2) {
        if (l < stride) {
            auto r = reduce[l + stride];
            top.add(r.first);
            top.add(r.second);
            reduce[l] = top;
        }
        __syncthreads();
    }
    top = reduce[0];
    __syncthreads();
    return top;
}

__global__ void base_scores(const float *z, int vocab, const Target *y, Score *out) {
    int t = blockIdx.x;
    z += size_t(t) * vocab;
    auto p = best_two(z, vocab);
    float sum = 0;
    for (int j = threadIdx.x; j < vocab; j += 256)
        sum += expf(z[j] - p.first.z);
    sum = sum256(sum);
    int g = int(y[t].gold);
    if (!threadIdx.x)
        out[t] = {p.first.z - z[g] + logf(sum), float(p.first.id), p.first.z - p.second.z,
                  float(p.first.id == g ? p.second.id : p.first.id)};
}
vector<Score> scores(M z, M labels) {
    M out(z.r, 4);
    base_scores<<<z.r, 256>>>(z.p, z.c, (Target *)labels.p, (Score *)out.p);
    return download<Score>(out);
}

vector<rt::Recall> make_plan(const Doc &d, const Tables &tables, const Rows &rows, const EpcaManifest &m) {
    vector<rt::Recall> plan;
    if (m.version >= 31 && m.rho_cap) {
        rt::ThinkSelector selector;
        for (int i = 0; i < d.n; ++i)
            plan.push_back(selector.advance(d.tokens[i], rows.suffixes[i], i, tables.h.pad_id, m, {},
                                            !d.prompt || i < d.prompt));
    }
    return plan;
}

// Each order contributes to both site halves. During fitting the frozen
// order projections are cached. Backprop only needs the six logit gradients.
static __global__ void order_mix(float *out, const float *x, const float *y, const float *z,
                                 const float *logits, size_t size, int width,
                                 const float *grad, float *dlogits) {
    EACH(i, size) {
        int offset = (i % width >= width / 2) * Orders;
        float features[] = {x[i], y[i], z[i]};
        float sum = 0;
        for (int j = 0; j < Orders; ++j) {
            float gate = sigmoid(logits[offset + j]);
            if (grad)
                atomicAdd(dlogits + offset + j, grad[i] * features[j] * gate * (1 - gate));
            else
                sum += features[j] * gate;
        }
        if (!grad)
            out[i] = sum;
    }
}
using OrdersBySite = std::array<M, Orders>;
inline M gated(const OrdersBySite &parts, M logits, M grad = {}, M dlogits = {}) {
    auto &x = parts[0];
    M out = grad.p ? M{} : M(x.r, x.c);
    order_mix<<<blocks(x.size()), 256>>>(out.p, x.p, parts[1].p, parts[2].p, logits.p, x.size(),
                                         x.c, grad.p, dlogits.p);
    return out;
}

struct Inputs {
    M val, key;
    OrdersBySite values{}, keys{};
};
struct Batch {
    int n = 0, special = INT_MAX;
    M x, ctx, labels, tap1, tap2;
    int prompt = 0;
    Device<rt::Recall> plan;
    Inputs real, shuf;
    Device<Byte> local_live;
    vector<Target> y;
};

// Project raw rows only once across epochs. Retain reduced features up to a
// bounded RAM budget and re-read overflow documents on demand.
struct Features {
    vector<float> v[2], k[2], ctx, ov[2][Orders], ok[2][Orders];
    vector<Byte> local_live;
    vector<Target> labels;
    vector<rt::Recall> plan;
    bool multi = false;
    void init(const Doc &d, const Basis &basis, const Tables &t, const Projector &projector, M head,
              int special, const EpcaManifest &meta) {
        multi = meta.version >= 31;
        M x;
        if (!multi) {
            x = M(d.n, d.width);
            CU(cudaMemcpy(x.p, d.tap, x.count * 4, cudaMemcpyHostToDevice));
            center<<<blocks(x.size()), 256>>>(x.p, basis.mean.p, x.size(), d.width);
            ctx = mm(x, basis.C, false, true).cpu();
        }
        auto rows = t.select(d.tokens, 0, d.n, meta.version == 32 || (multi && meta.rho_cap) ? 0 : d.prompt);
        if (meta.version == 32)
            local_live = rows.live;
        plan = make_plan(d, t, rows, meta);
        for (int c = 0; c < 2; ++c) {
            auto p = projector.apply(t, rows, c != 0);
            v[c] = p.values.cpu();
            k[c] = p.keys.cpu();
            if (meta.tensor_count == EPCA_TENSORS_PRL_ORDER)
                for (int j = 0; j < Orders; ++j) {
                    auto part = projector.apply(t, rows, c != 0, j);
                    ov[c][j] = part.values.cpu();
                    ok[c][j] = part.keys.cpu();
                }
        }
        x = d.final_state();
        labels.resize(d.n);
        for (int i = 0; i < d.n; ++i) {
            labels[i].gold = float(d.tokens[i + 1]);
            labels[i].weight = d.weights[i];
            labels[i].keep = float(rows.live[i] && (!d.prompt || i < d.prompt));
        }
        M y = upload(labels);
        for (int i = 0; i < d.n; i += 256) {
            int n = min(256, d.n - i);
            auto b = scores(mm(x.view(n, d.width, i * d.width), head, false, true), y.view(n, 8, i * 8));
            for (int j = 0; j < n; ++j) {
                auto &l = labels[i + j];
                auto s = b[j];
                require(isfinite(s.nll + s.margin), "nonfinite base score");
                l.base_nll = s.nll;
                l.correct = float(l.gold == s.top);
                l.margin = s.margin;
                // Smooth uncertainty for training, hard thresholds at calibration.
                l.u = s.top >= special ? 0.f : 1.f / (1.f + expf(s.margin - 4.f));
                if (!plan.empty())
                    l.u *= plan[i + j].scale;
            }
        }
    }
    Batch batch(const Doc &d, int special) const {
        Batch b;
        b.n = d.n;
        b.special = special;
        b.x = d.final_state();
        if (multi) {
            b.prompt = d.prompt;
            M x(d.n, d.width);
            size_t offset = 0;
            for (auto dest : {&b.ctx, &b.tap1, &b.tap2}) {
                CU(cudaMemcpy(x.p, d.tap + offset, x.count * 4, cudaMemcpyHostToDevice));
                *dest = rt::normalized(x);
                offset += x.size();
            }
            if (any_of(plan.begin(), plan.end(), [](const rt::Recall &r) { return r.count && r.cap; }))
                b.plan = Device<rt::Recall>(plan);
        } else
            b.ctx = M(d.n, K, ctx);
        b.y = labels;
        b.labels = upload(labels);
        b.real = {M(d.n, J, v[0]), M(d.n, K, k[0])};
        b.shuf = {M(d.n, J, v[1]), M(d.n, K, k[1])};
        if (!local_live.empty())
            b.local_live = Device<Byte>(local_live);
        if (!ov[0][0].empty())
            for (int c = 0; c < 2; ++c) {
                auto &e = c ? b.shuf : b.real;
                for (int j = 0; j < Orders; ++j) {
                    e.values[j] = M(d.n, J, ov[c][j]);
                    e.keys[j] = M(d.n, K, ok[c][j]);
                }
            }
        return b;
    }
};

// Each warp owns one (query,head). Recompute probabilities in backward
// from the log-normalizer, so attention workspace is linear in tokens.
__global__ void rms(const float *x, const float *gamma, float *out, float *dx, float *dg) {
    int i = blockIdx.x * B + threadIdx.x, j = i % J;
    float v = x[i], ss = v * v;
    __shared__ float sums[2];
    int lane = threadIdx.x % 32, w = threadIdx.x / 32;
    ss = warp_sum(ss);
    if (!lane)
        sums[w] = ss;
    __syncthreads();
    float inv = rsqrtf((sums[0] + sums[1]) / B + 1e-5f);
    if (!dx) {
        out[i] = v * inv * gamma[j];
        return;
    }
    float g = out[i], d = g * gamma[j];
    atomicAdd(dg + j, g * v * inv);
    __syncthreads();
    ss = warp_sum(d * v);
    if (!lane)
        sums[w] = ss;
    __syncthreads();
    dx[i] = inv * (d - v * inv * inv * (sums[0] + sums[1]) / B);
}
__global__ void silu(float *x, float *y, size_t n, bool back) {
    EACH(i, n) {
        float a = x[i], s = sigmoid(a);
        if (back)
            y[i] *= s * (1 + a * (1 - s));
        else
            y[i] = a * s;
    }
}
struct Attn {
    float *q, *k, *v, *gate, *gb, *bias, *sink, *sb, *mix, *logz, *ps;
};
struct Adj {
    float *q, *k, *v, *gate, *gb, *bias, *sink, *sb, *mix;
};
template <bool back>
__global__ void attention(Attn f, Adj d, const Target *y, int n, bool local, float null_scale,
                          int prompt = 0, const rt::Recall *recall = nullptr) {
    int idx = blockIdx.x * 8 + threadIdx.x / 32;
    if (idx >= n * A)
        return;
    int t = idx / A, a = idx % A, l = threadIdx.x % 32, i = idx * B + l, j = a * B + l;
    int start = local ? t : int(y[t].start);
    float q0 = f.q[i], q1 = f.q[i + 32];
    float gate = sigmoid(f.gate[idx] + f.gb[a]);
    float sink = warp_sum(q0 * f.sink[j] + q1 * f.sink[j + 32]) * .125f + f.sb[a];
    float peak = sink, den = 1, x0 = 0, x1 = 0;
    float grad0 = 0, grad1 = 0, avg = 0, dsink = 0;
    if constexpr (back) {
        grad0 = d.mix[i] * gate;
        grad1 = d.mix[i + 32] * gate;
        float dot = warp_sum(d.mix[i] * f.mix[i] + d.mix[i + 32] * f.mix[i + 32]);
        float dg = dot * (1 - gate);
        if (!l) {
            d.gate[idx] = dg;
            atomicAdd(d.gb + a, dg);
        }
        float p = f.ps[idx];
        dsink = null_scale * (p - 1);
        avg = dot + p * dsink;
    }
    int end = !local && a < Nonlocal ? t - 2 : t;
    if (recall) {
        start = 0;
        end = recall[t].count - 1;
    } else if (prompt)
        end = min(end, prompt - 1);
    for (int slot = start; slot <= end; ++slot) {
        int b = recall ? recall[t].rows[slot] : slot;
        if (!recall && !y[b].keep)
            continue;
        int m = b * J + j, dist = a * 8 + bucket(recall ? slot : (prompt ? prompt - 1 - b : t - b));
        float k0 = f.k[m], k1 = f.k[m + 32], v0 = f.v[m], v1 = f.v[m + 32];
        float z = warp_sum(q0 * k0 + q1 * k1) * .125f + f.bias[dist];
        if constexpr (back) {
            float p = expf(z - f.logz[idx]);
            float dz = p * (warp_sum(grad0 * v0 + grad1 * v1) - avg);
            if (!l)
                atomicAdd(d.bias + dist, dz);
            x0 += dz * k0 * .125f;
            x1 += dz * k1 * .125f;
            atomicAdd(d.k + m, dz * q0 * .125f);
            atomicAdd(d.k + m + 32, dz * q1 * .125f);
            atomicAdd(d.v + m, p * grad0);
            atomicAdd(d.v + m + 32, p * grad1);
        } else {
            float next = fmaxf(z, peak), old = expf(peak - next), w = expf(z - next);
            den = den * old + w;
            x0 = x0 * old + w * v0;
            x1 = x1 * old + w * v1;
            peak = next;
        }
    }
    if constexpr (back) {
        float dz = f.ps[idx] * (dsink - avg);
        d.q[i] = x0 + dz * f.sink[j] * .125f;
        d.q[i + 32] = x1 + dz * f.sink[j + 32] * .125f;
        atomicAdd(d.sink + j, dz * q0 * .125f);
        atomicAdd(d.sink + j + 32, dz * q1 * .125f);
        if (!l)
            atomicAdd(d.sb + a, dz);
    } else {
        f.mix[i] = gate * x0 / den;
        f.mix[i + 32] = gate * x1 / den;
        if (!l) {
            f.logz[idx] = peak + logf(den);
            f.ps[idx] = expf(sink - peak) / den;
        }
    }
}
// The R bank shares the key and value transforms. Combine its gated
// read only after the two independent softmaxes, then backpropagate
// through both the trust sigmoid and the shared donor rows.
template <bool back>
__global__ void trust(float *mix, const float *p, const float *r, const float *rho, const float *bias,
                      const rt::Recall *plan, float *dr, float *dlogit, float *db) {
    int h = blockIdx.x, a = h % A, i = h * B + threadIdx.x;
    float s = sigmoid(rho[h] + bias[a]), weight = s * plan[h / A].cap;
    if constexpr (back) {
        dr[i] = mix[i] * weight;
        float d = warp_sum(dr[i] * r[i]) * (1 - s);
        __shared__ float partial[2];
        if (!(threadIdx.x % 32))
            partial[threadIdx.x / 32] = d;
        __syncthreads();
        if (!threadIdx.x) {
            dlogit[h] = partial[0] + partial[1];
            atomicAdd(db + a, dlogit[h]);
        }
    } else
        mix[i] = p[i] + weight * r[i];
}
struct ReasonParams {
    Param q, gq, g, bg, bias, sink, sb, rho, brho;
    explicit ReasonParams(int h)
        : q(normal(J, h, 1.f / sqrtf(h))), gq(constant(1, J, 1)), g(constant(A, h, 0)),
          bg(constant(1, A, -1)), bias(constant(A, 8, 0)), sink(constant(A, B, 0)),
          sb(constant(1, A, 1.5f)), rho(constant(A, h, 0)), brho(constant(1, A, 0)) {}
};
struct LocalParams {
    Param gk{constant(1, J, 1)}, v{normal(J, J, 1.f / sqrtf(J))}, gv{constant(1, J, 1)},
        bias{constant(1, A, 0)}, lambda{constant(1, 1, 0)};
    unique_ptr<Param> order;
};

__global__ void completion_grad(const float *dm, const float *q, const float *k, const float *v,
                                const float *gate, const float *lambda, float scale, float *dq,
                                float *dk, float *dv, float *db, float *dl) {
    int h = blockIdx.x, i = h * B + threadIdx.x;
    float g = gate[h], weight = sigmoid(*lambda);
    float dot = warp_sum(dm[i] * v[i]);
    __shared__ float halves[2];
    if (!(threadIdx.x % 32))
        halves[threadIdx.x / 32] = dot;
    __syncthreads();
    dot = halves[0] + halves[1];
    float gain = scale * weight * g;
    float ds = dot * gain * (1 - g);
    dq[i] += ds * .125f * k[i];
    dk[i] = ds * .125f * q[i];
    dv[i] = dm[i] * gain;
    if (!threadIdx.x) {
        atomicAdd(db + h % A, ds);
        atomicAdd(dl, dot * gain * (1 - weight));
    }
}
struct Cache {
    M lk, lv, lkn, lvn, lg, local_key, local_val;
    M q, k, qn, kn, v, pre, act, gate, mix, logz, ps, delta;
    M qr, qrn, gr, rho, mr, lr, pr, combined;
};
struct Model {
    int H;
    bool local, multi;
    float margin_weight = 0, margin_target = 0;
    unique_ptr<Param> uk1, uk2, bk;
    unique_ptr<ReasonParams> R;
    unique_ptr<LocalParams> L;
    float error_importance = 1, local_scale = .5f;
    Param WQ{normal(J, H, 1.f / sqrtf(H))}, UK{normal(J, K, 1.f / sqrtf(K))},
        WK{normal(J, K, 1.f / sqrtf(K))};
    Param gQ{constant(1, J, 1)}, gK{constant(1, J, 1)}, bias{constant(A, 8, 0)}, sink{constant(A, B, 0)},
        sb{constant(1, A, 1.5f)};
    Param V1{normal(K, J, 1.f / sqrtf(J))}, V2{constant(J, K, 0)}, Wg{constant(A, H, 0)},
        bg{constant(1, A, -1)}, Wo;
    vector<pair<string, Param *>> params = {
        {"W_Q", &WQ},         {"U_K", &UK},        {"W_K", &WK},       {"gamma_Q", &gQ}, {"gamma_K", &gK},
        {"dist_bias", &bias}, {"sink_key", &sink}, {"sink_bias", &sb}, {"W_V1", &V1},    {"W_V2", &V2},
        {"W_g", &Wg},         {"b_g", &bg},        {"W_out", &Wo}};
    Model(bool local_, M P, bool v31 = false, bool reason = false, bool v32 = false,
          bool order_gate = false)
        : H(P.r), local(local_), multi(v31), Wo(M(H, J)) {
        if (multi) {
            auto semantic = [&]() { return normal(J, H, 1.f / sqrtf(3.f * H)); };
            UK = Param(semantic());
            uk1 = make_unique<Param>(semantic());
            uk2 = make_unique<Param>(semantic());
            bk = make_unique<Param>(constant(1, J, 0));
            params[1].first = "U_K_tap_0";
            params[5].first = "pos_bias_P";
            params.insert(params.end(),
                          {{"U_K_tap_1", uk1.get()}, {"U_K_tap_2", uk2.get()}, {"b_K", bk.get()}});
            if (reason) {
                R = make_unique<ReasonParams>(H);
                params.insert(params.end(), {{"W_Q_R", &R->q},
                                             {"gamma_Q_R", &R->gq},
                                             {"W_g_R", &R->g},
                                             {"b_g_R", &R->bg},
                                             {"pos_bias_R", &R->bias},
                                             {"sink_key_R", &R->sink},
                                             {"sink_bias_R", &R->sb},
                                             {"W_rho", &R->rho},
                                             {"b_rho", &R->brho}});
            }
        }
        if (v32) {
            require(multi && R, "v32 requires the multi-tap and reasoning weights");
            L = make_unique<LocalParams>();
            params.insert(params.end(), {{"gamma_K_L", &L->gk}, {"W_V_L", &L->v},
                                         {"gamma_V_L", &L->gv}, {"b_L", &L->bias},
                                         {"lambda_L_logit", &L->lambda}});
            if (order_gate) {
                L->order = make_unique<Param>(constant(1, 6, 0));
                params.emplace_back("order_gate_L", L->order.get());
            }
        }
        float scale = Folded;
        BL(cublasScopy_64(blas, P.size(), P.p, 1, Wo.x.p, 1));
        BL(cublasSscal_64(blas, P.size(), &scale, Wo.x.p, 1));
    }
    Attn fields(Cache &f) {
        return {f.qn.p,   f.kn.p, f.v.p,   f.gate.p, bg.x.p, bias.x.p,
                sink.x.p, sb.x.p, f.mix.p, f.logz.p, f.ps.p};
    }
    Attn reason_fields(Cache &f) {
        return {f.qrn.p,     f.kn.p,    f.v.p,  f.gr.p, R->bg.x.p, R->bias.x.p,
                R->sink.x.p, R->sb.x.p, f.mr.p, f.lr.p, f.pr.p};
    }
    Cache forward(Batch &b, Inputs e) {
        int n = b.n;
        Cache f;
        f.q = mm(b.x, WQ.x, false, true);
        f.k = mm(b.ctx, UK.x, false, true);
        if (multi) {
            mm(b.tap1, uk1->x, false, true, 1, f.k, 1);
            mm(b.tap2, uk2->x, false, true, 1, f.k, 1);
            mm(constant(n, 1, 1), bk->x, false, false, 1, f.k, 1);
        }
        mm(e.key, WK.x, false, true, 1, f.k, 1);
        f.qn = M(n, J);
        f.kn = M(n, J);
        rms<<<n * A, B>>>(f.q.p, gQ.x.p, f.qn.p, nullptr, nullptr);
        rms<<<n * A, B>>>(f.k.p, gK.x.p, f.kn.p, nullptr, nullptr);
        f.pre = mm(e.val, V1.x, false, true);
        f.act = M(n, K);
        silu<<<blocks(f.act.size()), 256>>>(f.pre.p, f.act.p, f.act.size(), false);
        f.v = M(n, J);
        BL(cublasScopy_64(blas, f.v.size(), e.val.p, 1, f.v.p, 1));
        mm(f.act, V2.x, false, true, 1, f.v, 1);
        f.gate = mm(b.x, Wg.x, false, true);
        f.mix = M(n, J);
        f.logz = M(n, A);
        f.ps = M(n, A);
        attention<false><<<n, 256>>>(fields(f), Adj{}, (Target *)b.labels.p, n, local, 0, b.prompt);
        f.combined = f.mix;
        if (R && b.plan.p) {
            f.qr = mm(b.x, R->q.x, false, true);
            f.qrn = M(n, J);
            rms<<<n * A, B>>>(f.qr.p, R->gq.x.p, f.qrn.p, nullptr, nullptr);
            f.gr = mm(b.x, R->g.x, false, true);
            f.rho = mm(b.x, R->rho.x, false, true);
            f.mr = M(n, J);
            f.lr = M(n, A);
            f.pr = M(n, A);
            attention<false>
                <<<n, 256>>>(reason_fields(f), Adj{}, (Target *)b.labels.p, n, false, 0, 0, b.plan.p);
            f.combined = M(n, J);
            trust<false><<<n * A, B>>>(f.combined.p, f.mix.p, f.mr.p, f.rho.p, R->brho.x.p, b.plan.p,
                                       nullptr, nullptr, nullptr);
        }
        if (L && local_scale) {
            f.local_key = L->order ? gated(e.keys, L->order->x) : e.key;
            f.local_val = L->order ? gated(e.values, L->order->x) : e.val;
            f.lk = mm(f.local_key, WK.x, false, true);
            f.lv = mm(f.local_val, L->v.x, false, true);
            f.lkn = M(n, J);
            f.lvn = M(n, J);
            f.lg = M(n, A);
            rms<<<n * A, B>>>(f.lk.p, L->gk.x.p, f.lkn.p, nullptr, nullptr);
            rms<<<n * A, B>>>(f.lv.p, L->gv.x.p, f.lvn.p, nullptr, nullptr);
            M combined(n, J);
            rt::complete<<<n, 256>>>(combined.p, f.combined.p, f.qn.p, f.lkn.p, f.lvn.p, b.local_live.p,
                                      L->bias.x.p, L->lambda.x.p, local_scale, nullptr, f.lg.p);
            f.combined = combined;
        }
        f.delta = mm(f.combined, Wo.x, false, true);
        return f;
    }
    void zero() {
        for (auto &p : params)
            p.second->g.zero();
    }
    void backward(Batch &b, Inputs e, Cache &f, M dh, bool shuffled) {
        int n = b.n;
        auto grad = [](Param &p, M d, M x) { mm(d, x, true, false, 1, p.g, 1); };
        grad(Wo, dh, f.combined);
        M dMix = mm(dh, Wo.x), dq(n, J), dk(n, J), dv(n, J), dg(n, A);
        dk.zero();
        dv.zero();
        Adj d = {dq.p, dk.p, dv.p, dg.p, bg.g.p, bias.g.p, sink.g.p, sb.g.p, dMix.p};
        attention<true><<<n, 256>>>(fields(f), d, (Target *)b.labels.p, n, local,
                                    shuffled ? 1.f / (n * A) : 0.f, b.prompt);
        grad(Wg, dg, b.x);
        if (f.lg.p) {
            M dlk(n, J), dlv(n, J);
            completion_grad<<<n * A, B>>>(dMix.p, f.qn.p, f.lkn.p, f.lvn.p, f.lg.p, L->lambda.x.p,
                                           local_scale, dq.p, dlk.p, dlv.p, L->bias.g.p, L->lambda.g.p);
            rms<<<n * A, B>>>(f.lk.p, L->gk.x.p, dlk.p, dlk.p, L->gk.g.p);
            rms<<<n * A, B>>>(f.lv.p, L->gv.x.p, dlv.p, dlv.p, L->gv.g.p);
            grad(WK, dlk, f.local_key);
            grad(L->v, dlv, f.local_val);
            if (auto &order = L->order) {
                gated(e.keys, order->x, mm(dlk, WK.x), order->g);
                gated(e.values, order->x, mm(dlv, L->v.x), order->g);
            }
        }
        rms<<<n * A, B>>>(f.q.p, gQ.x.p, dq.p, dq.p, gQ.g.p);
        grad(WQ, dq, b.x);
        if (f.mr.p) {
            M dr(n, J), du(n, A);
            trust<true><<<n * A, B>>>(dMix.p, nullptr, f.mr.p, f.rho.p, R->brho.x.p, b.plan.p, dr.p, du.p,
                                      R->brho.g.p);
            grad(R->rho, du, b.x);
            Adj r{dq.p, dk.p, dv.p, dg.p, R->bg.g.p, R->bias.g.p, R->sink.g.p, R->sb.g.p, dr.p};
            attention<true>
                <<<n, 256>>>(reason_fields(f), r, (Target *)b.labels.p, n, false, 0, 0, b.plan.p);
            grad(R->g, dg, b.x);
            rms<<<n * A, B>>>(f.qr.p, R->gq.x.p, dq.p, dq.p, R->gq.g.p);
            grad(R->q, dq, b.x);
        }
        rms<<<n * A, B>>>(f.k.p, gK.x.p, dk.p, dk.p, gK.g.p);
        if (multi) {
            grad(*uk1, dk, b.tap1);
            grad(*uk2, dk, b.tap2);
            grad(*bk, constant(n, 1, 1), dk);
        }
        grad(UK, dk, b.ctx);
        grad(WK, dk, e.key);
        grad(V2, dv, f.act);
        M da = mm(dv, V2.x);
        silu<<<blocks(da.size()), 256>>>(f.pre.p, da.p, da.size(), true);
        grad(V1, da, e.val);
    }
    void step(int iter, float lr) {
        double ss = 0;
        for (auto &p : params) {
            float norm;
            M g = p.second->g;
            BL(cublasSnrm2_64(blas, g.size(), g.p, 1, &norm));
            ss += double(norm) * norm;
        }
        require(isfinite(ss), "nonfinite gradient");
        float clip = float(1 / max(1., sqrt(ss)));
        for (auto &p : params) {
            Param &a = *p.second;
            adam<<<blocks(a.x.size()), 256>>>(a.x.p, a.g.p, a.m.p, a.v.p, a.x.size(), clip, lr,
                                              1 - powf(.9f, float(iter)), 1 - powf(.999f, float(iter)));
        }
    }
};

rt::Weights export_weights(Model &m, Basis &basis) {
    rt::Weights w;
    for (int s = 0; s < 2; ++s) {
        w.f[s] = basis.F[s];
        w.wk[s] = mm(columns(m.WK.x, s * K / 2, K / 2), basis.G[s]);
    }
    if (m.multi) {
        w.multi = true;
        w.uk = m.UK.x;
        w.uk1 = m.uk1->x;
        w.uk2 = m.uk2->x;
        w.bk = m.bk->x;
        if (m.R) {
            w.reasoning = true;
            auto &r = *m.R;
            w.qr = r.q.x;
            w.gqr = r.gq.x;
            w.gr = r.g.x;
            w.bgr = r.bg.x;
            w.br = r.bias.x;
            w.sr = r.sink.x;
            w.sbr = r.sb.x;
            w.rho = r.rho.x;
            w.brho = r.brho.x;
        }
    } else {
        w.uk = mm(m.UK.x, basis.C);
        w.bk = mm(basis.mean, w.uk, false, true, -1);
    }
    if (m.L) {
        w.ecphoric = true;
        w.gkl = m.L->gk.x;
        w.vl = m.L->v.x;
        w.gvl = m.L->gv.x;
        w.bl = m.L->bias.x;
        w.lambda = m.L->lambda.x;
        if (m.L->order) {
            w.order_gate = true;
            w.order = m.L->order->x;
        }
    }
    w.wq = m.WQ.x;
    w.gq = m.gQ.x;
    w.gk = m.gK.x;
    w.bias = m.bias.x;
    w.sink = m.sink.x;
    w.sb = m.sb.x;
    w.v1 = m.V1.x;
    w.v2 = m.V2.x;
    w.wg = m.Wg.x;
    w.bg = m.bg.x;
    w.out = m.Wo.x;
    return w;
}
__global__ void null_grad(float *dh, const float *x, const float *delta, const Target *y, int n, int H) {
    int t = blockIdx.x;
    float norm = 0;
    for (int j = threadIdx.x; j < H; j += 256) {
        float v = x[t * H + j];
        norm += v * v;
    }
    float g = .5f * y[t].u * y[t].u / (n * fmaxf(sum256(norm), 1e-12f));
    for (int j = threadIdx.x; j < H; j += 256)
        dh[t * H + j] = g * delta[t * H + j];
}

// During training and export, special logits retain their original mass
// in the full denominator. Their derivative through the adapter is zero.
__global__ void combine_logits(const float *base, float *z, const Target *y, int vocab, int special,
                               size_t count) {
    EACH(i, count)
    z[i] = (i % vocab < special && y[i / vocab].u) ? fmaf(y[i / vocab].u, z[i], base[i]) : base[i];
}
M logits(Batch &b, Cache &f, M head, int start, int n, M base = {}) {
    int H = head.c;
    if (!base.p)
        base = mm(b.x.view(n, H, start * H), head, false, true);
    M z = mm(f.delta.view(n, H, start * H), head, false, true);
    combine_logits<<<blocks(z.size()), 256>>>(base.p, z.p, (Target *)b.labels.p + start, head.r, b.special,
                                              z.size());
    return z;
}

// d[CE + lambda*u*KL(base || adapted)] / d(raw delta logits).
// The CE hinge protects already correct labels. Background rows (weight
// zero) retain the base distribution. Shuffled rows have no CE target.
__global__ void loss_grad(const float *base, float *z, const Target *labels, int vocab, int special,
                          float inv_n, float kl, bool shuffled, float weight, float target,
                          const float *control, float *contrast, float importance) {
    int t = blockIdx.x, l = threadIdx.x;
    Target y = labels[t];
    z += size_t(t) * vocab;
    base += size_t(t) * vocab;
    auto a = best_two(base, vocab), b = best_two(z, vocab);
    float p = 0, q = 0;
    for (int j = l; j < vocab; j += 256) {
        p += expf(base[j] - a.first.z);
        q += expf(z[j] - b.first.z);
    }
    p = sum256(p);
    q = sum256(q);
    int gold = int(y.gold);
    float ce = b.first.z - z[gold] + logf(q);
    // The factual mask comes from the supplied positive CE weights.
    // Leave both margin terms, KL retention and the shuffled arm unchanged.
    float w = shuffled ? 0.f : y.weight * (y.correct ? 1.f : importance);
    if (!shuffled && y.weight && y.correct && ce > y.base_nll)
        w += .5f;
    int rival = a.first.id == gold ? a.second.id : a.first.id;
    float gain = (z[gold] - z[rival]) - (base[gold] - base[rival]);
    float hinge = !shuffled && gain < target ? weight * y.weight : 0;
    // Differentiate the donor-sensitive squared hinge through both arms.
    // Save one scalar per row before overwriting logits with derivatives.
    if (contrast) {
        if (shuffled) {
            hinge = -contrast[t];
        } else {
            control += size_t(t) * vocab;
            float advantage = (z[gold] - z[rival]) - (control[gold] - control[rival]);
            float d = weight * y.weight * fmaxf(0.f, .35f - advantage);
            if (!l)
                contrast[t] = d;
            hinge += d;
        }
    }
    float retain = (shuffled || y.correct || !y.weight) ? kl * y.u : 0.f;
    __syncthreads();
    for (int j = l; j < vocab; j += 256) {
        float pj = expf(base[j] - a.first.z) / p, qj = expf(z[j] - b.first.z) / q;
        z[j] = j < special ? inv_n * y.u *
                                 (w * (qj - float(j == gold)) + retain * (qj - pj) +
                                  hinge * (float(j == rival) - float(j == gold)))
                           : 0.f;
    }
}

void gradients(Model &m, Batch &b, M head, float kl_shuf, float kl_retain) {
    m.zero();
    int H = head.c;
    M dh(b.n, H), ds(b.n, H);
    Cache f = m.forward(b, b.real), s = m.forward(b, b.shuf);
    null_grad<<<b.n, 256>>>(ds.p, b.x.p, s.delta.p, (Target *)b.labels.p, b.n, H);
    for (int first = 0; first < b.n; first += 256) {
        int n = min(256, b.n - first);
        M base = mm(b.x.view(n, H, first * H), head, false, true);
        M shuf, contrast;
        if (m.margin_weight) {
            shuf = logits(b, s, head, first, n, base);
            contrast = M(n, 1);
        }
        for (bool control : {false, true}) {
            if (control && !kl_shuf && !m.margin_weight)
                continue;
            M z = control && shuf.p ? shuf : logits(b, control ? s : f, head, first, n, base);
            loss_grad<<<n, 256>>>(base.p, z.p, (Target *)b.labels.p + first, head.r, b.special, 1.f / b.n,
                                  control ? kl_shuf : kl_retain, control, m.margin_weight, m.margin_target,
                                  shuf.p, contrast.p, m.error_importance);
            mm(z, head, false, false, 1, (control ? ds : dh).view(n, H, first * H), float(control));
        }
    }
    m.backward(b, b.real, f, dh, false);
    m.backward(b, b.shuf, s, ds, true);
}

// Independent double-precision objective on production forward outputs.
// Difference along a dense, normalized direction in each tensor separately,
// including the auxiliary loss and the active protected-positive hinge.
double objective(Model &m, Batch &b, M head, float kl_shuf, float kl_retain) {
    int H = head.c;
    Cache f = m.forward(b, b.real), s = m.forward(b, b.shuf);
    auto base = mm(b.x, head, false, true).cpu(), shuf = logits(b, s, head, 0, b.n).cpu();
    auto z = logits(b, f, head, 0, b.n).cpu(), x = b.x.cpu(), delta = s.delta.cpu(), ps = s.ps.cpu();
    double loss = 0;
    for (int t = 0; t < b.n; t++) {
        auto y = b.y[t];
        auto p = base.data() + t * head.r, q = shuf.data() + t * head.r;
        auto lse = [&](const float *v) {
            double peak = *max_element(v, v + head.r), den = 0;
            for (int j = 0; j < head.r; j++)
                den += exp(v[j] - peak);
            return peak + log(den);
        };
        double lp = lse(p);
        auto kl = [&](const float *v) {
            double lv = lse(v), sum = 0;
            for (int j = 0; j < head.r; j++)
                sum += exp(p[j] - lp) * ((p[j] - lp) - (v[j] - lv));
            return sum;
        };
        loss += kl_shuf * y.u * kl(q);
        auto row = z.data() + head.r * t;
        if (y.weight) {
            int gold = int(y.gold), rival = gold ? 0 : 1;
            for (int j = 0; j < head.r; ++j)
                if (j != gold && p[j] > p[rival])
                    rival = j;
            double gain = double(row[gold]) - row[rival] - p[gold] + p[rival];
            double advantage = double(row[gold]) - row[rival] - q[gold] + q[rival];
            double deficit = max(0., .35 - advantage);
            loss += m.margin_weight * y.weight * (max(0., m.margin_target - gain) + .5 * deficit * deficit);
            double ce_val = lse(row) - row[int(y.gold)];
            loss += y.weight * (y.correct ? 1 : m.error_importance) * ce_val +
                    .5 * y.correct * max(0., ce_val - y.base_nll);
        }
        if (!y.weight || y.correct)
            loss += kl_retain * y.u * kl(row);
        double xx = 0, dd = 0;
        for (int j = t * H; j < (t + 1) * H; j++) {
            xx += double(x[j]) * x[j];
            dd += double(delta[j]) * delta[j];
        }
        loss += .25 * y.u * y.u * dd / max(xx, 1e-12);
        for (int j = t * A; j < (t + 1) * A; j++)
            loss += .5 * (1. - ps[j]) * (1. - ps[j]) / A;
    }
    return loss / b.n;
}
void check_grad(bool multi = false, bool v32 = false) {
    rng.seed(901);
    constexpr int n = 12, H = 768;
    Batch b;
    b.n = n;
    b.special = 34;
    b.x = normal(n, H, .5f);
    b.ctx = normal(n, K, .65f);
    b.real = {normal(n, J, 1), normal(n, K, 1)};
    b.shuf = {normal(n, J, 1), normal(n, K, 1)};
    for (int t = 0; t < n; t++)
        b.y.push_back({float(t), t % 3 ? 1.f + t % 3 : 0.f, .1f, float(t % 2), .65f, float(t % 4 != 0),
                       float(t < 8 ? 0 : 8), 0});
    b.labels = upload(b.y);
    M head = normal(37, H, .06f), P = normal(H, J, .19f);
    double worst = 0;
    for (bool local : {false, true}) {
        if (multi && local)
            break;
        Model m(local, P, multi, multi, v32, v32);
        if (v32) {
            m.error_importance = 2.5f;
            vector<Byte> live(n, 1);
            live[3] = 0;
            b.local_live = Device<Byte>(live);
            for (auto e : {&b.real, &b.shuf})
                for (int j = 0; j < Orders; ++j) {
                    e->values[j] = normal(n, J, 1);
                    e->keys[j] = normal(n, K, 1);
                }
        }
        if (multi) {
            b.ctx = normal(n, H, .6f);
            b.tap1 = normal(n, H, .6f);
            b.tap2 = normal(n, H, .6f);
            b.prompt = 5;
            vector<rt::Recall> rows(n);
            for (int i = 6; i < n; ++i) {
                rows[i].count = i - 4;
                rows[i].cap = .25f;
                for (int j = 0; j < rows[i].count; ++j)
                    rows[i].rows[j] = i - j;
            }
            b.plan = Device<rt::Recall>(rows);
            m.margin_weight = .5f;
            m.margin_target = 1;
            m.R->sink.x = normal(A, B, .4f);
        }
        m.V2.x = normal(J, K, .05f);
        m.sink.x = normal(A, B, .4f);
        m.Wg.x = normal(A, H, .01f);
        constexpr float kl_shuf = 1.5f, kl_retain = 2.5f;
        gradients(m, b, head, kl_shuf, kl_retain);
        for (auto &[name, p] : m.params) {
            auto x = p->x.cpu(), g = p->g.cpu();
            double ss = 0;
            for (double v : g)
                ss += v * v;
            require(ss > 0 && isfinite(ss), "missing gradient " + name);
            // Bound the per-row change in projected activations.
            double eps = p->x.c == H ? .0015 : p->x.r > 1 && p->x.c >= K ? .003 : .042;
            vector<float> tmp(x.size()), dir(x.size());
            double analytic = 0;
            for (size_t j = 0; j < x.size(); j++) {
                dir[j] = float(g[j] / sqrt(ss) + (rng() & 1 ? 1. : -1.) / sqrt(double(x.size())));
                analytic += double(g[j]) * dir[j];
            }
            auto eval = [&](double h) {
                for (size_t j = 0; j < x.size(); j++)
                    tmp[j] = float(x[j] + h * dir[j]);
                CU(cudaMemcpy(p->x.p, tmp.data(), tmp.size() * 4, cudaMemcpyHostToDevice));
                return objective(m, b, head, kl_shuf, kl_retain);
            };
            double plus = eval(eps), minus = eval(-eps), numeric = (plus - minus) / (2 * eps);
            CU(cudaMemcpy(p->x.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            double rel = abs(numeric - analytic) / max(abs(numeric), abs(analytic));
            require(isfinite(rel), "nonfinite difference");
            worst = max(rel, worst);
            cout << (local ? "local " : "full ") << name << " analytic=" << analytic << " fd=" << numeric
                 << " rel_err=" << rel << "\n";
        }
    }
    require(worst < (multi ? 1e-3 : 2e-3), "gradient check failed");
    cout << "PASS max rel_err=" << worst << endl;
}

rt::Weights train(const Options &o, const Corpus &data, const Tables &t, const Frozen &target) {
    Frozen donor(o.donor / "lm_head.bin");
    auto pi = ridge(o.bridge / "anchors.bin", target, donor);
    Basis basis(o.donor, pi, t.site_dim());
    pi = {};
    bool multi = data.h.version == 3;
    if (!multi)
        fit_context(data, basis);
    auto meta = manifest(data.h, t.site_dim(), o.shards, o.cap, o.arch == "v32", o.order_gate);
    meta.think_open = o.think_open;
    meta.think_close = o.think_close;
    M head = target.load();
    Projector projector(basis.F, basis.G, o.shards);
    bool v32 = meta.version == 32;
    Model model(false, basis.P, multi, v32 || o.cap > 0, v32, o.order_gate);
    if (v32)
        model.error_importance = o.error_importance;
    if (multi) {
        model.margin_weight = o.margin_weight;
        model.margin_target = o.margin_target;
    }
    mt19937 order_rng(4321);
    vector<size_t> order(data.docs.size());
    iota(order.begin(), order.end(), 0);
    vector<Features> cache(order.size());
    size_t budget = 512ull << 20;
    int step = 0;
    for (int epoch = 0; epoch < o.epochs; ++epoch) {
        shuffle(order.begin(), order.end(), order_rng);
        for (size_t id : order) {
            const auto &doc = data.docs[id];
            Features temporary;
            size_t cost = doc.n * ((2 * J + 3 * K + (o.order_gate ? 6 * (J + K) : 0)) *
                                       sizeof(float) + sizeof(Target) + sizeof(Byte) +
                                   (o.cap ? sizeof(rt::Recall) : 0));
            auto &stored = cache[id];
            auto &f = stored.labels.empty() && cost > budget ? temporary : stored;
            if (f.labels.empty()) {
                f.init(doc, basis, t, projector, head, data.h.special_base, meta);
                if (&f == &stored)
                    budget -= cost;
            }
            Batch b = f.batch(doc, data.h.special_base);
            gradients(model, b, head, o.kl_shuf, o.kl_retain);
            model.step(++step, o.lr);
        }
        cerr << "epoch " << epoch + 1 << "/" << o.epochs << " steps=" << step << '\n';
    }
    return export_weights(model, basis);
}

struct Choice {
    float tau, alpha;
};
struct Prediction {
    float nll, top;
};
vector<Choice> choices() {
    vector<Choice> grid{{2.4f, 0.f}};
    for (float tau : {1.25f, 1.75f, 2.25f, 2.40f, 2.75f, 3.25f, 3.75f})
        for (float alpha : {.15f, .25f, .5f, .75f, 1.f, 1.25f, 1.666667f, 2.333333f, Boost})
            grid.push_back({tau, alpha});
    return grid;
}
__global__ void sweep(const float *z, const float *dz, const Score *base, const Target *y,
                      const Choice *grid, int vocab, int special, float width, Prediction *out) {
    int t = blockIdx.x, l = threadIdx.x, k = blockIdx.y;
    auto c = grid[k];
    Score b = base[t];
    auto &result = out[size_t(k) * gridDim.x + t];
    float g = rt::margin_gate(b.margin, int(b.top), special, {c.alpha, c.tau, width});
    if (!g) {
        if (!l)
            result = {b.nll, b.top};
        return;
    }
    z += size_t(t) * vocab;
    dz += size_t(t) * vocab;
    Best best{-CUDART_INF_F, vocab};
    for (int j = l; j < vocab; j += 256) {
        Best x{j < special ? fmaf(g, dz[j], z[j]) : z[j], j};
        if (x.beats(best))
            best = x;
    }
    __shared__ Best tmp[256];
    tmp[l] = best;
    __syncthreads();
    for (int stride = 128; stride; stride /= 2) {
        if (l < stride && tmp[l + stride].beats(best)) {
            best = tmp[l + stride];
            tmp[l] = best;
        }
        __syncthreads();
    }
    best = tmp[0];
    float sum = 0;
    for (int j = l; j < vocab; j += 256) {
        float v = j < special ? fmaf(g, dz[j], z[j]) : z[j];
        sum += expf(v - best.z);
    }
    sum = sum256(sum);
    if (!l) {
        int gold = int(y[t].gold);
        float chosen = gold < special ? fmaf(g, dz[gold], z[gold]) : z[gold];
        result = {best.z - chosen + logf(sum), float(best.id)};
    }
}

struct Metrics {
    uint64_t n = 0, hits = 0, lost = 0, wins = 0;
    double nll = 0, weighted = 0, mass = 0;
    void add(Prediction p, Target y, bool correct) {
        require(isfinite(p.nll), "nonfinite calibration loss");
        bool hit = p.top == y.gold;
        ++n;
        hits += hit;
        lost += correct && !hit;
        wins += !correct && hit;
        nll += p.nll;
        weighted += p.nll * y.weight;
        mass += y.weight;
    }
    double mean() const { return nll / n; }
    double objective() const { return mass ? weighted / mass : mean(); }
};

void calibrate(const Options &o, const Corpus &data, const Tables &t, M head) {
    EpcaManifest m{};
    auto w = load(o.weights, m);
    auto expected = manifest(data.h, t.site_dim(), o.shards, 0, w.ecphoric);
    require(m.lut_tag == expected.lut_tag && m.table_tag == expected.table_tag &&
                m.hidden == expected.hidden && m.special_base == expected.special_base &&
                m.vocab == expected.vocab && m.site_dim == expected.site_dim &&
                m.target_base == expected.target_base && m.donor_base == expected.donor_base &&
                m.version == expected.version && m.tap_layer == expected.tap_layer &&
                (!w.multi || (m.tap_1 == expected.tap_1 && m.tap_2 == expected.tap_2)),
            "weights do not match calibration inputs");
    auto grid = choices();
    Device<Choice> device_grid(grid);
    vector<Metrics> real(grid.size()), shuf(grid.size());
    Projector projector(w.f, w.wk, o.shards);
    unique_ptr<Projector> ordered;
    if (w.order_gate)
        ordered = make_unique<Projector>(ordered_projector(w, o.shards));
    int capacity = 0;
    for (const Doc &d : data.docs)
        capacity = max(capacity, d.n);
    rt::Runtime bank(w, capacity, m.special_base, o.shards);
    bank.prepare(head);
    for (const Doc &d : data.docs) {
        auto rows = t.select(d.tokens, 0, d.n, w.ecphoric || (w.multi && m.rho_cap) ? 0 : d.prompt);
        auto plan = make_plan(d, t, rows, m);
        vector<float> scales(d.n, 1);
        for (int i = 0; i < int(plan.size()); ++i)
            scales[i] = plan[i].scale;
        Device<Byte> live(rows.live);
        M x = d.final_state(), tap(d.n, d.width * data.h.version);
        CU(cudaMemcpy(tap.p, d.tap, tap.count * 4, cudaMemcpyHostToDevice));
        M inputs[2];
        vector<Target> labels(d.n);
        for (int j = 0; j < d.n; ++j) {
            labels[j].gold = float(d.tokens[j + 1]);
            labels[j].weight = d.weights[j];
        }
        M y = upload(labels);
        for (int c = 0; c < 2; ++c) {
            bank.begin({1, m.tau_margin, m.delta_margin, c != 0});
            bank.prompt_end = d.prompt;
            bank.stage(d.n, tap, projector.apply(t, rows, c != 0), live.p,
                       ordered ? ordered->apply(t, rows, c != 0) : rt::Projection{});
            bank.set_plan(plan);
            inputs[c] = bank.projection_input(x, M(d.n, 1, scales));
            bank.commit(d.n);
        }
        for (int first = 0; first < d.n; first += 256) {
            int n = min(256, d.n - first), H = head.c;
            M z = mm(x.view(n, H, first * H), head, false, true), base(n, 4);
            auto target = (Target *)y.p + first;
            base_scores<<<n, 256>>>(z.p, head.r, target, (Score *)base.p);
            auto baseline = download<Score>(base);
            for (int c = 0; c < 2; ++c) {
                M dz = bank.project_logits(inputs[c], head, first, n);
                M results(int(grid.size()) * n, 2);
                sweep<<<dim3(n, unsigned(grid.size())), 256>>>(z.p, dz.p, (Score *)base.p, target,
                                                               device_grid.p, head.r, m.special_base,
                                                               m.delta_margin, (Prediction *)results.p);
                auto p = download<Prediction>(results);
                for (size_t k = 0; k < grid.size(); ++k)
                    for (int j = 0; j < n; ++j) {
                        Target label = labels[first + j];
                        (c ? shuf : real)[k].add(p[k * n + j], label, baseline[j].top == label.gold);
                    }
            }
        }
    }
    const auto &b = real.front();
    size_t selected = 0;
    double best = 0;
    ofstream report(o.report);
    report.exceptions(ios::failbit | ios::badbit);
    report << setprecision(10) << "{\"tokens\":" << b.n << ",\"base_hits\":" << b.hits
           << ",\"base_nll\":" << b.mean() << ",\"max_loss_rate\":" << o.max_loss_rate << ",\"grid\":[";
    for (size_t i = 0; i < grid.size(); ++i) {
        auto r = real[i], s = shuf[i];
        double lost = b.hits ? double(r.lost) / b.hits : 0;
        double objective = b.objective() - r.objective() - max(0., b.objective() - s.objective()) +
                           (double(r.hits) - max(b.hits, s.hits)) / b.n;
        bool feasible = lost <= o.max_loss_rate && r.mean() <= b.mean() && s.mean() <= b.mean() + .002;
        if (feasible && objective > best) {
            best = objective;
            selected = i;
        }
        report << (i ? "," : "") << "{\"tau_margin\":" << grid[i].tau << ",\"alpha\":" << grid[i].alpha
               << ",\"nll\":" << r.mean() << ",\"shuffled_nll\":" << s.mean() << ",\"hits\":" << r.hits
               << ",\"shuffled_hits\":" << s.hits << ",\"wins\":" << r.wins << ",\"losses\":" << r.lost
               << ",\"loss_rate\":" << lost << ",\"objective\":" << objective
               << ",\"feasible\":" << (feasible ? "true" : "false") << "}";
    }
    m.alpha = grid[selected].alpha;
    m.tau_margin = grid[selected].tau;
    report << "],\"tau_margin\":" << m.tau_margin << ",\"alpha\":" << m.alpha
           << ",\"delta_margin\":" << m.delta_margin << "}\n";
    report.close();
    if (!o.out.empty())
        save(o.out, m, w);
    cerr << "calibration tau=" << m.tau_margin << " alpha=" << m.alpha << " held-out tokens=" << b.n
         << '\n';
}

void check_sweep() {
    constexpr int n = 4, V = 120832, special = 120000;
    auto grid = choices();
    auto z = normal(n, V, .6f).cpu(), dz = normal(n, V, .4f).cpu();
    z[0] = z[V - 1] = 9;
    dz[0] = 0;
    dz[V - 1] = 100;
    z[V + special] = 10;
    z[V + 7] = 9.9f;
    z[2 * V + 7] = 9;
    z[2 * V + 13] = 7;
    z[3 * V + 7] = 11;
    M x(n, V, z), delta(n, V, dz);
    vector<Target> labels(n);
    for (int i = 0; i < n; ++i)
        labels[i].gold = float(i == 1 ? special : i);
    M y = upload(labels), base(n, 4), result(n * int(grid.size()), 2);
    base_scores<<<n, 256>>>(x.p, V, (Target *)y.p, (Score *)base.p);
    auto b = download<Score>(base);
    require(b[0].top == 0 && b[0].rival == V - 1 && b[0].margin == 0, "top two tie");
    Device<Choice> g(grid);
    sweep<<<dim3(n, unsigned(grid.size())), 256>>>(x.p, delta.p, (Score *)base.p, (Target *)y.p, g.p, V,
                                                   special, 1, (Prediction *)result.p);
    auto pred = download<Prediction>(result);
    for (size_t i = 0; i < grid.size(); ++i) {
        auto c = grid[i];
        for (int t = 0; t < n; ++t) {
            float gate = b[t].top >= special ? 0.f : c.alpha * clamp(c.tau - b[t].margin, 0.f, 1.f);
            double sum = 0;
            int top = 0;
            float peak = -INFINITY, gold = 0;
            for (int j = 0; j < V; ++j) {
                int k = t * V + j;
                float v = j < special ? fmaf(gate, dz[k], z[k]) : z[k];
                if (v > peak) {
                    peak = v;
                    top = j;
                }
                if (j == int(labels[t].gold))
                    gold = v;
                sum += exp(double(v));
            }
            auto p = pred[i * n + t];
            require(p.top == top && abs(p.nll - (log(sum) - gold)) < 1e-5, "full vocabulary sweep");
        }
    }
    cout << "PASS full-vocabulary calibration, ties and special tokens\n";
}

void run(const Options &o) {
    Tables table(o.donor / "donor.egm", o.bridge / "target_to_donor_lut.bin");
    Corpus data(o.cache, table);
    bool multi = data.h.version == 3;
    auto taps = to_string(data.h.tap_layer) + "," + to_string(data.h.reserved & 65535) + "," +
                to_string(data.h.reserved >> 16);
    require((o.arch.empty() || o.arch == (multi ? "v31" : "v21") || (multi && o.arch == "v32")) &&
                (o.taps.empty() || (multi && taps == o.taps)) &&
                (!o.cap || (multi && unsigned(o.think_open) < data.h.vocab &&
                            unsigned(o.think_close) < data.h.vocab && o.think_open != o.think_close)),
            "architecture, tap layers or reasoning IDs disagree with cache");
    Frozen target(o.head);
    require(target.h.rows == data.h.vocab && target.h.cols == data.h.hidden, "target head mismatch");
    if (!o.weights.empty())
        return calibrate(o, data, table, target.load());
    auto w = train(o, data, table, target);
    auto meta = manifest(data.h, table.site_dim(), o.shards, o.cap, o.arch == "v32", o.order_gate);
    if (multi) {
        meta.think_open = o.think_open;
        meta.think_close = o.think_close;
    }
    save(o.out, meta, w);
}
} // namespace epca::fit

#ifndef EPCA_TEST
int main(int argc, char **argv) try {
    using namespace epca;
    using namespace epca::fit;
    Context device;
    BL(cusolverDnCreate(&solver));
    if (argc >= 2 && std::string(argv[1]) == "--grad-check") {
        require(argc == 2 || (argc == 4 && std::string(argv[2]) == "--arch" &&
                              (std::string(argv[3]) == "v32" || std::string(argv[3]) == "v31" ||
                               std::string(argv[3]) == "v21")),
                "use --grad-check [--arch v21|v31|v32]");
        if (argc == 2 || std::string(argv[3]) == "v21") {
            std::cout << "EPCA v2.1" << std::endl;
            check_grad();
        }
        if (argc == 2 || std::string(argv[3]) == "v31") {
            std::cout << "EPCA v3.1" << std::endl;
            check_grad(true);
        }
        if (argc == 2 || std::string(argv[3]) == "v32") {
            std::cout << "EPCA v3.2" << std::endl;
            check_grad(true, true);
        }
        check_sweep();
    } else
        run(Options(argc, argv));
    CU(cudaDeviceSynchronize());
    BL(cusolverDnDestroy(solver));
    return 0;
} catch (const std::exception &e) {
    std::cerr << "epca_train: " << e.what() << '\n';
    return 1;
}
#endif
