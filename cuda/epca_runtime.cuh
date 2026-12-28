#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "engram_bpe_lut.cuh"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cstring>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace epca {
constexpr float Eps = 1e-5f, Daily = 1.f, Boost = 3.333333f, Folded = .15f;
static_assert(sizeof(size_t) == 8 && std::endian::native == std::endian::little);

inline void cuda_check(cudaError_t e, const char *what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
#define CU(x) ::epca::cuda_check((x), #x)
#define BL(x) ::epca::require((x) == 0, #x)
#define EACH(i, n)                                                                                       \
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size_t(n);                         \
         i += size_t(blockDim.x) * gridDim.x)
inline int blocks(size_t n) {
    // Bound the launch and let EACH cover subsequent tiles.
    return int(std::min<size_t>(65535, n / 256 + (n % 256 != 0)));
}
inline bool valid_shards(int shards) {
    return shards == 1 || shards == 2 || shards == 4 || shards == 8;
}

// Row-major matrices and stream-ordered allocations. A handle belongs to the
// current device. Foreign-device partial projections are staged explicitly.
inline thread_local cublasHandle_t blas = nullptr;
struct Context {
    cublasHandle_t previous = blas;
    int device = 0;
    explicit Context(int id = 0) {
        CU(cudaGetDevice(&device));
        CU(cudaSetDevice(id));
        BL(cublasCreate(&blas));
        BL(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH));
    }
    ~Context() {
        cublasDestroy(blas);
        blas = previous;
        cudaSetDevice(device);
    }
    Context(const Context &) = delete;
    Context &operator=(const Context &) = delete;
};

template <class T> struct Device {
    std::shared_ptr<T> owner;
    T *p = nullptr;
    size_t count = 0;
    Device() = default;
    explicit Device(size_t n, const T *host = nullptr) : count(n) {
        require(n > 0 && n <= SIZE_MAX / sizeof(T), "device allocation size");
        int id, pools = 0;
        CU(cudaGetDevice(&id));
        CU(cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported, id));
        if (pools)
            CU(cudaMallocAsync(&p, sizeof(T) * n, 0));
        else
            CU(cudaMalloc(&p, sizeof(T) * n));
        owner = std::shared_ptr<T>(p, [id, pools](T *a) {
            int prev = id;
            cudaGetDevice(&prev);
            if (prev != id)
                cudaSetDevice(id);
            if (pools)
                cudaFreeAsync(a, 0);
            else
                cudaFree(a);
            if (prev != id)
                cudaSetDevice(prev);
        });
        if (host)
            CU(cudaMemcpy(p, host, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    explicit Device(const std::vector<T> &v) : Device(v.size(), v.data()) {}
    std::vector<T> cpu() const {
        std::vector<T> v(count);
        CU(cudaMemcpy(v.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

struct M : Device<float> {
    int r = 0, c = 0;
    M() = default;
    size_t size() const { return size_t(r) * c; }
    M(int rows, int cols) : r(rows), c(cols) {
        require(r > 0 && c > 0, "matrix shape");
        static_cast<Device<float> &>(*this) = Device<float>(size());
    }
    M(int rows, int cols, const std::vector<float> &v) : M(rows, cols) {
        require(v.size() == count, "matrix payload");
        CU(cudaMemcpy(p, v.data(), count * sizeof(float), cudaMemcpyHostToDevice));
    }
    M view(int rows, int cols, size_t off = 0) const {
        require(rows > 0 && cols > 0 && off <= size() && size_t(rows) * cols <= size() - off, "matrix slice");
        M v = *this;
        v.r = rows;
        v.c = cols;
        v.p += off;
        v.count = v.size();
        return v;
    }
    M &zero() {
        CU(cudaMemsetAsync(p, 0, count * sizeof(float)));
        return *this;
    }
};

inline M mm(const M &a, const M &b, bool ta = false, bool tb = false, float scale = 1, M out = {},
            float beta = 0) {
    int m = ta ? a.c : a.r, k = ta ? a.r : a.c, n = tb ? b.r : b.c;
    require(k == (tb ? b.c : b.r), "GEMM inner dimension");
    if (!out.p)
        out = M(m, n);
    require(out.r == m && out.c == n, "GEMM output");
    BL(cublasSgemm(blas, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, k, &scale,
                   b.p, b.c, a.p, a.c, &beta, out.p, n));
    return out;
}
inline M columns(const M &x, int start, int width) {
    require(start >= 0 && start <= x.c - width, "column range");
    if (width == x.c)
        return x;
    M y(x.r, width);
    CU(cudaMemcpy2DAsync(y.p, width * 4, x.p + start, x.c * 4, width * 4, x.r, cudaMemcpyDeviceToDevice));
    return y;
}
inline void place(M dst, int col, const M &src) {
    require(src.r == dst.r && col >= 0 && col <= dst.c - src.c, "column destination");
    CU(cudaMemcpy2DAsync(dst.p + col, dst.c * 4, src.p, src.c * 4, src.c * 4, src.r,
                         cudaMemcpyDeviceToDevice));
}
inline M constant(int r, int c, float x) {
    return M(r, c, std::vector<float>(size_t(r) * c, x));
}

__device__ inline float warp_sum(float v) {
    for (int k = 16; k; k /= 2)
        v += __shfl_xor_sync(0xffffffffu, v, k);
    return v;
}
__device__ inline float sum256(float v) {
    __shared__ float sums[8];
    v = warp_sum(v);
    if (!(threadIdx.x % 32))
        sums[threadIdx.x / 32] = v;
    __syncthreads();
    float sum = warp_sum(threadIdx.x % 32 < 8 ? sums[threadIdx.x % 32] : 0.f);
    __syncthreads();
    return sum;
}
__device__ inline float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}
__host__ __device__ inline int bucket(int distance) {
    if (!distance)
        return 0;
#ifdef __CUDA_ARCH__
    return min(Buckets - 1, 32 - __clz(distance));
#else
    return std::min(Buckets - 1, int(std::bit_width(unsigned(distance))));
#endif
}

struct FactParams {
    const float *bd, *W, *bh, *wd, *wc, *bc;
};
struct DemandInput {
    float margin, first, second;
};
__host__ __device__ inline float fact_power(float p, float threshold, int power) {
    return p < threshold ? 0.f : power == 0 ? 1.f : power == 1 ? p : p * p;
}
// Fixed reduction order, independent of prefill or verification width.
static __global__ void demand_hidden(const float *x, const float *W, float *pre, int H,
                                     float *normalized = nullptr) {
    int r = blockIdx.x, l = threadIdx.x;
    x += size_t(r) * H;
    float ss = 0;
    for (int i = l; i < H; i += 256)
        ss = fmaf(x[i], x[i], ss);
    float inv = rsqrtf(sum256(ss) / H + Eps);
    if (normalized)
        for (int i = l; i < H; i += 256)
            normalized[size_t(r) * H + i] = x[i] * inv;
    for (int a = l / 32; a < 16; a += 8) {
        float dot = 0;
        for (int i = 4 * (l % 32); i < H; i += 128)
            for (int j = i; j < min(i + 4, H); ++j)
                dot = fmaf(W[a * H + j], x[j] * inv, dot);
        dot = warp_sum(dot);
        if (!(l % 32))
            pre[16 * r + a] = dot;
    }
}
__device__ inline float demand_logit(FactParams p, const float *pre, DemandInput x) {
    float z = *p.bd;
    for (int i = 0; i < 16; ++i) {
        float u = pre[i] + p.bh[i];
        z = fmaf(p.wd[i], u * sigmoid(u), z);
    }
    return fmaf(p.wd[18], x.second, fmaf(p.wd[17], x.first, fmaf(p.wd[16], x.margin, z)));
}
__device__ inline float coherence_logit(FactParams p, const float *x) {
    float z = *p.bc;
    for (int i = 0; i < 12; ++i)
        z = fmaf(p.wc[i], x[i], z);
    return z;
}
__device__ inline float cosine(float dot, float a, float b) {
    return a > 0 && b > 0 ? dot * rsqrtf(a * b) : 0.f;
}

struct Demand {
    FactParams params{};
    const float *pre = nullptr;
    float *probability = nullptr;
    float threshold = 0;
};

namespace rt {
// src is the untouched layer input [tokens,4,H]. Accumulate in FP32 even
// when the four stored streams are BF16. Never alias the residual output.
template <class T> static __global__ void mean4(const T *src, float *out, int hidden) {
    int r = blockIdx.x;
    src += size_t(r) * 4 * hidden;
    out += size_t(r) * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        out[i] = .25f * (float(src[i]) + float(src[i + hidden]) + float(src[i + 2 * hidden]) +
                         float(src[i + 3 * hidden]));
}

constexpr int MaxThinkBank = 64;
struct Phases {
    int first_refresh = 64, refresh_every = 128;
    float think_scale = .75f, answer_scale = 1, think_tau = 0, think_rho_cap = -1;
};
struct Recall {
    int count = 0, rows[MaxThinkBank]{};
    float cap = 0, scale = 1, tau = 0;
};

// Rows are absolute K/V positions, newest first. A speculative branch
// works on a private copy. Only the accepted path advances persistent state.
struct ThinkSelector {
    using Gram = std::array<uint32_t, 4>;
    // A staged branch borrows the committed set. Only new suffixes need
    // to be copied when forking a speculative path.
    std::set<Gram> seen;
    const std::set<Gram> *prefix = nullptr;
    struct Entry {
        int row, order;
        uint32_t peak;
        auto eviction_key() const { return std::tuple{order, peak, row}; }
    };
    std::vector<Entry> pending;
    Recall published;
    bool thinking = false;
    int committed = 0;

    ThinkSelector branch() const {
        ThinkSelector state;
        state.prefix = &seen;
        state.pending = pending;
        state.published = published;
        state.thinking = thinking;
        state.committed = committed;
        return state;
    }
    void seed(Suffix s) {
        if (s.keep)
            seen.insert({s.id[0], s.id[1], s.id[2], s.id[3]});
    }
    void publish() {
        published.count = int(pending.size());
        for (int i = 0; i < published.count; ++i)
            published.rows[i] = pending[i].row;
    }
    Recall advance(int id, Suffix s, int row, uint32_t pad, const EpcaManifest &m, const Phases &cfg,
                   bool prompt = false) {
        if (prompt)
            seed(s);
        if (unsigned(id) == m.think_open) {
            thinking = true;
            committed = 0;
        } else if (thinking && unsigned(id) == m.think_close) {
            publish();
            thinking = false;
        } else if (!prompt && thinking) {
            Gram g{s.id[0], s.id[1], s.id[2], s.id[3]};
            int order = int(std::find(g.begin(), g.end(), pad) - g.begin());
            if (s.keep && order >= 2 && (!prefix || !prefix->contains(g)) && seen.insert(g).second) {
                // Protect the newest 24. Prefer higher order, then peak donor ID,
                // then newer absolute rows, exactly as in Python.
                pending.insert(pending.begin(),
                               {row, order, *std::max_element(g.begin(), g.begin() + order)});
                if (pending.size() > MaxThinkBank) {
                    auto victim = std::min_element(pending.begin() + 24, pending.end(),
                        [](const Entry &a, const Entry &b) { return a.eviction_key() < b.eviction_key(); });
                    pending.erase(victim);
                }
            }
            int elapsed = ++committed - cfg.first_refresh;
            if (cfg.first_refresh &&
                (elapsed == 0 || (elapsed > 0 && cfg.refresh_every && elapsed % cfg.refresh_every == 0)))
                publish();
        }
        Recall r = published;
        r.scale = thinking ? cfg.think_scale : cfg.answer_scale;
        r.tau = thinking ? cfg.think_tau : 0;
        r.cap = thinking
                    ? (cfg.think_rho_cap < 0 ? .5f * m.rho_cap : std::min(cfg.think_rho_cap, m.rho_cap))
                    : m.rho_cap;
        return r;
    }
};

struct Profile {
    float alpha = Daily, tau_margin = 2.40f, delta_margin = 1.f;
    bool shuffle = false, prompt_bank = true;
    Phases phases{};
    float local_scale = .5f;
    bool continuation_enabled = false;
    void validate() const {
        require(std::isfinite(local_scale) && local_scale >= 0, "invalid local scale");
        auto p = phases;
        require(p.first_refresh >= 0 && p.refresh_every >= 0 &&
                    std::isfinite(p.think_scale + p.answer_scale + p.think_tau) && p.think_scale >= 0 &&
                    p.answer_scale >= 0 && p.think_tau >= 0 &&
                    (p.think_rho_cap == -1 || (p.think_rho_cap >= 0 && p.think_rho_cap <= 1)),
                "invalid reasoning settings");
        require(std::isfinite(alpha) && alpha >= 0 && std::isfinite(tau_margin) && tau_margin > 0 &&
                    std::isfinite(delta_margin) && delta_margin > 0,
                "invalid gate settings");
    }
    // Pair this namespace with the backbone KV prefix key. Positive
    // strengths can change between turns without changing any bank rows.
    int cache_class() const { return alpha == 0.f ? 0 : shuffle ? 2 : 1; }
};

struct Pick {
    float value;
    int id;
    __device__ bool better(Pick b) const { return value > b.value || (value == b.value && id < b.id); }
};
struct Top2 {
    Pick first, second;
    __device__ void add(Pick p) {
        if (p.better(first)) {
            second = first;
            first = p;
        } else if (p.better(second))
            second = p;
    }
};

__host__ __device__ inline float margin_gate(float margin, int winner, int special, Profile cfg) {
    if (winner >= special || !(margin < cfg.tau_margin) || cfg.alpha == 0)
        return 0.f;
    return cfg.alpha * fminf(1.f, fmaxf(0.f, (cfg.tau_margin - margin) / cfg.delta_margin));
}

// One block per query and vocabulary partition. The second reduction keeps
// both winners even when they originate in the same uneven partition.
static __global__ void top2(const float *logits, int vocab, Top2 *picks) {
    int t = blockIdx.x, s = blockIdx.y, l = threadIdx.x;
    size_t begin = size_t(vocab) * s / gridDim.y, end = size_t(vocab) * (s + 1) / gridDim.y;
    Pick none{-CUDART_INF_F, INT_MAX};
    Top2 pair{none, none};
    for (size_t j = begin + l; j < end; j += 256)
        pair.add({logits[size_t(t) * vocab + j], int(j)});
    __shared__ Top2 tmp[256];
    tmp[l] = pair;
    __syncthreads();
    for (int k = 128; k; k /= 2) {
        if (l < k) {
            pair.add(tmp[l + k].first);
            pair.add(tmp[l + k].second);
            tmp[l] = pair;
        }
        __syncthreads();
    }
    if (!l)
        picks[size_t(t) * gridDim.y + s] = pair;
}

static __global__ void margin_count(const Top2 *picks, int n, int shards, int special, Profile profile,
                                   float *gate, int *active, const Recall *plan = nullptr, Demand demand = {}) {
    EACH(t, n) {
        Pick none{-CUDART_INF_F, INT_MAX};
        Top2 p{none, none};
        for (int s = 0; s < shards; ++s) {
            auto x = picks[t * shards + s];
            p.add(x.first);
            p.add(x.second);
        }
        auto cfg = profile;
        if (plan) {
            cfg.alpha *= plan[t].scale;
            if (plan[t].tau)
                cfg.tau_margin = plan[t].tau;
        }
        gate[t] = margin_gate(p.first.value - p.second.value, p.first.id, special, cfg);
        if (demand.pre) {
            DemandInput in{p.first.value - p.second.value, p.first.value, p.second.value};
            float d = sigmoid(demand_logit(demand.params, demand.pre + 16 * t, in));
            demand.probability[t] = d;
            if (d < demand.threshold)
                gate[t] = 0;
        }
        if (gate[t])
            atomicAdd(active, 1);
    }
}

inline int open(const M &z, int shards, int special, Profile cfg, M gate, const Recall *plan = nullptr,
                Demand demand = {}) {
    cfg.validate();
    require(valid_shards(shards) && z.c > 1 && special > 0 && special <= z.c && gate.size() == z.r,
            "invalid gate shape");
    Device<Top2> picks(size_t(z.r) * shards);
    Device<int> active(1);
    CU(cudaMemsetAsync(active.p, 0, sizeof(int)));
    top2<<<dim3(z.r, shards), 256>>>(z.p, z.c, picks.p);
    margin_count<<<blocks(z.r), 256>>>(picks.p, z.r, shards, special, cfg, gate.p, active.p, plan, demand);
    return active.cpu()[0];
}

static __global__ void scale_delta(float *dh, const float *gate, size_t n, int hidden) {
    EACH(i, n) dh[i] = gate[i / hidden] ? gate[i / hidden] * dh[i] : 0.f;
}
static __global__ void add_logits(float *base, const float *delta, const float *gate, size_t n, int vocab,
                                  int special) {
    EACH(i, n) if (gate[i / vocab] && i % vocab < special) base[i] += delta[i];
}

struct Weights {
    M f[2], wk[2], uk, bk, wq, gq, gk, bias, sink, sb, v1, v2, wg, bg, out;
    bool multi = false, reasoning = false;
    bool ecphoric = false, order_gate = false;
    bool selective = false;
    float threshold = 0;
    int power = 1;
    bool prospective = false;
    unsigned prospective_k = 0;
    float rho_0_cap = 0, tau_cue = 0;
    std::array<Byte, 32> cues_sha256{};
    std::vector<Gram> grams;
    M embeddings, ret, q0, gq0, wg0, bg0, sink0, sb0, rho0, brho0, down0, up0, gk0, bk0;
    M bd, demand, bh, wd, wc, bc;
    FactParams fact() const { return {bd.p, demand.p, bh.p, wd.p, wc.p, bc.p}; }
    M gkl, vl, gvl, bl, lambda, order;
    M uk1, uk2, qr, gqr, gr, bgr, br, sr, sbr, rho, brho;
    std::vector<std::pair<const char *, M *>> tensors() {
        std::vector<std::pair<const char *, M *>> items{
            {"F0", &f[0]},    {"W_K0", &wk[0]},     {"F1", &f[1]},       {"W_K1", &wk[1]},
            {"U_K", &uk},     {"b_K", &bk},         {"W_Q", &wq},        {"gamma_Q", &gq},
            {"gamma_K", &gk}, {"dist_bias", &bias}, {"sink_key", &sink}, {"sink_bias", &sb},
            {"W_V1", &v1},    {"W_V2", &v2},        {"W_g", &wg},        {"b_g", &bg},
            {"W_out", &out}};
        if (multi) {
            items[4].first = "U_K_tap_0";
            items[6].first = "W_Q_P";
            items[7].first = "gamma_Q_P";
            items[9].first = "pos_bias_P";
            items[10].first = "sink_key_P";
            items[11].first = "sink_bias_P";
            items[14].first = "W_g_P";
            items[15].first = "b_g_P";
            items.insert(items.end(), {{"U_K_tap_1", &uk1}, {"U_K_tap_2", &uk2}});
        }
        if (reasoning)
            items.insert(items.end(), {{"W_Q_R", &qr},
                                       {"gamma_Q_R", &gqr},
                                       {"W_g_R", &gr},
                                       {"b_g_R", &bgr},
                                       {"pos_bias_R", &br},
                                       {"sink_key_R", &sr},
                                       {"sink_bias_R", &sbr},
                                       {"W_rho", &rho},
                                       {"b_rho", &brho}});
        if (ecphoric)
            items.insert(items.end(), {{"gamma_K_L", &gkl}, {"W_V_L", &vl}, {"gamma_V_L", &gvl},
                                       {"b_L", &bl}, {"lambda_L_logit", &lambda}});
        if (order_gate)
            items.emplace_back("order_gate_L", &order);
        if (selective)
            items.insert(items.end(), {{"b_demand", &bd}, {"W_demand", &demand}, {"b_demand_hidden", &bh},
                                       {"w_demand", &wd}, {"w_coherence", &wc}, {"b_coherence", &bc}});
        if (prospective)
            items.insert(items.end(), {{"W_ret",&ret},{"W_Q_0",&q0},{"gamma_Q_0",&gq0},{"W_g_0",&wg0},
                {"b_g_0",&bg0},{"sink_key_0",&sink0},{"sink_bias_0",&sb0},{"W_rho_0",&rho0},
                {"b_rho_0",&brho0},{"U_K_0_down",&down0},{"U_K_0_up",&up0},{"gamma_K_0",&gk0},{"b_K_0",&bk0}});
        return items;
    }
};

static __global__ void unit_rms(const float *x, float *out, int h) {
    size_t off = size_t(blockIdx.x) * h;
    float ss = 0;
    for (int j = threadIdx.x; j < h; j += 256)
        ss += x[off + j] * x[off + j];
    float inv = rsqrtf(sum256(ss) / h + Eps);
    for (int j = threadIdx.x; j < h; j += 256)
        out[off + j] = x[off + j] * inv;
}
inline M normalized(M x) {
    M y(x.r, x.c);
    unit_rms<<<x.r, 256>>>(x.p, y.p, x.c);
    return y;
}

static __global__ void norm(float *x, const float *gamma, const float *bias = nullptr) {
    size_t i = size_t(blockIdx.x) * B + threadIdx.x, j = i % J;
    float v = x[i] + (bias ? bias[j] : 0.f);
    __shared__ float sums[2];
    float ss = warp_sum(v * v);
    if (!(threadIdx.x & 31))
        sums[threadIdx.x / 32] = ss;
    __syncthreads();
    x[i] = v * rsqrtf((sums[0] + sums[1]) / B + Eps) * gamma[j];
}
static __global__ void activate(float *v, size_t n) {
    EACH(i, n) v[i] *= sigmoid(v[i]);
}

struct View {
    const float *keys, *values;
    const Byte *keep;
};
struct Attention {
    const float *q, *gate, *head, *bias, *sink, *sb, *bg;
    float *mix;
};

// Parent indices encode an optional topologically ordered speculation tree.
// The bank's absolute positions remain meaningful when writes are frozen.
// One warp handles a query/head, with a stable online softmax initialized
// to the learnable sink. The sink contributes denominator but no value.
static __global__ void attend(View bank, Attention f, int limit, int start, const int *parents,
                              int prompt = 0, const Recall *recall = nullptr, const float *rho = nullptr,
                              const float *brho = nullptr, float cap0 = 0, int first0 = 0) {
    int r = blockIdx.x, a = threadIdx.x / 32, l = threadIdx.x % 32;
    int j = a * B + l;
    size_t i = size_t(r) * J + j, idx = size_t(r) * A + a;
    if (cap0 && (r < first0 || !f.gate[r])) return;
    if (recall && (!f.gate[r] || !recall[r].count || !recall[r].cap))
        return;
    if (!f.gate[r]) {
        f.mix[i] = f.mix[i + 32] = 0.f;
        return;
    }
    float u = f.q[i], v = f.q[i + 32];
    float peak = warp_sum(u * f.sink[j] + v * f.sink[j + 32]) * .125f + f.sb[a];
    float den = 1.f, x = 0.f, y = 0.f;
    int row = start + r, dist = 0;
    if (cap0) row = limit - 1;
    else if (recall)
        row = recall[r].rows[0];
    else if (!parents && row >= limit) {
        dist = row - limit + 1;
        row = limit - 1;
    }
    while (row >= 0) {
        if (cap0 || recall || (row < limit && (a >= Nonlocal || dist >= 2) && bank.keep[row])) {
            size_t k = size_t(row) * J + j;
            float z = warp_sum(u * bank.keys[k] + v * bank.keys[k + 32]) * .125f +
                      (cap0 ? 0.f : f.bias[a * Buckets + bucket(prompt ? max(0, prompt - 1 - row) : dist)]);
            float next = fmaxf(peak, z), old = expf(peak - next), p = expf(z - next);
            den = den * old + p;
            x = x * old + p * bank.values[k];
            y = y * old + p * bank.values[k + 32];
            peak = next;
        }
        if (recall) {
            if (++dist == recall[r].count)
                break;
            row = recall[r].rows[dist];
            continue;
        }
        if (parents && row >= start) {
            int parent = parents[row - start];
            if (parent < -1 || parent >= row - start)
                break;
            row = start + parent;
        } else
            --row;
        ++dist;
    }
    float scale = sigmoid(f.head[idx] + f.bg[a]) / den;
    if (cap0 || recall) {
        scale *= (cap0 ? cap0 : recall[r].cap) * sigmoid(rho[idx] + brho[a]);
        f.mix[i] += scale * x;
        f.mix[i + 32] += scale * y;
        return;
    }
    f.mix[i] = scale * x;
    f.mix[i + 32] = scale * y;
}

struct Projection {
    M values, keys;
};

struct Coherence {
    const float *prompt = nullptr;
    const Recall *plan = nullptr;
    float *features = nullptr;
    FactParams params{};
    const float *demand = nullptr;
    float threshold = 0;
    int power = 1;
    float *probability = nullptr;
};

// One warp per head. The local donor never receives semantic taps, the
// episodic MLP or attention over earlier rows. Training shares this forward.
static __global__ void complete(float *out, const float *mix, const float *q, const float *k,
                                const float *v, const Byte *live, const float *bias,
                                const float *lambda, float scale, float *active = nullptr,
                                float *gates = nullptr, Coherence fact = {}) {
    int t = blockIdx.x, a = threadIdx.x / 32, lane = threadIdx.x % 32;
    size_t h = size_t(t) * A + a, i = h * B + lane;
    float g = 0;
    if (active && !active[t])
        return;
    if (scale && live[t])
        g = sigmoid(warp_sum(q[i] * k[i] + q[i + 32] * k[i + 32]) * .125f + bias[a]);
    if (gates && !lane)
        gates[h] = g;
    float gain = scale * sigmoid(*lambda) * g;
    if (fact.prompt) {
        bool kept = scale && live[t], reasoning = fact.plan && fact.plan[t].count && fact.plan[t].cap;
        float x = mix[i], y = mix[i + 32], p0 = fact.prompt[i], p1 = fact.prompt[i + 32];
        float t0 = x - p0, t1 = y - p1;
        float l0 = kept ? g * v[i] : 0.f, l1 = kept ? g * v[i + 32] : 0.f;
        float avg = sum256(lane ? 0.f : g) / A;
        float energy = sum256(x * x + y * y) / J;
        float relevance = avg + (1 - avg) * (energy / (energy + .04f));
        float pp = sum256(p0 * p0 + p1 * p1), tt = sum256(t0 * t0 + t1 * t1), ll = sum256(l0 * l0 + l1 * l1);
        float pt = sum256(p0 * t0 + p1 * t1), pl = sum256(p0 * l0 + p1 * l1), tl = sum256(t0 * l0 + t1 * l1);
        float sq = sum256(lane ? 0.f : g * g) / A;
        if (!threadIdx.x) {
            float features[] = {float(kept), kept ? live[t] / 4.f : 0.f, float(reasoning),
                                log1pf(pp / J), log1pf(tt / J), log1pf(ll / J),
                                cosine(pt, pp, tt), cosine(pl, pp, ll), cosine(tl, tt, ll),
                                avg, sq, relevance};
            if (fact.features)
                for (int j = 0; j < 12; ++j)
                    fact.features[t * 12 + j] = features[j];
            if (active) {
                float prob = fact.demand[t] * sigmoid(coherence_logit(fact.params, features));
                if (fact.probability)
                    fact.probability[t] = prob;
                else
                    active[t] *= fact_power(prob, fact.threshold, fact.power);
                active[t] *= relevance;
            }
        }
        float factor = active ? 1.f : relevance;
        out[i] = factor * (x + (kept ? gain * v[i] : 0.f));
        out[i + 32] = factor * (y + (kept ? gain * v[i + 32] : 0.f));
        return;
    }
    out[i] = mix[i] + gain * v[i];
    out[i + 32] = mix[i + 32] + gain * v[i + 32];
}

struct Snapshot {
    uint64_t identity = 0;
    // Without a caller-provided immutable model key, a snapshot only
    // belongs to the originating runtime. Do not keep device memory alive.
    std::weak_ptr<Byte> origin;
    int cache_class = 0;
    std::vector<int> ids;
    std::vector<float> keys, values, taps;
    std::vector<Byte> keep;
};

#if CUDART_VERSION >= 12040
// Single-token decode. Stable scratch addresses allow reuse across requests
// and changing caller buffers. Only the open branch reads W_corr.
static __global__ void decide(const float *gate, cudaGraphConditionalHandle condition) {
    cudaGraphSetConditional(condition, *gate != 0);
}
static __global__ void folded_mv(const float *corr, const float *mix, float *out, int rows) {
    int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (r >= rows)
        return;
    float z = 0;
    for (int j = lane; j < J; j += 32)
        z += corr[size_t(r) * J + j] * mix[j];
    z = warp_sum(z);
    if (!lane)
        out[r] = z;
}
struct Conditional {
    cudaGraphExec_t exec = nullptr;
    M gate{1, 1}, mix{1, J}, dz;
    explicit Conditional(M corr) : dz(1, corr.r) {
        struct Graph {
            cudaGraph_t g{};
            ~Graph() {
                if (g)
                    cudaGraphDestroy(g);
            }
        } graph;
        CU(cudaGraphCreate(&graph.g, 0));
        cudaGraphConditionalHandle cond;
        CU(cudaGraphConditionalHandleCreate(&cond, graph.g, 0, 0));
        cudaGraphNode_t ready, branch, mv;
        void *args[] = {&gate.p, &cond};
        cudaKernelNodeParams k{};
        k.func = reinterpret_cast<void *>(decide);
        k.gridDim = k.blockDim = dim3(1);
        k.kernelParams = args;
        CU(cudaGraphAddKernelNode(&ready, graph.g, nullptr, 0, &k));
        cudaGraphNodeParams node{};
        node.type = cudaGraphNodeTypeConditional;
        node.conditional.type = cudaGraphCondTypeIf;
        node.conditional.handle = cond;
        node.conditional.size = 1;
#if CUDART_VERSION >= 13000
        CU(cudaGraphAddNode(&branch, graph.g, &ready, nullptr, 1, &node));
#else
        CU(cudaGraphAddNode(&branch, graph.g, &ready, 1, &node));
#endif
        void *params[] = {&corr.p, &mix.p, &dz.p, &corr.r};
        k.func = reinterpret_cast<void *>(folded_mv);
        k.gridDim = dim3((corr.r + 7) / 8);
        k.blockDim = dim3(256);
        k.kernelParams = params;
        CU(cudaGraphAddKernelNode(&mv, node.conditional.phGraph_out[0], nullptr, 0, &k));
        CU(cudaGraphInstantiate(&exec, graph.g, 0));
    }
    ~Conditional() {
        if (exec)
            cudaGraphExecDestroy(exec);
    }
};
#endif

// A Runtime is request-local. Snapshot keys must incorporate the immutable
// model, LUT, weights and table identity supplied by the caller.
// Last 64 raw tap rows at the boundary, followed by the final hidden state.
static __global__ void summary(const float *history, int rows, int end, int h, const float *last, float *psi) {
    EACH(i, 4 * h) {
        if (i >= 3 * h) psi[i] = last[i - 3 * h];
        else {
            float sum = 0;
            for (int j = max(0,end-64); j < end; ++j)
                sum += history[(i/h * rows + j)*h + i%h];
            psi[i] = sum / min(64,end);
        }
    }
}
static __global__ void score_cues(const float *projection, const float *embedding, int n, float *scores) {
    int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= n) return;
    float dot = 0;
    for (int j = lane * 4; j < lane * 4 + 4; ++j)
        dot = fmaf(embedding[row * RetRank + j], projection[j], dot);
    dot = warp_sum(dot);
    if (!lane) scores[row] = dot;
}
inline std::vector<int> cue_top(const Weights &w, const std::vector<float> &scores, const std::set<Gram> &seen) {
    std::vector<int> ids;
    for (int i = 0; i < int(scores.size()); ++i)
        if (scores[i] >= w.tau_cue && !seen.contains(w.grams[i])) ids.push_back(i);
    size_t n = std::min<size_t>(ids.size(), w.prospective_k);
    std::partial_sort(ids.begin(), ids.begin()+n, ids.end(), [&](int a, int b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    ids.resize(n);
    return ids;
}

struct Runtime {
    Weights w;
    Profile profile;
    uint64_t identity;
    M keys, values;
    Device<Byte> keep;
    int capacity, shards, special;
    int committed = 0, written = 0, pending = 0;
    bool decoding = false, capture = false, has_recall = false;
    // written is the frozen prompt read limit. Rows beyond it are
    // reasoning scratch or accepted continuation rows for the next turn.
    int bank_materialized_tokens = 0;
    bool local_enabled() const { return profile.alpha && w.ecphoric && profile.local_scale; }
    mutable Projection zero;
    mutable int boundary = 0;
    Projection local;
    Device<Byte> local_live;
    int prompt_end = 0;
    Device<Recall> plan;
    mutable M corr, bound_head;
#if CUDART_VERSION >= 12040
    mutable std::shared_ptr<Conditional> graph;
#endif
    void prepare(M lm_head) const {
        if (!w.multi || bound_head.p == lm_head.p)
            return;
        corr = mm(lm_head, w.out);
        bound_head = lm_head;
#if CUDART_VERSION >= 12040
        graph.reset();
#endif
    }
    // Install after stage(). Absolute recall positions may include this
    // query's own row, but never a later candidate in the staged batch.
    void set_plan(const std::vector<Recall> &rows) {
        require(rows.empty() || rows.size() == size_t(pending), "plan must match staged batch");
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto &r = rows[i];
            require(r.count >= 0 && r.count <= MaxThinkBank, "invalid recall count");
            require(std::isfinite(r.scale) && r.scale >= 0 && std::isfinite(r.tau) && r.tau >= 0 &&
                        r.cap >= 0 && r.cap <= 1 && (!r.count || w.reasoning), "invalid recall settings");
            for (int j = 0; j < r.count; ++j)
                require(r.rows[j] >= 0 && r.rows[j] <= committed + int(i), "invalid recall row");
        }
        plan = rows.empty() ? Device<Recall>{} : Device<Recall>(rows);
        has_recall =
            std::any_of(rows.begin(), rows.end(), [](const Recall &r) { return r.count && r.cap; });
    }

    Runtime(Weights weights, int context, int special_base, int partitions = 1, uint64_t id = 0)
        : w(std::move(weights)), identity(id), keys(context, J), values(context, J), keep(context),
          capacity(context), shards(partitions), special(special_base) {
        require(valid_shards(shards) && special > 0, "invalid runtime settings");
    }
    void begin(Profile cfg = {}) {
        cfg.validate();
        profile = cfg;
        committed = written = bank_materialized_tokens = pending = 0;
        local = {};
        local_live = {};
        decoding = capture = false;
        prompt_end = boundary = 0;
        zero = {};
        set_plan({});
    }
    void enter_decode() {
        require(!pending, "uncommitted prompt");
        decoding = true;
    }
    bool frozen() const { return decoding && profile.prompt_bank; }
    void flush_continuation() {
        require(!pending, "commit candidates before flushing");
        if (profile.continuation_enabled && profile.alpha)
            bank_materialized_tokens = committed;
    }
    Snapshot snapshot(const std::vector<int> &ids) const {
        int count = bank_materialized_tokens;
        require(ids.size() >= size_t(count) && !pending, "incomplete prefix");
        Snapshot s;
        s.identity = identity;
        s.origin = keep.owner;
        s.cache_class = profile.cache_class();
        if (!count || !profile.alpha)
            return s;
        s.ids.assign(ids.begin(), ids.begin() + count);
        s.keys = keys.view(count, J).cpu();
        s.values = values.view(count, J).cpu();
        s.keep.resize(count);
        CU(cudaMemcpy(s.keep.data(), keep.p, count, cudaMemcpyDeviceToHost));
        return s;
    }
    int restore(const Snapshot &s, const std::vector<int> &ids) {
        require(!pending && !committed && !decoding, "restore only at prefill start");
        if (!profile.alpha || s.identity != identity || s.cache_class != profile.cache_class() ||
            (!identity && s.origin.lock().get() != keep.p))
            return 0;
        size_t n = 0;
        while (n < ids.size() && n < s.ids.size() && n < size_t(capacity) && s.ids[n] == ids[n])
            ++n;
        if (!n)
            return 0;
        require(s.keys.size() >= n * J && s.values.size() >= n * J && s.keep.size() >= n,
                "truncated prefix");
        CU(cudaMemcpy(keys.p, s.keys.data(), n * J * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(values.p, s.values.data(), n * J * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(keep.p, s.keep.data(), n, cudaMemcpyHostToDevice));
        return committed = written = bank_materialized_tokens = int(n);
    }

    // Stage a contiguous chunk or speculative candidates. Project all donor
    // shards before adding the semantic tap, normalizing keys or applying SiLU.
    void stage(int n, const M &tap, const Projection &p, const Byte *live,
               const Projection &ordered = {}) {
        require(!pending && n > 0 && n <= capacity - committed, "bank capacity or pending step");
        if (frozen() && profile.continuation_enabled)
            capture = true;
        if (local_enabled()) {
            const auto &src = w.order_gate ? ordered : p;
            require(src.keys.r == n && src.keys.c == J && src.values.r == n && src.values.c == J && live,
                    "missing local donor projection");
            local_live = Device<Byte>(n);
            CU(cudaMemcpyAsync(local_live.p, live, n, cudaMemcpyDeviceToDevice));
            local = {mm(src.values, w.vl, false, true), M(n, J)};
            CU(cudaMemcpyAsync(local.keys.p, src.keys.p, size_t(n) * J * 4, cudaMemcpyDeviceToDevice));
            norm<<<n * A, B>>>(local.keys.p, w.gkl.p);
            norm<<<n * A, B>>>(local.values.p, w.gvl.p);
        }
        if (!profile.alpha || (frozen() && !capture)) {
            pending = n;
            return;
        }
        require(tap.r == n && p.keys.r == n && p.keys.c == J && p.values.r == n && p.values.c == J && live,
                "invalid bank inputs");
        size_t offset = size_t(committed) * J;
        M k = keys.view(n, J, offset), v = values.view(n, J, offset);
        CU(cudaMemcpyAsync(keep.p + committed, live, n, cudaMemcpyDeviceToDevice));
        CU(cudaMemcpyAsync(k.p, p.keys.p, size_t(n) * J * 4, cudaMemcpyDeviceToDevice));
        CU(cudaMemcpyAsync(v.p, p.values.p, size_t(n) * J * 4, cudaMemcpyDeviceToDevice));
        if (w.multi) {
            // Three raw [n,H] planes stacked vertically. Keep inputs read-only.
            int h = w.uk.c;
            require(tap.c == 3 * h, "expected three tap planes");
            auto planes = tap.view(3 * n, h);
            size_t off = 0;
            for (auto u : {w.uk, w.uk1, w.uk2}) {
                mm(normalized(planes.view(n, h, off)), u, false, true, 1, k, 1);
                off += size_t(n) * h;
            }
        } else
            mm(tap, w.uk, false, true, 1, k, 1);
        norm<<<n * A, B>>>(k.p, w.gk.p, w.bk.p);
        M act = mm(v, w.v1, false, true);
        activate<<<blocks(act.size()), 256>>>(act.p, act.size());
        mm(act, w.v2, false, true, 1, v, 1);
        pending = n;
    }

    M read_mix(const M &hidden, const M &gate, const int *parents = nullptr, M mix = {},
               M demand = {}, M probability = {}) const {
        int n = hidden.r;
        require(n == pending && gate.size() == n, "invalid query shape");
        if (!profile.alpha)
            return M(n, J).zero();
        M q = mm(hidden, w.wq, false, true), head = mm(hidden, w.wg, false, true);
        if (!mix.p)
            mix = M(n, J);
        norm<<<n * A, B>>>(q.p, w.gq.p);
        Attention f{q.p, gate.p, head.p, w.bias.p, w.sink.p, w.sb.p, w.bg.p, mix.p};
        int limit = frozen() ? written : committed + n;
        if (w.multi && prompt_end)
            limit = std::min(limit, prompt_end);
        attend<<<n, 256>>>({keys.p, values.p, keep.p}, f, limit, committed, parents,
                           w.multi ? prompt_end : 0);
        M prompt = mix;
        if (w.selective && has_recall) {
            prompt = M(n, J);
            CU(cudaMemcpyAsync(prompt.p, mix.p, mix.size() * 4, cudaMemcpyDeviceToDevice));
        }
        if (has_recall) {
            M qr = mm(hidden, w.qr, false, true), gr = mm(hidden, w.gr, false, true);
            M rho = mm(hidden, w.rho, false, true);
            norm<<<n * A, B>>>(qr.p, w.gqr.p);
            Attention r{qr.p, gate.p, gr.p, w.br.p, w.sr.p, w.sbr.p, w.bgr.p, mix.p};
            attend<<<n, 256>>>({keys.p, values.p, keep.p}, r, limit, committed, nullptr, 0, plan.p, rho.p,
                               w.brho.p);
        }
        if (w.selective)
            require(demand.size() == n, "selective reader requires base logits");
        if (local_enabled() || w.selective)
            complete<<<n, 256>>>(mix.p, mix.p, q.p, local.keys.p, local.values.p, local_live.p, w.bl.p,
                                  w.lambda.p, profile.local_scale, gate.p, nullptr,
                                  {w.selective ? prompt.p : nullptr, plan.p, nullptr, w.fact(),
                                   demand.p, w.threshold, w.power, probability.p});
        // Freeze coherence before adding the independent B0 correction.
        if (zero.keys.p && w.rho_0_cap) {
            M q0 = mm(hidden,w.q0,false,true), h0 = mm(hidden,w.wg0,false,true);
            M trust = mm(hidden,w.rho0,false,true);
            norm<<<n*A,B>>>(q0.p,w.gq0.p);
            Attention z{q0.p,gate.p,h0.p,nullptr,w.sink0.p,w.sb0.p,w.bg0.p,mix.p};
            attend<<<n,256>>>({zero.keys.p,zero.values.p,nullptr},z,zero.keys.r,0,nullptr,0,nullptr,
                               trust.p,w.brho0.p,w.rho_0_cap,boundary-1-committed);
        }
        return mix;
    }
    M query(const M &hidden, const M &gate, const int *parents = nullptr) const {
        M delta = mm(read_mix(hidden, gate, parents), w.out, false, true);
        scale_delta<<<blocks(delta.size()), 256>>>(delta.p, gate.p, delta.size(), delta.c);
        return delta;
    }
    // Calibration reuses these two steps, projecting a bounded row window
    // at a time. v3.1 scales the mix before applying the folded head.
    M projection_input(const M &hidden, const M &gate, const int *parents = nullptr,
                       M demand = {}, M probability = {}) const {
        if (!w.multi)
            return query(hidden, gate, parents);
        M mix = read_mix(hidden, gate, parents, {}, demand, probability);
        scale_delta<<<blocks(mix.size()), 256>>>(mix.p, gate.p, mix.size(), J);
        return mix;
    }
    M project_logits(const M &input, const M &lm_head, int first, int n) const {
        prepare(lm_head);
        return mm(input.view(n, input.c, size_t(first) * input.c), w.multi ? corr : lm_head, false, true);
    }

    // z already contains the unmodified backbone logits. Never touch closed
    // rows (including signed zeros) or special columns, even on a mixed batch.
    int apply(M z, const M &hidden, const M &lm_head, const int *parents = nullptr) const {
        require(z.r == pending && z.r == hidden.r && z.c == lm_head.r && hidden.c == lm_head.c,
                "invalid logits shape");
        if (!profile.alpha)
            return 0;
        M pre, demand;
        Demand first;
        if (w.selective) {
            pre = M(z.r, 16);
            demand = M(z.r, 1);
            demand_hidden<<<z.r, 256>>>(hidden.p, w.demand.p, pre.p, hidden.c);
            first = {w.fact(), pre.p, demand.p, w.threshold};
        }
        prepare(lm_head);
#if CUDART_VERSION >= 12040
        if (w.multi && z.r == 1) {
            int driver;
            CU(cudaDriverGetVersion(&driver));
            if (driver >= 12040) {
                if (!graph)
                    graph = std::make_shared<Conditional>(corr);
                auto &g = *graph;
                Device<Top2> picks(shards);
                Device<int> active(1);
                CU(cudaMemsetAsync(active.p, 0, sizeof(int)));
                top2<<<dim3(1, shards), 256>>>(z.p, z.c, picks.p);
                margin_count<<<1, 1>>>(picks.p, 1, shards, special, profile, g.gate.p, active.p, plan.p, first);
                if (w.selective && !active.cpu()[0])
                    return 0;
                read_mix(hidden, g.gate, parents, g.mix, demand);
                scale_delta<<<2, 256>>>(g.mix.p, g.gate.p, J, J);
                CU(cudaGraphLaunch(g.exec, 0));
                add_logits<<<blocks(z.c), 256>>>(z.p, g.dz.p, g.gate.p, z.c, z.c, special);
                return active.cpu()[0];
            }
        }
#endif
        M gate(z.r, 1);
        int count = open(z, shards, special, profile, gate, plan.p, first);
        if (count) {
            M dz = project_logits(projection_input(hidden, gate, parents, demand), lm_head, 0, z.r);
            add_logits<<<blocks(z.size()), 256>>>(z.p, dz.p, gate.p, z.size(), z.c, special);
        }
        return count;
    }
    // Topological slots are strictly increasing, so compacting left cannot
    // clobber an unread ancestor. A zero count rolls back every candidate.
    void commit(int accepted, const std::vector<int> &slots = {}) {
        require(accepted >= 0 && accepted <= pending && (slots.empty() || int(slots.size()) == accepted),
                "invalid accepted count");
        for (int i = 0; i < int(slots.size()); ++i) {
            int slot = slots[i];
            require(slot >= i && slot < pending && (!i || slot > slots[i - 1]), "invalid tree path");
        }
        for (int i = 0; i < int(slots.size()); ++i) {
            int slot = slots[i];
            if (!profile.alpha || (frozen() && !capture) || slot == i)
                continue;
            int dst = committed + i, src = committed + slot;
            for (float *a : {keys.p, values.p})
                CU(cudaMemcpyAsync(a + size_t(dst) * J, a + size_t(src) * J, J * 4, cudaMemcpyDeviceToDevice));
            CU(cudaMemcpyAsync(keep.p + dst, keep.p + src, 1, cudaMemcpyDeviceToDevice));
        }
        committed += accepted;
        if (profile.alpha && !frozen())
            written = bank_materialized_tokens = committed;
        local = {};
        local_live = {};
        pending = 0;
        set_plan({});
    }
};
} // namespace rt
} // namespace epca
