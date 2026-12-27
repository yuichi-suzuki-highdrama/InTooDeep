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
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace epca {
constexpr int A = 8, B = 64, J = A * B, K = 256, Buckets = 8, Nonlocal = 4;
constexpr float Eps = 1e-5f, Daily = 1.f, Boost = 3.333333f, Folded = .15f;
static_assert(sizeof(size_t) == 8 && std::endian::native == std::endian::little);

inline void require(bool ok, const std::string &why) {
    if (!ok)
        throw std::runtime_error(why);
}
inline void cuda_check(cudaError_t e, const char *what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
#define CU(x) ::epca::cuda_check((x), #x)
#define BL(x) ::epca::require((x) == 0, #x)
#define EACH(i, n) for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += blockDim.x * gridDim.x)
inline int blocks(int n) {
    return 1 + (n - 1) / 256;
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
    int size() const { return r * c; }
    M(int rows, int cols) : r(rows), c(cols) {
        require(r > 0 && c > 0 && int64_t(r) * c <= INT_MAX, "matrix shape");
        static_cast<Device<float> &>(*this) = Device<float>(size());
    }
    M(int rows, int cols, const std::vector<float> &v) : M(rows, cols) {
        require(v.size() == count, "matrix payload");
        CU(cudaMemcpy(p, v.data(), count * sizeof(float), cudaMemcpyHostToDevice));
    }
    M view(int rows, int cols, int off = 0) const {
        require(rows > 0 && cols > 0 && off >= 0 && int64_t(rows) * cols + off <= size(), "matrix slice");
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

namespace rt {
// src is the untouched layer input [tokens,4,H]. Accumulate in FP32 even
// when the four stored streams are BF16. Never alias the residual output.
template <class T> static __global__ void mean4(const T *src, float *out, int hidden) {
    int r = blockIdx.x;
    src += size_t(r) * 4 * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        out[r * hidden + i] = .25f * (float(src[i]) + float(src[i + hidden]) + float(src[i + 2 * hidden]) +
                                      float(src[i + 3 * hidden]));
}

struct Profile {
    float alpha = Daily, tau_margin = 2.40f, delta_margin = 1.f;
    bool shuffle = false, prompt_bank = true;
    void validate() const {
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
    int begin = int(int64_t(vocab) * s / gridDim.y), end = int(int64_t(vocab) * (s + 1) / gridDim.y);
    Pick none{-CUDART_INF_F, INT_MAX};
    Top2 pair{none, none};
    for (int j = begin + l; j < end; j += 256)
        pair.add({logits[size_t(t) * vocab + j], j});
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
        picks[t * gridDim.y + s] = pair;
}

static __global__ void reduce_gate(const Top2 *picks, int n, int shards, int special, Profile profile,
                                   float *gate, int *active) {
    EACH(t, n) {
        Pick none{-CUDART_INF_F, INT_MAX};
        Top2 p{none, none};
        for (int s = 0; s < shards; ++s) {
            auto x = picks[t * shards + s];
            p.add(x.first);
            p.add(x.second);
        }
        gate[t] = margin_gate(p.first.value - p.second.value, p.first.id, special, profile);
        if (gate[t])
            atomicAdd(active, 1);
    }
}

inline int open(const M &z, int shards, int special, Profile cfg, M gate) {
    cfg.validate();
    require(valid_shards(shards) && z.c > 1 && special > 0 && special <= z.c && gate.size() == z.r,
            "invalid gate shape");
    Device<Top2> picks(z.r * shards);
    Device<int> active(1);
    CU(cudaMemsetAsync(active.p, 0, sizeof(int)));
    top2<<<dim3(z.r, shards), 256>>>(z.p, z.c, picks.p);
    reduce_gate<<<blocks(z.r), 256>>>(picks.p, z.r, shards, special, cfg, gate.p, active.p);
    return active.cpu()[0];
}

static __global__ void scale_delta(float *dh, const float *gate, int n, int hidden) {
    EACH(i, n) dh[i] = gate[i / hidden] ? gate[i / hidden] * dh[i] : 0.f;
}
static __global__ void add_logits(float *base, const float *delta, const float *gate, int n, int vocab,
                                  int special) {
    EACH(i, n) if (gate[i / vocab] && i % vocab < special) base[i] += delta[i];
}

struct Weights {
    M f[2], wk[2], uk, bk, wq, gq, gk, bias, sink, sb, v1, v2, wg, bg, out;
    std::array<std::pair<const char *, M *>, EPCA_TENSOR_COUNT> tensors() {
        return {{{"F0", &f[0]},
                 {"W_K0", &wk[0]},
                 {"F1", &f[1]},
                 {"W_K1", &wk[1]},
                 {"U_K", &uk},
                 {"b_K", &bk},
                 {"W_Q", &wq},
                 {"gamma_Q", &gq},
                 {"gamma_K", &gk},
                 {"dist_bias", &bias},
                 {"sink_key", &sink},
                 {"sink_bias", &sb},
                 {"W_V1", &v1},
                 {"W_V2", &v2},
                 {"W_g", &wg},
                 {"b_g", &bg},
                 {"W_out", &out}}};
    }
};

static __global__ void norm(float *x, const float *gamma, const float *bias = nullptr) {
    int i = blockIdx.x * B + threadIdx.x, j = i % J;
    float v = x[i] + (bias ? bias[j] : 0.f);
    __shared__ float sums[2];
    float ss = warp_sum(v * v);
    if (!(threadIdx.x & 31))
        sums[threadIdx.x / 32] = ss;
    __syncthreads();
    x[i] = v * rsqrtf((sums[0] + sums[1]) / B + Eps) * gamma[j];
}
static __global__ void activate(float *v, int n) {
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
static __global__ void attend(View bank, Attention f, int limit, int start, const int *parents) {
    int r = blockIdx.x, a = threadIdx.x / 32, l = threadIdx.x % 32;
    int j = a * B + l, i = r * J + j, idx = r * A + a;
    if (!f.gate[r]) {
        f.mix[i] = f.mix[i + 32] = 0.f;
        return;
    }
    float u = f.q[i], v = f.q[i + 32];
    float peak = warp_sum(u * f.sink[j] + v * f.sink[j + 32]) * .125f + f.sb[a];
    float den = 1.f, x = 0.f, y = 0.f;
    int row = start + r, dist = 0;
    while (row >= 0) {
        if (row < limit && (a >= Nonlocal || dist >= 2) && bank.keep[row]) {
            int k = row * J + j;
            float z = warp_sum(u * bank.keys[k] + v * bank.keys[k + 32]) * .125f +
                      f.bias[a * Buckets + bucket(dist)];
            float next = fmaxf(peak, z), old = expf(peak - next), p = expf(z - next);
            den = den * old + p;
            x = x * old + p * bank.values[k];
            y = y * old + p * bank.values[k + 32];
            peak = next;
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
    f.mix[i] = scale * x;
    f.mix[i + 32] = scale * y;
}

struct Projection {
    M values, keys;
};

struct Snapshot {
    uint64_t identity = 0;
    // Without a caller-provided immutable model key, a snapshot only
    // belongs to the originating runtime. Do not keep device memory alive.
    std::weak_ptr<Byte> origin;
    int cache_class = 0;
    std::vector<int> ids;
    std::vector<float> keys, values;
    std::vector<Byte> keep;
};

// A Runtime is request-local. Snapshot keys must incorporate the immutable
// model, LUT, weights and table identity supplied by the caller.
struct Runtime {
    Weights w;
    Profile profile;
    uint64_t identity;
    M keys, values;
    Device<Byte> keep;
    int capacity, shards, special;
    int committed = 0, written = 0, pending = 0;
    bool decoding = false;

    Runtime(Weights weights, int context, int special_base, int partitions = 1, uint64_t id = 0)
        : w(std::move(weights)), identity(id), keys(context, J), values(context, J), keep(context),
          capacity(context), shards(partitions), special(special_base) {
        require(valid_shards(shards) && special > 0, "invalid runtime settings");
    }
    void begin(Profile cfg = {}) {
        cfg.validate();
        profile = cfg;
        committed = written = pending = 0;
        decoding = false;
    }
    void enter_decode() {
        require(!pending, "uncommitted prompt");
        decoding = true;
    }
    bool frozen() const { return decoding && profile.prompt_bank; }
    // Prefix only, never save generated positions skipped during decoding.
    Snapshot snapshot(const std::vector<int> &ids) const {
        require(ids.size() >= size_t(written) && !pending, "incomplete prefix");
        Snapshot s;
        s.identity = identity;
        s.origin = keep.owner;
        s.cache_class = profile.cache_class();
        if (!written || !profile.alpha)
            return s;
        s.ids.assign(ids.begin(), ids.begin() + written);
        s.keys = keys.view(written, J).cpu();
        s.values = values.view(written, J).cpu();
        s.keep.resize(written);
        CU(cudaMemcpy(s.keep.data(), keep.p, written, cudaMemcpyDeviceToHost));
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
        return committed = written = int(n);
    }

    // Stage a contiguous chunk or speculative candidates. Project all donor
    // shards before adding the semantic tap, normalizing keys or applying SiLU.
    void stage(int n, const M &tap, const Projection &p, const Byte *live) {
        require(!pending && n > 0 && n <= capacity - committed, "bank capacity or pending step");
        if (!profile.alpha || frozen()) {
            pending = n;
            return;
        }
        require(tap.r == n && p.keys.r == n && p.keys.c == J && p.values.r == n && p.values.c == J && live,
                "invalid bank inputs");
        int offset = committed * J;
        M k = keys.view(n, J, offset), v = values.view(n, J, offset);
        CU(cudaMemcpyAsync(keep.p + committed, live, n, cudaMemcpyDeviceToDevice));
        CU(cudaMemcpyAsync(k.p, p.keys.p, size_t(n) * J * 4, cudaMemcpyDeviceToDevice));
        CU(cudaMemcpyAsync(v.p, p.values.p, size_t(n) * J * 4, cudaMemcpyDeviceToDevice));
        mm(tap, w.uk, false, true, 1, k, 1);
        norm<<<n * A, B>>>(k.p, w.gk.p, w.bk.p);
        M act = mm(v, w.v1, false, true);
        activate<<<blocks(act.size()), 256>>>(act.p, act.size());
        mm(act, w.v2, false, true, 1, v, 1);
        pending = n;
    }

    M query(const M &hidden, const M &gate, const int *parents = nullptr) const {
        int n = hidden.r;
        require(n == pending && gate.size() == n, "invalid query shape");
        if (!profile.alpha)
            return M(n, hidden.c).zero();
        M q = mm(hidden, w.wq, false, true), head = mm(hidden, w.wg, false, true), mix(n, J);
        norm<<<n * A, B>>>(q.p, w.gq.p);
        Attention f{q.p, gate.p, head.p, w.bias.p, w.sink.p, w.sb.p, w.bg.p, mix.p};
        attend<<<n, 256>>>({keys.p, values.p, keep.p}, f, frozen() ? written : committed + n, committed,
                           parents);
        M delta = mm(mix, w.out, false, true);
        scale_delta<<<blocks(delta.size()), 256>>>(delta.p, gate.p, delta.size(), delta.c);
        return delta;
    }

    // z already contains the unmodified backbone logits. Never touch closed
    // rows (including signed zeros) or special columns, even on a mixed batch.
    int apply(M z, const M &hidden, const M &lm_head, const int *parents = nullptr) const {
        require(z.r == hidden.r && z.c == lm_head.r && hidden.c == lm_head.c, "invalid logits shape");
        if (!profile.alpha)
            return 0;
        M gate(z.r, 1);
        int count = open(z, shards, special, profile, gate);
        if (count) {
            M dz = mm(query(hidden, gate, parents), lm_head, false, true);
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
            if (!profile.alpha || frozen() || slot == i)
                continue;
            int dst = committed + i, src = committed + slot;
            for (float *a : {keys.p, values.p})
                CU(cudaMemcpyAsync(a + dst * J, a + src * J, J * 4, cudaMemcpyDeviceToDevice));
            CU(cudaMemcpyAsync(keep.p + dst, keep.p + src, 1, cudaMemcpyDeviceToDevice));
        }
        committed += accepted;
        if (profile.alpha && !frozen())
            written = committed;
        pending = 0;
    }
};
} // namespace rt
} // namespace epca
