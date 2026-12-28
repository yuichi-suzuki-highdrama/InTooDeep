#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <math_constants.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

// Standalone EPCA v5 (L37 + L41 Sparse MLA Positionless Virtual Memory KV) +
// Philox Shared-Gumbel Speculative Coupling definitions for InTooDeep.
// Binary-identical to the native TP8 runtime contract ("epca-vmem-v50-f32-le-row-major").
namespace hy {
using B = __nv_bfloat16;
inline constexpr int TP = 8;
inline constexpr int LAYERS = 42;
inline constexpr int H = 3072;
inline constexpr int VOCAB = 120832;
inline constexpr int KV_LORA = 512;
inline constexpr int QK_ROPE = 64;
inline constexpr int KV = KV_LORA + QK_ROPE;
inline constexpr int SPARSE_HEADS = 32;
inline constexpr float EPS = 1e-5f;

inline void check_cuda(cudaError_t e, const char *what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
#ifndef CU
#define CU(x) ::hy::check_cuda((x), #x)
#endif

__device__ inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ inline float warp_sum(float v) {
    for (int i = 16; i; i >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, i);
    return v;
}
__device__ __forceinline__ float sum256(float v, float *r) {
    int t = threadIdx.x;
    v = warp_sum(v);
    if (!(t & 31))
        r[t / 32] = v;
    __syncthreads();
    v = warp_sum((t & 31) < 8 ? r[t & 31] : 0.f);
    __syncthreads();
    return v;
}
__device__ inline float sum256(float v) {
    __shared__ float r[8];
    return sum256(v, r);
}
} // namespace hy

namespace hy::vmem_format {
namespace fs = std::filesystem;

inline constexpr char FormatName[] = "epca-vmem-v50-f32-le-row-major";
inline constexpr uint32_t BankMagic = 0x354D4D56u;       // "VMM5"
inline constexpr uint32_t WeightsMagic = 0x35574D56u;    // "VMW5"
inline constexpr uint32_t ExtractInMagic = 0x35494D56u;  // "VMI5"
inline constexpr uint32_t ExtractOutMagic = 0x354F4D56u; // "VMO5"
inline constexpr uint32_t FormatVersion = 1u;

inline constexpr int Sites = 2;          // 0 = L37, 1 = L41 (and dfly.3 / dfly.4)
inline constexpr int GlobalHeads = 32;   // SPARSE_HEADS = 32 (4 per TP8 rank)
inline constexpr int LocalHeads = 4;     // GlobalHeads / TP
inline constexpr int LatentDim = 512;    // KV_LORA = 512
inline constexpr int AqStride = 576;     // KV = 512 content + 64 RoPE
inline constexpr int CueDim = 128;       // semantic retrieval embedding dim
inline constexpr int SummaryDim = 12288; // 4 * H = [mean64(L11,L21,L31), last_h]
inline constexpr int DflyAdapterRank = 16;
inline constexpr int MaxWorkingSet = 16;
inline constexpr int MaxCapsules = 65536;

static_assert(GlobalHeads == SPARSE_HEADS && LocalHeads * TP == GlobalHeads &&
              LatentDim == KV_LORA && AqStride == KV && SummaryDim == 4 * H &&
              std::endian::native == std::endian::little);

enum CapsuleKind : uint8_t {
    KindOnePulseCarry = 0,     // Step B0: native differential K = c+, V = c+ - c-
    KindFactRelation = 1,      // Wild Card 1: counterfactual multi-token fact/relation (Silent Memory Write)
    KindProceduralSkill = 2,   // Wild Card 2: answer-free reasoning strategy frame (<think> shortener)
    KindCreativePrimitive = 3, // Wild Card 3: L37 2-hop anti-cliche lateral concept primitive
    KindSchemaLock = 4,        // Wild Card 3: L41 + dfly.4 strict API / schema / citation compiler lock
    KindReflectionPulse = 5    // Wild Card 3: 3-lock boundary-aligned epistemic self-check pulse
};

enum LayerBits : uint8_t {
    LayerL37 = 1u << 0,
    LayerL41 = 1u << 1,
    LayerDfly3 = 1u << 2,
    LayerDfly4 = 1u << 3,
    LayerAllTarget = LayerL37 | LayerL41,
    LayerAll = LayerL37 | LayerL41 | LayerDfly3 | LayerDfly4
};

enum DomainFlags : uint16_t {
    DomainFact = 1u << 0,
    DomainMathLogic = 1u << 1,
    DomainCodeSchema = 1u << 2,
    DomainMotionVisual = 1u << 3,
    DomainLegalBrief = 1u << 4,
    DomainGeneral = 1u << 5
};

enum BankFlags : uint32_t {
    BankHasSeparateL41 = 1u << 0,
    BankHasDflyAdapter = 1u << 1,
    BankHasRetriever = 1u << 2,
    BankHasRiskHead = 1u << 3
};

struct VmemBankHeader {
    uint32_t magic = BankMagic;
    uint32_t version = FormatVersion;
    uint32_t count = 0;
    uint32_t flags = 0;
    uint32_t max_working_m = 8;
    float default_eta = 1.0f;
    float default_beta_lateral = 0.75f;
    float default_mmr_lambda = 0.35f;
    float default_mmr_hop2 = 0.30f;
    float reflect_threshold = 0.72f;
    uint32_t reserved[6]{};
};
static_assert(sizeof(VmemBankHeader) == 64);

struct VmemCapsuleDisk {
    int32_t id = 0;
    uint8_t kind = KindOnePulseCarry;
    uint8_t layer_mask = LayerAllTarget;
    uint16_t domain_flags = DomainGeneral;
    uint16_t cluster_id = 0;
    uint16_t compat_mask = 0;
    int32_t parent_id = -1;
    float log_prior = 0.0f;
    float utility_score = 0.0f;
    float surface_norm = 0.0f;
    int32_t trigger_tokens[4]{-1, -1, -1, -1};
    int32_t hop_partners[4]{-1, -1, -1, -1};
    uint32_t pad0 = 0;
    float cue_emb[CueDim]{};
    uint16_t k37[LatentDim]{};
    uint16_t v37[LatentDim]{};
    uint16_t k41[LatentDim]{};
    uint16_t v41[LatentDim]{};
};
static_assert(sizeof(VmemCapsuleDisk) == 4672 && sizeof(VmemCapsuleDisk) % 64 == 0);

struct VmemWeightsDisk {
    uint32_t magic = WeightsMagic;
    uint32_t version = FormatVersion;
    uint32_t flags = 0;
    uint32_t reserved = 0;
    float beta[Sites][GlobalHeads]{};
    float sink_bias[Sites][GlobalHeads]{};
    float head_gain[Sites][GlobalHeads]{};
    float rho_clip[Sites][GlobalHeads]{};
    float dfly_beta[Sites][GlobalHeads]{};
    float dfly_sink_bias[Sites][GlobalHeads]{};
    float dfly_head_gain[Sites][GlobalHeads]{};
    float dfly_rho_clip[Sites][GlobalHeads]{};
    float dfly_ak[Sites][LatentDim * DflyAdapterRank]{};
    float dfly_bk[Sites][DflyAdapterRank * LatentDim]{};
    float dfly_av[Sites][LatentDim * DflyAdapterRank]{};
    float dfly_bv[Sites][DflyAdapterRank * LatentDim]{};
    float w_ret[CueDim * SummaryDim]{};
    float b_ret[CueDim]{};
    float w_risk[H]{};
    float b_risk = -2.0f;
    float w_creative_mode[CueDim]{};
    float b_creative_mode = -1.0f;
    float pad_end[2]{};

    void init_defaults() {
        magic = WeightsMagic;
        version = FormatVersion;
        flags = 0;
        reserved = 0;
        for (int s = 0; s < Sites; ++s) {
            for (int h = 0; h < GlobalHeads; ++h) {
                beta[s][h] = 1.0f;
                sink_bias[s][h] = 0.0f;
                head_gain[s][h] = 1.0f;
                rho_clip[s][h] = 0.0625f;
                dfly_beta[s][h] = 1.0f;
                dfly_sink_bias[s][h] = 0.5f;
                dfly_head_gain[s][h] = 0.75f;
                dfly_rho_clip[s][h] = 0.046875f;
            }
        }
        std::memset(dfly_ak, 0, sizeof(dfly_ak));
        std::memset(dfly_bk, 0, sizeof(dfly_bk));
        std::memset(dfly_av, 0, sizeof(dfly_av));
        std::memset(dfly_bv, 0, sizeof(dfly_bv));
        std::memset(w_ret, 0, sizeof(w_ret));
        std::memset(b_ret, 0, sizeof(b_ret));
        std::memset(w_risk, 0, sizeof(w_risk));
        b_risk = -2.0f;
        std::memset(w_creative_mode, 0, sizeof(w_creative_mode));
        b_creative_mode = -1.0f;
        pad_end[0] = pad_end[1] = 0.0f;
    }
};
static_assert(sizeof(VmemWeightsDisk) == 6568992 && sizeof(VmemWeightsDisk) % 32 == 0);

enum ExtractFlags : uint32_t {
    ExtractWantDfly = 1u << 0
};

struct VmemExtractFileHeader {
    uint32_t magic = 0;
    uint32_t version = FormatVersion;
    uint32_t records = 0;
    uint32_t flags = 0;
};
static_assert(sizeof(VmemExtractFileHeader) == 16);

struct VmemExtractRecordMeta {
    int32_t record_id = 0;
    int32_t kind = 0;
    int32_t label_token = -1;
    int32_t rival_token = -1;
    int32_t probe_offset = -1;
    uint32_t flags = 0;
};
static_assert(sizeof(VmemExtractRecordMeta) == 24);

struct VmemExtractOutRecord {
    VmemExtractRecordMeta meta{};
    float label_logit = 0.0f;
    float rival_logit = 0.0f;
    uint16_t psi[SummaryDim]{};
    uint16_t last_h[H]{};
    float c37[LatentDim]{};
    float c41[LatentDim]{};
    float aq37[GlobalHeads * LatentDim]{};
    float aq41[GlobalHeads * LatentDim]{};
    float lat37[GlobalHeads * LatentDim]{};
    float lat41[GlobalHeads * LatentDim]{};
    float dfly_aq37[GlobalHeads * LatentDim]{};
    float dfly_aq41[GlobalHeads * LatentDim]{};
};
static_assert(sizeof(VmemExtractOutRecord) == 428064);

inline uint16_t f32_to_bf16_bits(float x) {
    return __bfloat16_as_ushort(B(x));
}
inline float bf16_bits_to_f32(uint16_t bits) {
    return float(*reinterpret_cast<const B *>(&bits));
}

__host__ __device__ inline int deranged_capsule_id(int id, int count, int salt = 0) {
    if (count <= 1)
        return 0;
    unsigned step = 1u + (unsigned(2654435761u * unsigned(salt + 1)) % unsigned(count - 1));
    int out = int((unsigned(id) + step) % unsigned(count));
    return out == id ? (id + 1) % count : out;
}

inline void save_vmem_dir(const fs::path &dir, const VmemBankHeader &hdr,
                          const std::vector<VmemCapsuleDisk> &capsules,
                          const VmemWeightsDisk &weights) {
    if (capsules.size() != hdr.count || hdr.count == 0 || hdr.count > MaxCapsules)
        throw std::runtime_error("invalid VMEM capsule count");
    fs::create_directories(dir);
    {
        std::ofstream f(dir / "capsules.bin", std::ios::binary | std::ios::trunc);
        if (!f.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr)) ||
            !f.write(reinterpret_cast<const char *>(capsules.data()),
                     std::streamsize(capsules.size() * sizeof(VmemCapsuleDisk))))
            throw std::runtime_error("failed writing capsules.bin");
    }
    {
        std::ofstream f(dir / "weights.bin", std::ios::binary | std::ios::trunc);
        if (!f.write(reinterpret_cast<const char *>(&weights), sizeof(weights)))
            throw std::runtime_error("failed writing weights.bin");
    }
    {
        std::ofstream f(dir / "manifest.json", std::ios::binary | std::ios::trunc);
        f << "{\"format\":\"" << FormatName << "\",\"version\":" << hdr.version
          << ",\"capsule_count\":" << hdr.count << ",\"max_working_m\":" << hdr.max_working_m
          << ",\"flags\":" << hdr.flags << "}\n";
        if (!f)
            throw std::runtime_error("failed writing manifest.json");
    }
}

inline void load_vmem_dir(const fs::path &dir, VmemBankHeader &hdr,
                          std::vector<VmemCapsuleDisk> &capsules,
                          VmemWeightsDisk &weights) {
    {
        std::ifstream f(dir / "capsules.bin", std::ios::binary);
        if (!f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr)) ||
            hdr.magic != BankMagic || hdr.version != FormatVersion ||
            hdr.count == 0 || hdr.count > MaxCapsules)
            throw std::runtime_error("invalid or missing VMEM capsules.bin in " + dir.string());
        capsules.resize(hdr.count);
        if (!f.read(reinterpret_cast<char *>(capsules.data()),
                    std::streamsize(capsules.size() * sizeof(VmemCapsuleDisk))))
            throw std::runtime_error("truncated VMEM capsules.bin in " + dir.string());
    }
    {
        std::ifstream f(dir / "weights.bin", std::ios::binary);
        if (!f.read(reinterpret_cast<char *>(&weights), sizeof(weights)) ||
            weights.magic != WeightsMagic || weights.version != FormatVersion)
            throw std::runtime_error("invalid or missing VMEM weights.bin in " + dir.string());
    }
}
} // namespace hy::vmem_format

namespace hy::vmem {
using namespace vmem_format;

struct WorkingBank {
    float beta[LocalHeads], sink[LocalHeads], gain[LocalHeads], rho[LocalHeads];
    float prior[MaxWorkingSet];
    B k[MaxWorkingSet][LatentDim], v[MaxWorkingSet][LatentDim];
};
struct DeviceState {
    unsigned active_mask, row_mask;
    int count[4];
    float alpha, eta;
    WorkingBank bank[4];
};

// CUDA Graph-safe Positionless Virtual Memory KV readout for Sparse MLA (L37/L41 + dfly.3/4).
// RoPE component k_R is identically zero (scores only the 512-dim content slice of aq[576]),
// eliminating positional decay across multi-thousand-token <think> traces while leaving
// the 64K Prefix KV Cache 100% untouched. Independent Null-Sink Softmax + relative L2 clip
// guarantee zero base-attention dilution and closed-world non-regression.
static __global__ void virtual_mla_read(const DeviceState *d_state, const float *aq, float *latent,
                                        int m, int site, bool drafting) {
    int r = blockIdx.x / LocalHeads, h = blockIdx.x % LocalHeads;
    int b = site + (drafting ? Sites : 0);
    if (r >= m || !(d_state->active_mask & (1u << b)) || !((d_state->row_mask >> r) & 1u))
        return;
    int n = d_state->count[b];
    if (n <= 0 || n > MaxWorkingSet || !(d_state->alpha > 0.f))
        return;
    const auto &w = d_state->bank[b];
    const float *q = aq + (r * LocalHeads + h) * AqStride;
    float *lat = latent + (r * LocalHeads + h) * LatentDim;
    int t = threadIdx.x, lane = t % 32;
    __shared__ float a[MaxWorkingSet], use;
    for (int j = t / 32; j < n; j += 8) {
        float score = 0;
        for (int d = lane; d < LatentDim; d += 32)
            score = fmaf(q[d], float(w.k[j][d]), score);
        score = warp_sum(score);
        if (!lane)
            a[j] = w.beta[h] * (score / 16.f) + d_state->eta * w.prior[j];
    }
    __syncthreads();
    if (!t) {
        float mx = a[0], z = 0;
        for (int j = 1; j < n; ++j)
            mx = fmaxf(mx, a[j]);
        for (int j = 0; j < n; ++j) {
            a[j] = expf(a[j] - mx);
            z += a[j];
        }
        for (int j = 0; j < n; ++j)
            a[j] /= z;
        use = sigmoid(mx + logf(z) - w.sink[h]);
    }
    __syncthreads();
    float x = 0, y = 0;
    for (int j = 0; j < n; ++j) {
        x = fmaf(a[j], float(w.v[j][t]), x);
        y = fmaf(a[j], float(w.v[j][t + 256]), y);
    }
    float u = lat[t], v = lat[t + 256];
    float nl = sqrtf(sum256(u * u + v * v));
    float nv = sqrtf(sum256(x * x + y * y));
    float scale = d_state->alpha * w.gain[h] * use * fminf(1.f, w.rho[h] * nl / (nv + 1.e-6f));
    lat[t] = fmaf(scale, x, u);
    lat[t + 256] = fmaf(scale, y, v);
}
} // namespace hy::vmem

// Zero-Entropy Speculative Coupling via Shared Philox2x32-10 Gumbel-Max.
// Under unfiltered temperature sampling (T > 0, top_p = 1.0), evaluating draft and
// target logits against the identical (seed, logical_position, 2*(token+1)) Gumbel
// realization strictly preserves the exact target marginal softmax(z_target / T)
// while maximizing speculative acceptance probability P(tok_draft == tok_target).
namespace hy::gumbel_race {
struct alignas(16) Race {
    double score;
    float logit;
    int id;
};
__device__ inline Race perturb(float x, unsigned long long seed, int pos, int token, double temperature) {
    if (!isfinite(x))
        return {-CUDART_INF, -CUDART_INF_F, -1};
    curandStatePhilox4_32_10_t rng;
    // Philox double consumes two 32-bit words; never overlap token streams.
    curand_init(seed, static_cast<unsigned long long>(pos), 2ULL * (token + 1), &rng);
    const double u = fmin(curand_uniform_double(&rng), 1.0 - 0x1.0p-53);
    return {double(x) - temperature * log(-log(u)), x, token};
}
} // namespace hy::gumbel_race
