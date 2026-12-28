// InTooDeep wire formats. All integers and IEEE floats are little
// endian. No native pointers, compiler-specific bitfields or implicit strides.
#ifndef EPCA_FORMAT_H
#define EPCA_FORMAT_H
#include <stdint.h>
#include <stddef.h>

#define EPCA_TARGET_BASE 92620u
#define EPCA_DONOR_BASE 99092u
#define EPCA_HEADER_BYTES 4096u
#define EPCA_COMPLETE_UTF8 1u
#define EPCA_BARRIER 2u
#define EPCA_TENSOR_COUNT 17u
#define EPCA_TENSORS_P 19u
#define EPCA_TENSORS_PR 28u
#define EPCA_FORMAT_V32 "epca-ecphoric-v32-f32-le-row-major"
#define EPCA_FORMAT_V33 "epca-selective-v33-f32-le-row-major"
#define EPCA_FORMAT_V40 "epca-prospective-v40-f32-le-row-major"
#define EPCA_CUE_META "EPCAMET1"
#define EPCA_CUE_SHARD "EPCASHD1"
#define EPCA_CUE_INVENTORY "EPCACUE1"
#define EPCA_CUE_RUNTIME "EPCART40"
#define EPCA_PROSPECTIVE_TENSORS 13u
#define EPCA_GATE_TENSORS 6u
#define EPCA_TENSORS_PRL 33u
#define EPCA_TENSORS_PRL_ORDER 34u
#define EPCA_PROMPT_BANK 1u

// target_to_donor_lut.bin is a raw array, indexed by target token ID. Up to
// four canonical donor IDs in chronological order, three bytes per ID.
typedef struct SubwordEntry {
    uint8_t count, flags, reserved[2], ids[12];
} SubwordEntry;

// EPCAANC1, followed by count pairs of *raw* unembedding row IDs. Readers
// also accept HY41ANC1 (which can carry a hash recipe after the pairs).
typedef struct AnchorHeader {
    char magic[8];
    uint32_t count;
} AnchorHeader;
typedef struct AnchorPair {
    uint32_t target, donor;
} AnchorPair;

// EPCAEGM1: one file, two sites. At each site the 24 heads are ordered by
// n-gram order (2,3,4), then head (0..7). The rows of each head are contiguous.
// Two byte planes per site: [sum(prime),width] E4M3FN and
// [sum(prime),width/group_size] UE8M0. All offsets are absolute byte offsets.
typedef struct EgmHeader {
    char magic[8];
    uint32_t version, header_bytes, sites, heads, width, group_size;
    uint32_t donor_base, pad_id, layer_ids[2];
    uint64_t multiplier[2][4];
    uint32_t prime[2][24];
    uint64_t data_offset[2], scale_offset[2];
    uint8_t reserved[EPCA_HEADER_BYTES - 336];
} EgmHeader;

// EPCAMAT1: frozen lm_head, q, k or W_KV. Dtype 1=F32, 2=BF16,
// 3=F16, 4=E4M3FN. Only type 4 has a trailing UE8M0 plane, one byte
// per block, in row-major block order.
typedef struct MatrixHeader {
    char magic[8];
    uint32_t dtype, rows, cols, block_rows, block_cols, reserved;
} MatrixHeader;

// EPCASEQ3 (version 3) uses the same 56-byte header. tap_layer is tap 0,
// reserved holds tap 1 (low 16 bits) and tap 2 (high 16 bits). Three
// consecutive raw tap planes precede the final plane in every document.
// EPCASEQ1: SequenceHeader followed by documents to EOF. A document starts
// with two uint32s (length L, prompt length P, zero P = full causal bank),
// L uint32 IDs, L-1 float CE weights and two [L-1,hidden] F32 planes,
// tap then final. Predictor t has label token[t+1], never across documents.
typedef struct SequenceHeader {
    char magic[8];
    uint32_t version, hidden, vocab, special_base, target_base, donor_base;
    uint32_t tap_layer, reserved;
    uint64_t lut_tag, table_tag;
} SequenceHeader;

// EPCAW001: fixed manifest then 17 tensor descriptors and zero padding to
// 4096 bytes. Payload is contiguous F32 row-major. Offsets are absolute.
// Tags are FNV-1a 64 over the raw LUT and EgmHeader, for input pairing.
// Geometry: H=hidden, E=site_dim=24*width_of_donor_head, J=512, K=256.
// Order: F0[K,E], W_K0[J,E], F1[K,E], W_K1[J,E], U_K[J,H], b_K[1,J],
// W_Q[J,H], gamma_Q[1,J], gamma_K[1,J], dist_bias[8,8], sink_key[8,64],
// sink_bias[1,8], W_V1[K,J], W_V2[J,K], W_g[8,H], b_g[1,8], W_out[H,J].
// F and W_K use the same order as the table. Split their columns for shards,
// sum before normalization/MLP. W_out includes the 0.15 scale exactly once.
typedef struct EpcaManifest {
    char magic[8];
    uint32_t version, header_bytes, tensor_count, hidden, vocab, site_dim;
    uint32_t heads, width, value_hidden, buckets, nonlocal_heads, special_base;
    uint32_t target_base, donor_base, shards, flags;
    float tau_margin, delta_margin, alpha, folded_scale, rms_eps;
    uint32_t tap_layer;
    uint64_t lut_tag, table_tag;
    // EPCAW031 through EPCAW033. Zero padding in EPCAW001.
    uint16_t tap_1, tap_2;
    float rho_cap;
    uint32_t think_open, think_close;
} EpcaManifest;

typedef struct EpcaTensor {
    char name[24];
    uint32_t rows, cols;
    uint64_t byte_offset, byte_size;
} EpcaTensor;

typedef struct EpcaHeader {
    EpcaManifest manifest;
    // v3.1 renames U_K to U_K_tap_0, dist_bias to pos_bias_P and
    // suffixes query, sink and gate names with _P. Append U_K_tap_1,
    // U_K_tap_2 and optionally W_Q_R, gamma_Q_R, W_g_R, b_g_R,
    // pos_bias_R, sink_key_R, sink_bias_R, W_rho, b_rho.
    // EPCAW032 (version 32) includes all 28 P+R descriptors (rho_cap
    // may be zero), then gamma_K_L[1,J], W_V_L[J,J], gamma_V_L[1,J],
    // b_L[1,8], lambda_L_logit[1,1] and optionally order_gate_L[1,6].
    // Gate logits are site-major, then order 2,3,4. Apply sigmoid once.
    // EPCAW033 appends b_demand, W_demand[16,H], b_demand_hidden[16],
    // w_demand[19], w_coherence[12], b_coherence. Only W_V1/W_V2 use
    // value_hidden (256 or 512) in place of K. Older payloads are unchanged.
    EpcaTensor tensors[EPCA_TENSORS_PRL_ORDER + EPCA_GATE_TENSORS];
    float fact_gate_threshold; // byte 2048
    uint32_t fact_gate_power;  // 0, 1 or 2
    // EPCAW040 retains the v33 descriptor area and gate offsets. The
    // thirteen replicated tensors follow b_coherence in the payload.
    uint32_t prospective_k;
    float rho_0_cap, tau_cue;
    uint32_t cue_count, retriever_rank;
    uint8_t cues_sha256[32];
    uint32_t padding;
    EpcaTensor prospective[EPCA_PROSPECTIVE_TENSORS];
    uint8_t reserved[EPCA_HEADER_BYTES - 2112 - EPCA_PROSPECTIVE_TENSORS * 48];
} EpcaHeader;

#if defined(__cplusplus)
#include <array>
namespace epca {
inline constexpr int RetRank = 128, MaxCues = 32768;
using Gram = std::array<int, 4>;
struct Cue {
    Gram gram;
    uint32_t df;
};
struct CueHeader {
    char magic[8];
    uint32_t count, rank;
    uint64_t lut_hash, weights[8];
};
static_assert(sizeof(Cue) == 20 && sizeof(CueHeader) == 88);
static_assert(offsetof(EpcaHeader, prospective) == 2112);
}
#define EPCA_CHECK(expr) static_assert(expr, #expr)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define EPCA_CHECK(expr) _Static_assert(expr, #expr)
#endif
#ifdef EPCA_CHECK
EPCA_CHECK(sizeof(SubwordEntry) == 16);
EPCA_CHECK(sizeof(AnchorHeader) == 12 && sizeof(AnchorPair) == 8);
EPCA_CHECK(sizeof(EgmHeader) == EPCA_HEADER_BYTES);
EPCA_CHECK(offsetof(EgmHeader, data_offset) == 304);
EPCA_CHECK(sizeof(MatrixHeader) == 32 && sizeof(SequenceHeader) == 56);
EPCA_CHECK(sizeof(EpcaManifest) == 128 && sizeof(EpcaTensor) == 48);
EPCA_CHECK(offsetof(EpcaHeader, fact_gate_threshold) == 2048);
EPCA_CHECK(sizeof(EpcaHeader) == EPCA_HEADER_BYTES);
#undef EPCA_CHECK
#endif
#endif
