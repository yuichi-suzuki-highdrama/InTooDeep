#pragma once
#include "../include/epca_format.h"
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define EPCA_HD __host__ __device__
#else
#define EPCA_HD
#endif
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace epca {
inline constexpr int Orders = 3, PerOrder = 8, TableHeads = Orders * PerOrder;
using Byte = uint8_t;
constexpr int A = 8, B = 64, J = A * B, K = 256, Buckets = 8, Nonlocal = 4;
inline void require(bool ok, const std::string &why) {
    if (!ok)
        throw std::runtime_error(why);
}


struct Suffix {
    uint32_t id[4]; // newest first
    bool keep;
    Byte length = 0;
};

EPCA_HD inline uint32_t subword(const SubwordEntry &e, int i) {
    const Byte *v = e.ids + 3 * i;
    return v[0] | (uint32_t(v[1]) << 8) | (uint32_t(v[2]) << 16);
}

// tokens[0..prefix) is committed. Optional parents are relative to prefix,
// with -1 denoting the last committed token. Every step consumes at least
// one ID or stops. Never walk through a fragment, invalid ID or special.
EPCA_HD inline Suffix suffix(const SubwordEntry *lut, int vocab, const int *tokens, int pos,
                                         uint32_t pad, int prefix = 0, const int *parents = nullptr) {
    Suffix x{{pad, pad, pad, pad}, false};
    int n = 0;
    while (pos >= 0 && n < 4) {
        int id = tokens[pos];
        if (id < 0 || id >= vocab)
            break;
        SubwordEntry e = lut[id];
        if (e.flags != EPCA_COMPLETE_UTF8 || !e.count || e.count > 4)
            break;
        for (int j = e.count - 1; j >= 0 && n < 4; --j)
            x.id[n++] = subword(e, j);
        if (parents && pos >= prefix) {
            int p = parents[pos - prefix];
            if (p < -1 || p >= pos - prefix)
                break;
            pos = prefix + p;
        } else
            --pos;
    }
    x.length = Byte(n);
    x.keep = n != 0;
    return x;
}

// Older IDs are padded exactly as in suffix(). Scale the specificity
// cutoff for compact vocabularies where no ID can reach 1024.
inline int specificity(const Gram &g, int pad, int base) {
    int hi = *std::max_element(g.begin(), g.end());
    if (g[0] == pad || (g[1] == pad && g[0] < 2048) || hi < std::min(1024, base / 8))
        return 0;
    return hi + (4 - int(std::count(g.begin(), g.end(), pad))) * 16384;
}
template<class Fn> inline void cue_suffixes(Suffix x, int pad, int base, Fn fn) {
    Gram g{int(x.id[0]), pad, pad, pad};
    for (int n = 2; n <= x.length; ++n) {
        g[n-1] = int(x.id[n-1]);
        if (specificity(g, pad, base)) fn(g);
    }
}
inline Suffix cue_row(const Gram &g) {
    return {{unsigned(g[0]), unsigned(g[1]), unsigned(g[2]), unsigned(g[3])}, true, 4};
}

struct HashSite {
    uint64_t mul[4], offset[TableHeads];
    uint32_t prime[TableHeads];
    static HashSite from(const EgmHeader &h, int site) {
        HashSite t{};
        for (int j = 0; j < 4; ++j)
            t.mul[j] = h.multiplier[site][j];
        uint64_t first = 0;
        for (int j = 0; j < TableHeads; ++j) {
            t.offset[j] = first;
            t.prime[j] = h.prime[site][j];
            first += t.prime[j];
        }
        return t;
    }

    EPCA_HD uint64_t row(const Suffix &x, int head, bool shuffle = false) const {
        int order = 2 + head / PerOrder;
        uint64_t h = 0;
        for (int j = 0; j < order; ++j)
            h ^= mul[j] * uint64_t(x.id[j]);
        uint64_t n = prime[head], r = h % n;
        // One fixed nonzero rotation per prime, independent of batching,
        // shard count, branch index, prefix reuse and decode position.
        if (shuffle)
            r = (r + 1 + (0x9e3779b9ULL * (order - 1)) % (n - 1)) % n;
        return offset[head] + r;
    }
};

// E4M3FN subnormals have exponent -6 and no leading one. The only
// nonfinite magnitudes are 0x7f (data) and 0xff (UE8M0 scale).
EPCA_HD inline float dequant(Byte bits, Byte scale) {
    int e = (bits >> 3) & 15;
    if ((bits & 127) == 127 || scale == 255)
        return NAN;
    int mant = (bits & 7) + (e ? 8 : 0);
    return ldexpf(float(bits & 128 ? -mant : mant), (e ? e : 1) - 10 + int(scale) - 127);
}

#undef EPCA_HD
#ifdef __CUDACC__
static __global__ void build_suffixes(const SubwordEntry *lut, int vocab, const int *tokens, int prefix,
                                      const int *parents, int count, uint32_t pad, Suffix *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        out[i] = suffix(lut, vocab, tokens, prefix + i, pad, prefix, parents);
}

// Device-resident fast path. A block owns one (token,head) row. For a
// sharded plane pass the offset of the first resident head as base_row.
static __global__ void lookup(HashSite site, const Byte *data, const Byte *scales, const Suffix *x,
                              int width, int first, int heads, uint64_t base_row, bool shuffle,
                              float *out) {
    int t = blockIdx.x, h = blockIdx.y;
    uint64_t row = site.row(x[t], first + h, shuffle) - base_row;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        uint64_t i = row * width + j;
        out[(t * heads + h) * width + j] = x[t].keep ? dequant(data[i], scales[i / 32]) : 0.f;
    }
}
#endif
} // namespace epca
