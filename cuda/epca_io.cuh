#pragma once
#include "epca_runtime.cuh"
#include <cuda_fp16.h>
#include "epca_host.cuh"

namespace epca {
inline std::array<Byte, 32> cue_digest(const Byte *p, size_t bytes) {
    static constexpr uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t s[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    auto block = [&](const Byte *b) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(b[4 * i]) << 24) | (uint32_t(b[4 * i + 1]) << 16) | (uint32_t(b[4 * i + 2]) << 8) |
                   uint32_t(b[4 * i + 3]);
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = s[0], bb = s[1], c = s[2], d = s[3], e = s[4], f = s[5], g = s[6], h = s[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = h + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = bb; bb = a; a = t1 + t2;
        }
        s[0] += a; s[1] += bb; s[2] += c; s[3] += d;
        s[4] += e; s[5] += f; s[6] += g; s[7] += h;
    };
    size_t full = bytes & ~size_t(63);
    for (size_t i = 0; i < full; i += 64)
        block(p + i);
    Byte tail[128]{};
    size_t rem = bytes - full;
    if (rem)
        std::memcpy(tail, p + full, rem);
    tail[rem] = 0x80;
    size_t total = rem < 56 ? 64 : 128;
    uint64_t bits = uint64_t(bytes) * 8;
    for (int i = 0; i < 8; ++i)
        tail[total - 1 - i] = Byte((bits >> (8 * i)) & 0xff);
    for (size_t i = 0; i < total; i += 64)
        block(tail + i);
    std::array<Byte, 32> result{};
    for (int i = 0; i < 8; ++i) {
        result[4 * i] = Byte((s[i] >> 24) & 0xff);
        result[4 * i + 1] = Byte((s[i] >> 16) & 0xff);
        result[4 * i + 2] = Byte((s[i] >> 8) & 0xff);
        result[4 * i + 3] = Byte(s[i] & 0xff);
    }
    return result;
}
struct Frozen {
    Mapping file;
    MatrixHeader h{};
    const Byte *data, *scale;
    explicit Frozen(const fs::path &path) : file(path) {
        require(file.size >= sizeof(h), "truncated matrix");
        h = field<MatrixHeader>(file.p);
        require(!std::memcmp(h.magic, "EPCAMAT1", 8) && h.dtype >= 1 && h.dtype <= 4 && h.rows && h.cols &&
                    uint64_t(h.rows) * h.cols <= INT_MAX,
                "invalid matrix " + path.string());
        size_t bytes = size_t(h.rows) * h.cols * (h.dtype == 1 ? 4 : h.dtype == 4 ? 1 : 2);
        bool fp = h.dtype == 4;
        require(h.block_rows == (fp ? 32 : 0) && h.block_cols == (fp ? 32 : 0), "invalid scale geometry");
        size_t scales = fp ? size_t((h.rows + 31) / 32) * ((h.cols + 31) / 32) : 0;
        require(file.size == sizeof(h) + bytes + scales, "wrong matrix size " + path.string());
        data = file.p + sizeof(h);
        scale = data + bytes;
    }
    void row(int r, float *dst) const {
        require(unsigned(r) < h.rows, "matrix row");
        for (unsigned j = 0; j < h.cols; ++j) {
            size_t i = size_t(r) * h.cols + j;
            float v;
            switch (h.dtype) {
            case 1:
                v = field<float>(data + 4 * i);
                break;
            case 2:
                v = std::bit_cast<float>(uint32_t(field<uint16_t>(data + 2 * i)) << 16);
                break;
            case 3:
                v = __half2float(field<__half>(data + 2 * i));
                break;
            default:
                v = dequant(data[i], scale[(r / 32) * ((h.cols + 31) / 32) + j / 32]);
            }
            if (!std::isfinite(v))
                throw std::runtime_error("nonfinite frozen weight");
            dst[j] = v;
        }
    }
    M load() const {
        M out(h.rows, h.cols);
        unsigned chunk = std::min(1024u, h.rows);
        vector<float> host(size_t(chunk) * h.cols);
        for (unsigned i = 0; i < h.rows; i += chunk) {
            int n = std::min(chunk, h.rows - i);
            for (int j = 0; j < n; ++j)
                row(i + j, host.data() + j * h.cols);
            CU(cudaMemcpy(out.p + i * h.cols, host.data(), size_t(n) * h.cols * 4, cudaMemcpyHostToDevice));
        }
        return out;
    }
};

static __global__ void unpack(const Byte *data, const Byte *scales, float *out, size_t count) {
    EACH(i, count) out[i] = dequant(data[i], scales[i / 32]);
}

inline M gather_table(const Tables &t, const Rows &rows, int site, bool shuffle, int first, int heads,
                      int order = -1) {
    int n = int(rows.live.size()), width = t.h.width;
    require(first >= 0 && heads >= 1 && first + heads <= TableHeads && n > 0 &&
                rows.suffixes.size() == rows.live.size(),
            "invalid lookup window");
    M out(n, heads * width);
    vector<Byte> data(out.size()), scale(out.size() / 32, 127);
    for (int i = 0; i < n; ++i)
        if (rows.live[i]) {
            for (int j = 0; j < heads; ++j) {
                if (order >= 0 && (first + j) / PerOrder != order)
                    continue;
                uint64_t r = t.hash[site].row(rows.suffixes[i], first + j, shuffle);
                size_t dst = (size_t(i) * heads + j) * width;
                std::memcpy(data.data() + dst, t.file.p + t.h.data_offset[site] + r * width, width);
                std::memcpy(scale.data() + dst / 32, t.file.p + t.h.scale_offset[site] + r * (width / 32),
                            width / 32);
            }
        }
    Device<Byte> q(data), s(scale);
    unpack<<<blocks(out.size()), 256>>>(q.p, s.p, out.p, out.size());
    return out;
}

// Projection shards partition complete heads. Logical shards cycle over the
// available devices. Only the small projected outputs return to device zero.
// This uses host staging, so PCIe peers and collectives are optional.
struct Projector {
    struct Shard {
        int device, first;
        M f[2], wk[2];
    };
    vector<Shard> parts;
    int heads, key_size;
    Projector(const M f[2], const M wk[2], int shards, bool split_sites = false) {
        require(valid_shards(shards), "shards must be 1, 2, 4 or 8");
        int devices = 0;
        CU(cudaGetDeviceCount(&devices));
        require(devices > 0, "no CUDA devices");
        heads = TableHeads / shards;
        key_size = wk[0].r == K / 2 ? K : split_sites ? 2 * J : J;
        int width = f[0].c / shards;
        for (int i = 0; i < shards; ++i) {
            Shard part{};
            part.device = i % devices;
            part.first = i * heads;
            for (int s = 0; s < 2; ++s) {
                require(f[s].c == width * shards && f[s].r == K && wk[s].c == f[s].c &&
                            wk[s].r == (key_size == K ? K / 2 : J),
                        "projection shape");
                M a = columns(f[s], i * width, width), b = columns(wk[s], i * width, width);
                if (part.device) {
                    auto x = a.cpu(), y = b.cpu();
                    Context device(part.device);
                    part.f[s] = M(a.r, a.c, x);
                    part.wk[s] = M(b.r, b.c, y);
                } else {
                    part.f[s] = a;
                    part.wk[s] = b;
                }
            }
            parts.push_back(std::move(part));
        }
    }

    rt::Projection partial(const Tables &tables, const Rows &rows, bool shuffle, const Shard &part,
                           int order = -1) const {
        int n = int(rows.live.size());
        rt::Projection p{M(n, J), M(n, key_size)};
        for (int s = 0; s < 2; ++s) {
            M e = gather_table(tables, rows, s, shuffle, part.first, heads, order);
            place(p.values, s * K, mm(e, part.f[s], false, true));
            if (key_size != J)
                place(p.keys, s * key_size / 2, mm(e, part.wk[s], false, true));
            else
                mm(e, part.wk[s], false, true, 1, p.keys, float(s));
        }
        return p;
    }
    rt::Projection apply(const Tables &tables, const Rows &rows, bool shuffle, int order = -1) const {
        int n = int(rows.live.size());
        rt::Projection total;
        for (const auto &part : parts) {
            rt::Projection p;
            if (part.device) {
                vector<float> x, y;
                {
                    Context device(part.device);
                    auto local = partial(tables, rows, shuffle, part, order);
                    x = local.values.cpu();
                    y = local.keys.cpu();
                }
                p = {M(n, J, x), M(n, key_size, y)};
            } else
                p = partial(tables, rows, shuffle, part, order);
            if (!total.keys.p) {
                total = p;
                continue;
            }
            float one = 1;
            BL(cublasSaxpy_64(blas, p.keys.size(), &one, p.keys.p, 1, total.keys.p, 1));
            BL(cublasSaxpy_64(blas, p.values.size(), &one, p.values.p, 1, total.values.p, 1));
        }
        return total;
    }
};

// Exported W_K projects both sites into a shared J-vector. Apply the
// per-site gains before their sum, preserving head-aligned shard boundaries.
static __global__ void scale_orders(float *dst, const float *src, const float *logits,
                                    size_t size, int width) {
    EACH(i, size) dst[i] = src[i] * sigmoid(logits[(i % width) / (width / Orders)]);
}
inline Projector ordered_projector(const rt::Weights &w, int shards) {
    M f[2], wk[2];
    for (int s = 0; s < 2; ++s) {
        auto scale = [&](M x) {
            M y(x.r, x.c);
            scale_orders<<<blocks(x.size()), 256>>>(y.p, x.p, w.order.p + s * Orders, x.size(), x.c);
            return y;
        };
        f[s] = scale(w.f[s]);
        wk[s] = scale(w.wk[s]);
    }
    return Projector(f, wk, shards);
}

inline EpcaManifest manifest(const SequenceHeader &seq, int e, int shards, float cap = 0, bool v32 = false,
                             bool order = false, bool selective = false, int dv = K) {
    EpcaManifest m{};
    std::memcpy(m.magic, "EPCAW001", 8);
    m.version = 1;
    m.header_bytes = sizeof(EpcaHeader);
    m.tensor_count = EPCA_TENSOR_COUNT;
    if (seq.version == 3) {
        std::memcpy(m.magic, "EPCAW031", 8);
        m.version = 31;
        m.tensor_count = cap ? EPCA_TENSORS_PR : EPCA_TENSORS_P;
        if (v32 || selective) {
            std::memcpy(m.magic, selective ? "EPCAW033" : "EPCAW032", 8);
            m.version = selective ? 33 : 32;
            m.tensor_count = order ? EPCA_TENSORS_PRL_ORDER : EPCA_TENSORS_PRL;
        }
        if (selective)
            m.tensor_count += EPCA_GATE_TENSORS;
        m.tap_1 = uint16_t(seq.reserved);
        m.tap_2 = uint16_t(seq.reserved >> 16);
        m.rho_cap = cap;
        m.think_open = 120029;
        m.think_close = 120030;
    }
    m.hidden = seq.hidden;
    m.vocab = seq.vocab;
    m.site_dim = e;
    m.heads = A;
    m.width = B;
    m.value_hidden = dv;
    m.buckets = Buckets;
    m.nonlocal_heads = Nonlocal;
    m.special_base = seq.special_base;
    m.target_base = seq.target_base;
    m.donor_base = seq.donor_base;
    m.shards = shards;
    m.flags = EPCA_PROMPT_BANK;
    m.tau_margin = 2.40f;
    m.delta_margin = 1.f;
    m.alpha = Daily;
    m.folded_scale = Folded;
    m.rms_eps = Eps;
    m.tap_layer = seq.tap_layer;
    m.lut_tag = seq.lut_tag;
    m.table_tag = seq.table_tag;
    return m;
}
inline rt::Profile profile(const EpcaManifest &m) {
    return {m.alpha, m.tau_margin, m.delta_margin, false, bool(m.flags & EPCA_PROMPT_BANK)};
}
inline EpcaTensor &descriptor(EpcaHeader &h, unsigned i) {
    unsigned n = h.manifest.tensor_count;
    if (h.manifest.version == 40 && i >= n - EPCA_PROSPECTIVE_TENSORS)
        return h.prospective[i - (n - EPCA_PROSPECTIVE_TENSORS)];
    return h.tensors[i];
}
inline uint64_t layout(EpcaHeader &header, rt::Weights &w, bool exporting) {
    auto &m = header.manifest;
    bool prospective = m.version == 40;
    w.prospective = prospective;
    if (prospective) {
        if (exporting) {
            header.prospective_k = w.prospective_k;
            header.rho_0_cap = w.rho_0_cap;
            header.tau_cue = w.tau_cue;
            header.cue_count = unsigned(w.grams.size());
            header.retriever_rank = RetRank;
            std::copy(w.cues_sha256.begin(), w.cues_sha256.end(), header.cues_sha256);
        }
        auto k = header.prospective_k;
        require((k == 8 || k == 16 || k == 32) && header.rho_0_cap >= 0 && header.rho_0_cap <= .25f &&
                std::isfinite(header.tau_cue) && header.retriever_rank == RetRank &&
                header.cue_count && header.cue_count <= MaxCues, "invalid prospective settings");
        w.prospective_k = k;
        w.rho_0_cap = header.rho_0_cap;
        w.tau_cue = header.tau_cue;
        w.grams.resize(header.cue_count);
        std::copy_n(header.cues_sha256,32,w.cues_sha256.begin());
    }
    bool selective = prospective || m.version == 33, v32 = m.version == 32 || selective, multi = m.version == 31 || v32;
    unsigned reader_count = m.tensor_count - (prospective ? EPCA_PROSPECTIVE_TENSORS : 0) - (selective ? EPCA_GATE_TENSORS : 0);
    if (selective) {
        if (exporting) {
            header.fact_gate_threshold = w.threshold;
            header.fact_gate_power = w.power;
        }
        require(header.fact_gate_threshold >= 0 && header.fact_gate_threshold <= 1 &&
                    header.fact_gate_power <= 2, "invalid selective gate settings");
        w.threshold = header.fact_gate_threshold;
        w.power = header.fact_gate_power;
    }
    bool order = v32 && reader_count == EPCA_TENSORS_PRL_ORDER;
    bool full = v32 || m.tensor_count == EPCA_TENSORS_PR;
    if (multi)
        require(!std::memcmp(m.magic, prospective ? "EPCAW040" : selective ? "EPCAW033" : v32 ? "EPCAW032" : "EPCAW031", 8) && m.flags == EPCA_PROMPT_BANK &&
                    (v32 ? (order || reader_count == EPCA_TENSORS_PRL)
                         : (full || m.tensor_count == EPCA_TENSORS_P)) && m.tap_layer < m.tap_1 &&
                    m.tap_1 < m.tap_2 && m.rho_cap >= 0 && m.rho_cap <= 1 && (full || !m.rho_cap) &&
                    (!m.rho_cap ||
                     (m.think_open != m.think_close && m.think_open < m.vocab && m.think_close < m.vocab)),
                "invalid multi-tap manifest");
    else
        require(!std::memcmp(m.magic, "EPCAW001", 8) && m.version == 1 &&
                    m.tensor_count == EPCA_TENSOR_COUNT,
                "invalid v2.1 manifest");
    if (exporting)
        require(w.multi == multi && w.reasoning == full && w.ecphoric == v32 &&
                    w.selective == selective && w.order_gate == order, "adapter architecture mismatch");
    w.selective = selective;
    w.ecphoric = v32;
    w.order_gate = order;
    w.multi = multi;
    w.reasoning = full;
    require(m.header_bytes == sizeof(header) && m.hidden > 0 && m.hidden <= 65536 && m.vocab > 1 &&
                m.vocab <= 1 << 24 && m.special_base > 0 && m.special_base <= m.vocab && m.site_dim > 0 &&
                m.site_dim <= 24 * 4096 && m.site_dim % 768 == 0 && m.heads == A && m.width == B &&
                (m.value_hidden == K || (selective && m.value_hidden == J)) && m.buckets == Buckets && m.nonlocal_heads == Nonlocal &&
                m.target_base > 0 && m.target_base <= m.vocab && m.donor_base > 0 &&
                m.donor_base <= 1 << 24 && valid_shards(m.shards) && m.flags <= EPCA_PROMPT_BANK &&
                m.rms_eps == Eps && m.folded_scale == Folded,
            "invalid EPCA manifest");
    profile(m).validate();
    uint32_t h = m.hidden, e = m.site_dim;
    uint32_t dims[][2] = {
        {K, e}, {J, e}, {K, e},       {J, e}, {J, h}, {1, J}, {J, h},
        {1, J}, {1, J}, {A, Buckets}, {A, B}, {1, A}, {m.value_hidden, J}, {J, m.value_hidden},
        {A, h}, {1, A}, {h, J},       {J, h}, {J, h}, {J, h}, {1, J},
        {A, h}, {1, A}, {A, Buckets}, {A, B}, {1, A}, {A, h}, {1, A},
        {1, J}, {J, J}, {1, J},       {1, A}, {1, 1}, {1, 6},
        {1, 1}, {16, h}, {1, 16}, {1, 19}, {1, 12}, {1, 1},
        {RetRank,4*h},{J,h},{1,J},{A,h},{1,A},{A,B},{1,A},{A,h},{1,A},{16,3*h},{J,16},{1,J},{1,J}};
    uint64_t off = sizeof(header);
    int i = 0;
    for (auto [name, t] : w.tensors()) {
        EpcaTensor desc{};
        std::memcpy(desc.name, name, std::strlen(name));
        int index = i + int(selective && !order && i >= EPCA_TENSORS_PRL);
        desc.rows = dims[index][0];
        desc.cols = dims[index][1];
        desc.byte_offset = off;
        desc.byte_size = 4ull * desc.rows * desc.cols;
        if (exporting) {
            require(unsigned(t->r) == desc.rows && unsigned(t->c) == desc.cols,
                    string("export shape ") + name);
            descriptor(header,i) = desc;
        } else
            require(!std::memcmp(&descriptor(header,i), &desc, sizeof(desc)),
                    string("bad descriptor ") + name);
        off += desc.byte_size;
        ++i;
    }
    return off;
}

inline void save(const fs::path &path, EpcaManifest m, rt::Weights &weights) {
    EpcaHeader h{};
    h.manifest = m;
    layout(h, weights, true);
    if (path.has_parent_path())
        fs::create_directories(path.parent_path());
    std::ofstream f(path, std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.write(reinterpret_cast<const char *>(&h), sizeof(h));
    for (auto [name, t] : weights.tensors()) {
        auto v = t->cpu();
        for (float x : v)
            if (!std::isfinite(x))
                throw std::runtime_error(string("nonfinite ") + name);
        f.write(reinterpret_cast<const char *>(v.data()), v.size() * 4);
    }
    f.close();
}
inline void read_cues(const fs::path &file, rt::Weights &w, unsigned base) {
    Mapping data(file);
    unsigned n = unsigned(w.grams.size());
    require(data.size == 16 + n*(16ull + RetRank*4) && !memcmp(data.p,EPCA_CUE_RUNTIME,8) &&
            field<unsigned>(data.p+8)==n && field<unsigned>(data.p+12)==RetRank &&
            cue_digest(data.p,data.size)==w.cues_sha256, "invalid cues.bin or SHA-256 mismatch");
    memcpy(w.grams.data(),data.p+16,16*n);
    std::set<Gram> unique;
    for (auto &g : w.grams)
        require(std::all_of(g.begin(),g.end(),[&](int id){return unsigned(id)<base;}) &&
                unique.insert(g).second, "invalid cue gram");
    auto e = reinterpret_cast<const float *>(data.p+16+16*n);
    require(std::all_of(e,e+n*RetRank,[](float x){return std::isfinite(x);}), "nonfinite cue embedding");
    w.embeddings = M(n,RetRank,vector<float>(e,e+n*RetRank));
}
inline rt::Weights load(const fs::path &path, EpcaManifest &m) {
    std::ifstream f(path, std::ios::binary);
    EpcaHeader h{};
    read_exact(f, &h);
    rt::Weights weights;
    require(layout(h, weights, false) == fs::file_size(path), "EPCA payload size mismatch");
    m = h.manifest;
    if (weights.prospective) read_cues(path.parent_path() / "cues.bin", weights, m.donor_base);
    int i = 0;
    for (auto [name, t] : weights.tensors()) {
        auto d = descriptor(h,i++);
        vector<float> values(d.byte_size / 4);
        read_exact(f, values.data(), values.size());
        for (float x : values)
            if (!std::isfinite(x))
                throw std::runtime_error(string("nonfinite ") + name);
        *t = M(d.rows, d.cols, values);
    }
    return weights;
}

// One warp per cue/output. Follow the inventory's rank, order, lane
// and site summation order even when the B1 projector uses fewer devices.
static __global__ void cue_project(const float *x, const float *y, const float *f0, const float *f1,
                                   const float *wk0, const float *wk1, int width, float *v, float *k) {
    int row = blockIdx.y, lane = threadIdx.x % 32, j = blockIdx.x * 8 + threadIdx.x / 32;
    int dim = 24 * width;
    float total = 0;
    for (int rank = 0; rank < 8; ++rank) {
        float part = 0;
        for (int s = 0; s < 2; ++s) {
            if (j < J && s != j/K) continue;
            auto data = (s ? y : x) + row * dim;
            auto weight = j < J ? (s ? f1 : f0) + (j%K)*dim : (s ? wk1 : wk0) + (j-J)*dim;
            float z = 0;
            for (int b = 4 * lane; b < 3 * width; b += 128) {
                int col = (rank + 8*(b/width))*width + b%width;
                for (int l = col; l < col+4; ++l) z = fmaf(data[l],weight[l],z);
            }
            part += warp_sum(z);
        }
        total += part;
    }
    if (!lane) (j < J ? v : k)[row*J+j%J] = total;
}
inline void configure_cues(rt::Weights &w) {
    if (!w.prospective) return;
    auto read = [](const char *name, float fallback) {
        auto s = std::getenv(name);
        if (!s) s = std::getenv((string("HY41_")+name).c_str());
        if (!s) return fallback;
        size_t n;
        float x = std::stof(s,&n);
        require(n == std::strlen(s) && std::isfinite(x), "invalid prospective override");
        return x;
    };
    float k = read("EPCA_PROSPECTIVE_K",float(w.prospective_k));
    w.rho_0_cap = read("EPCA_PROSPECTIVE_RHO",w.rho_0_cap);
    require(k >= 0 && k <= 32 && k == int(k) && w.rho_0_cap >= 0 && w.rho_0_cap <= .25f,
            "invalid prospective override");
    w.prospective_k = unsigned(k);
}

// File-backed inference for one sequence. Construct inside epca::Context.
// stage() binds the branch topology to both the hash and the attention read.
// commit() advances the token history and the bank together, or rolls back
// all candidates when the accepted count is zero.
class Session {
    Tables tables;
    EpcaManifest meta{};
    rt::Weights weights;
    Projector projector;
    std::unique_ptr<Projector> ordered;
    rt::Runtime bank;
    vector<int> ids, parents;
    Device<int> tree;
    M history, staged;
    void build_cues(M hidden) const {
        if (!history.p || bank.decoding || !bank.capture || !parents.empty()) return;
        int end = bank.prompt_end ? bank.prompt_end : length()+bank.pending;
        if (end <= length() || end > length()+bank.pending || bank.boundary == end) return;
        bank.boundary = end;
        bank.zero = {};
        int h = meta.hidden;
        M psi(1,4*h);
        rt::summary<<<blocks(4*h),256>>>(history.p,bank.capacity,end,h,hidden.p+(end-length()-1)*h,psi.p);
        auto projected = mm(psi,weights.ret,false,true);
        M scores(weights.embeddings.r,1);
        rt::score_cues<<<(scores.r+7)/8,256>>>(projected.p,weights.embeddings.p,scores.r,scores.p);
        std::set<Gram> seen;
        for (auto x : tables.select(ids.data(),0,end).suffixes)
            cue_suffixes(x,tables.h.pad_id,meta.donor_base,[&](Gram g){seen.insert(g);});
        Rows rows;
        for (int i : rt::cue_top(weights,scores.cpu(),seen)) {
            rows.live.push_back(4);
            rows.suffixes.push_back(cue_row(weights.grams[i]));
        }
        int n = int(rows.live.size());
        if (!n) return;
        auto a = gather_table(tables,rows,0,bank.profile.shuffle,0,24);
        auto b = gather_table(tables,rows,1,bank.profile.shuffle,0,24);
        M key(n,J), val(n,J);
        cue_project<<<dim3(2*J/8,n),256>>>(a.p,b.p,weights.f[0].p,weights.f[1].p,weights.wk[0].p,
                                          weights.wk[1].p,tables.h.width,val.p,key.p);
        M ctx = mm(psi.view(1,h),weights.uk,false,true);
        mm(psi.view(1,h,h),weights.uk1,false,true,1,ctx,1);
        mm(psi.view(1,h,2*h),weights.uk2,false,true,1,ctx,1);
        mm(mm(psi.view(1,3*h),weights.down0,false,true),weights.up0,false,true,1,ctx,1);
        mm(constant(n,1,1),ctx,false,false,1,key,1);
        rt::norm<<<n*A,B>>>(key.p,weights.gk0.p,weights.bk0.p);
        M act = mm(val,weights.v1,false,true);
        rt::activate<<<blocks(act.size()),256>>>(act.p,act.size());
        mm(act,weights.v2,false,true,1,val,1);
        bank.zero = {val,key};
    }
    rt::ThinkSelector selector;
    vector<Suffix> suffixes;
    bool enabled() const { return weights.multi && meta.rho_cap && bank.profile.alpha; }
    rt::Recall advance(rt::ThinkSelector &state, int slot, int dst) const {
        return state.advance(ids[length() + slot], suffixes[slot], dst, tables.h.pad_id, meta,
                             bank.profile.phases, !bank.decoding);
    }

  public:
    Session(const fs::path &adapter, const fs::path &egm, const fs::path &lut, int capacity, int shards = 1,
            uint64_t model_key = 0)
        : tables(egm, lut), weights(load(adapter, meta)), projector(weights.f, weights.wk, shards),
          bank(weights, capacity, meta.special_base, shards, model_key) {
        require(meta.lut_tag == tables.lut_tag && meta.table_tag == tables.table_tag &&
                    meta.donor_base == tables.h.donor_base &&
                    meta.site_dim == unsigned(tables.site_dim()) && tables.lut.size() <= meta.vocab,
                "adapter / table / LUT mismatch");
        configure_cues(weights);
        bank.w.rho_0_cap = weights.rho_0_cap;
        if (weights.prospective_k && weights.rho_0_cap) history = M(3*capacity,meta.hidden);
        begin();
    }

    const EpcaManifest &settings() const { return meta; }
    int length() const { return bank.committed; }
    int committed_tokens() const { return bank.committed; }
    int frozen_read_limit() const { return bank.written; }
    int bank_materialized_tokens() const { return bank.bank_materialized_tokens; }
    void flush_continuation() { bank.flush_continuation(); }
    bool needs_tap() const {
        return bank.profile.alpha > 0 &&
               (!bank.frozen() || bank.profile.continuation_enabled || (enabled() && selector.thinking));
    }
    void prepare(const M &head) const {
        require(unsigned(head.r) == meta.vocab && unsigned(head.c) == meta.hidden, "head shape");
        bank.prepare(head);
    }
    void begin() { begin(profile(meta)); }
    void begin(rt::Profile cfg) {
        require(!weights.multi || cfg.prompt_bank, "multi-tap adapters require a fixed prompt");
        selector = {};
        bank.begin(cfg);
        ids.clear();
        parents.clear();
        tree = {};
    }
    void enter_decode() { bank.enter_decode(); }
    // Set before prefill for a known prompt boundary. Zero uses query distance.
    void set_prompt_length(int n) {
        require(!bank.decoding && n >= 0 && n <= bank.capacity, "prompt length");
        bank.prompt_end = n;
    }
    bool needs_tap(const vector<int> &tokens) const {
        return needs_tap() ||
               (enabled() && std::find(tokens.begin(), tokens.end(), int(meta.think_open)) != tokens.end());
    }
    int recall_size() const { return selector.published.count; }
    rt::Snapshot snapshot() const {
        auto s = bank.snapshot(ids);
        int n = int(s.ids.size());
        if (history.p && n)
            for (int j = 0; j < 3; ++j) {
                auto v = history.view(n,meta.hidden,size_t(j)*bank.capacity*meta.hidden).cpu();
                s.taps.insert(s.taps.end(),v.begin(),v.end());
            }
        return s;
    }
    int restore(const rt::Snapshot &saved, const vector<int> &prompt) {
        if (history.p && saved.taps.size()!=saved.ids.size()*3*meta.hidden) return 0;
        int n = bank.restore(saved, prompt);
        if (n && history.p)
            CU(cudaMemcpy2D(history.p,bank.capacity*meta.hidden*4ull,saved.taps.data(),
                saved.ids.size()*meta.hidden*4,n*meta.hidden*4ull,3,cudaMemcpyHostToDevice));
        ids.assign(prompt.begin(), prompt.begin() + n);
        if (enabled() && n) {
            auto rows = tables.select(ids.data(), 0, n);
            for (int i = 0; i < n; ++i)
                selector.advance(ids[i], rows.suffixes[i], i, tables.h.pad_id, meta, bank.profile.phases,
                                 true);
        }
        return n;
    }

    void stage(const vector<int> &tokens, const M &tap = {}, const vector<int> &branches = {}) {
        int start = length();
        require(!bank.pending && !tokens.empty() && tokens.size() <= size_t(bank.capacity - start) &&
                    (branches.empty() || branches.size() == tokens.size()),
                "invalid token chunk or parent count");
        int n = int(tokens.size());
        for (int i = 0; i < n; ++i) {
            require(unsigned(tokens[i]) < meta.vocab, "token outside vocabulary");
            require(branches.empty() || (branches[i] >= -1 && branches[i] < i), "invalid tree parent");
        }
        bank.capture = needs_tap(tokens);
        require(!bank.capture || (tap.r == n && unsigned(tap.c) == meta.hidden * (weights.multi ? 3 : 1)),
                "missing layer input");
        if (history.p && bank.capture) {
            staged = tap;
            CU(cudaMemcpy2DAsync(history.p+size_t(start)*meta.hidden,bank.capacity*meta.hidden*4ull,
                tap.p,n*meta.hidden*4ull,n*meta.hidden*4ull,3,cudaMemcpyDeviceToDevice));
        }
        ids.resize(start);
        ids.insert(ids.end(), tokens.begin(), tokens.end());
        parents = branches;
        tree = parents.empty() ? Device<int>{} : Device<int>(parents);
        Rows rows;
        if (enabled() || bank.capture || bank.local_enabled())
            rows = tables.select(ids.data(), start, n, 0, parents.empty() ? nullptr : parents.data());
        vector<rt::Recall> plan;
        if (enabled()) {
            suffixes = rows.suffixes;
            plan.resize(n);
            if (parents.empty()) {
                auto state = selector.branch();
                for (int i = 0; i < n; ++i)
                    plan[i] = advance(state, i, start + i);
            } else {
                vector<rt::ThinkSelector> states;
                states.reserve(n);
                for (int i = 0; i < n; ++i) {
                    states.push_back(parents[i] < 0 ? selector.branch() : states[parents[i]]);
                    plan[i] = advance(states.back(), i, start + i);
                }
            }
        }
        if (!bank.capture && !bank.local_enabled()) {
            bank.stage(n, {}, {}, nullptr);
        } else {
            Device<Byte> live(rows.live);
            rt::Projection p, local;
            bool gated_local = bank.local_enabled() && weights.order_gate;
            if (bank.capture || !gated_local)
                p = projector.apply(tables, rows, bank.profile.shuffle);
            if (gated_local) {
                if (!ordered)
                    ordered = std::make_unique<Projector>(ordered_projector(weights, bank.shards));
                local = ordered->apply(tables, rows, bank.profile.shuffle);
            }
            bank.stage(n, tap, p, live.p, local);
        }
        bank.set_plan(plan);
    }

    int apply(M base_logits, const M &hidden, const M &lm_head) const {
        require(bank.pending && base_logits.r == bank.pending && unsigned(base_logits.c) == meta.vocab &&
                    unsigned(hidden.c) == meta.hidden,
                "logits or hidden shape disagrees with adapter");
        build_cues(hidden);
        return bank.apply(base_logits, hidden, lm_head, tree.p);
    }
    void commit(int accepted, const vector<int> &path = {}) {
        require(bank.pending && accepted >= 0 && accepted <= bank.pending &&
                    (parents.empty() ? path.empty() : path.size() == size_t(accepted)),
                "expected an accepted prefix or a root-to-node path");
        for (int i = 0; i < int(path.size()); ++i)
            require(path[i] >= 0 && path[i] < bank.pending && parents[path[i]] == (i ? path[i - 1] : -1),
                    "accepted slots must follow a single branch");
        int start = length();
        if (enabled())
            for (int i = 0; i < accepted; ++i)
                advance(selector, path.empty() ? i : path[i], start + i);
        if (staged.p)
            for (int i = 0; i < int(path.size()); ++i)
                CU(cudaMemcpy2DAsync(history.p+size_t(start+i)*meta.hidden,bank.capacity*meta.hidden*4ull,
                    staged.p+size_t(path[i])*meta.hidden,bank.pending*meta.hidden*4ull,meta.hidden*4,3,cudaMemcpyDeviceToDevice));
        staged = {};
        if (!bank.decoding && start+accepted < bank.boundary) {
            bank.boundary = 0;
            bank.zero = {};
        }
        bank.commit(accepted, path);
        for (int i = 0; i < int(path.size()); ++i)
            ids[start + i] = ids[start + path[i]];
        ids.resize(length());
        parents.clear();
        tree = {};
    }
};
} // namespace epca
