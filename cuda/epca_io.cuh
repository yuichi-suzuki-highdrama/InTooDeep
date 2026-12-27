#pragma once
#include "epca_runtime.cuh"
#include <cuda_fp16.h>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <tuple>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace epca {
namespace fs = std::filesystem;
using std::string;
using std::vector;

inline uint64_t tag(const void *data, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    const Byte *p = static_cast<const Byte *>(data);
    for (size_t i = 0; i < n; ++i)
        h = (h ^ p[i]) * 1099511628211ULL;
    return h;
}
template <class T> void read_exact(std::istream &in, T *p, size_t n = 1) {
    require(n <= size_t(INT64_MAX) / sizeof(T) && bool(in.read(reinterpret_cast<char *>(p), n * sizeof(T))),
            "truncated binary input");
}
template <class T> vector<T> read_array(const fs::path &path, size_t limit) {
    uint64_t bytes = fs::file_size(path);
    require(bytes && bytes % sizeof(T) == 0 && bytes / sizeof(T) <= limit, "invalid size " + path.string());
    vector<T> a(bytes / sizeof(T));
    std::ifstream in(path, std::ios::binary);
    read_exact(in, a.data(), a.size());
    return a;
}

// The VM system faults in only selected pages. A full-size table can be
// larger than both device and host RAM. Mapping is strictly read-only.
struct Mapping {
    const Byte *p = nullptr;
    size_t size = 0;
    explicit Mapping(const fs::path &path) : size(fs::file_size(path)) {
        require(size > 0, "empty file " + path.string());
#ifdef _WIN32
        HANDLE f = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
        require(f != INVALID_HANDLE_VALUE, "open " + path.string());
        HANDLE map = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CloseHandle(f);
        require(map != nullptr, "map " + path.string());
        p = static_cast<const Byte *>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0));
        CloseHandle(map);
        require(p != nullptr, "view " + path.string());
#else
        int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        require(fd >= 0, "open " + path.string());
        void *view = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        require(view != MAP_FAILED, "mmap " + path.string());
        p = static_cast<const Byte *>(view);
#endif
    }
    Mapping(const Mapping &) = delete;
    Mapping &operator=(const Mapping &) = delete;
    ~Mapping() {
#ifdef _WIN32
        if (p)
            UnmapViewOfFile(p);
#else
        if (p)
            munmap(const_cast<Byte *>(p), size);
#endif
    }
};

template <class T> inline T field(const Byte *p) {
    T out;
    std::memcpy(&out, p, sizeof(T));
    return out;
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

inline bool prime(uint32_t n) {
    if (n < 2)
        return false;
    for (uint32_t i = 2; i <= n / i; ++i)
        if (n % i == 0)
            return false;
    return true;
}

struct Rows {
    vector<Suffix> suffixes;
    vector<Byte> live;
};
struct Tables {
    Mapping file;
    EgmHeader h{};
    HashSite hash[2];
    vector<SubwordEntry> lut;
    uint64_t lut_tag, table_tag;
    Tables(const fs::path &egm, const fs::path &lut_path)
        : file(egm), lut(read_array<SubwordEntry>(lut_path, 1 << 24)) {
        require(file.size >= sizeof(h), "truncated EGM");
        h = field<EgmHeader>(file.p);
        require(!std::memcmp(h.magic, "EPCAEGM1", 8) && h.version == 1 && h.header_bytes == sizeof(h) &&
                    h.sites == 2 && h.heads == TableHeads && h.width && h.width <= 4096 &&
                    h.width % 32 == 0 && h.group_size == 32 && h.donor_base > h.pad_id &&
                    h.donor_base <= 1 << 24 && h.layer_ids[0] != h.layer_ids[1],
                "invalid EGM manifest");
        uint64_t bytes = sizeof(h), rows[2]{};
        uint32_t last = 0;
        for (int s = 0; s < 2; ++s) {
            hash[s] = HashSite::from(h, s);
            for (uint32_t n : h.prime[s]) {
                require(n > last && prime(n), "invalid head prime");
                rows[s] += n;
                last = n;
            }
            for (uint64_t m : h.multiplier[s])
                require(m % 2 == 1, "invalid multiplier");
            require(h.data_offset[s] == bytes, "FP8 offset");
            bytes += rows[s] * h.width;
        }
        for (int s = 0; s < 2; ++s) {
            require(h.scale_offset[s] == bytes, "UE8M0 offset");
            bytes += rows[s] * (h.width / 32);
        }
        require(file.size == bytes, "EGM plane length mismatch");
        for (const auto &e : lut) {
            require((e.flags == EPCA_BARRIER && e.count == 0) ||
                        (e.flags == EPCA_COMPLETE_UTF8 && e.count >= 1 && e.count <= 4),
                    "invalid LUT entry");
            for (int j = 0; j < e.count; ++j)
                require(subword(e, j) < h.donor_base, "invalid canonical ID");
        }
        lut_tag = tag(lut.data(), lut.size() * sizeof(SubwordEntry));
        table_tag = tag(&h, sizeof(h));
    }
    int site_dim() const { return TableHeads * h.width; }
    Rows select(const int *tokens, int start, int n, int prompt = 0, const int *parents = nullptr) const {
        Rows rows;
        for (int t = 0; t < n; ++t) {
            auto x = suffix(lut.data(), int(lut.size()), tokens, start + t, h.pad_id, start, parents);
            x.keep = x.keep && (!prompt || start + t < prompt);
            rows.suffixes.push_back(x);
            rows.live.push_back(x.keep);
        }
        return rows;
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
    Projector(const M f[2], const M wk[2], int shards) {
        require(valid_shards(shards), "shards must be 1, 2, 4 or 8");
        int devices = 0;
        CU(cudaGetDeviceCount(&devices));
        require(devices > 0, "no CUDA devices");
        heads = TableHeads / shards;
        key_size = wk[0].r == K / 2 ? K : J;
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
            if (key_size == K)
                place(p.keys, s * K / 2, mm(e, part.wk[s], false, true));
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

inline void check_pair(const SequenceHeader &seq, const Tables &tab) {
    require(((!std::memcmp(seq.magic, "EPCASEQ1", 8) && seq.version == 1) ||
             (!std::memcmp(seq.magic, "EPCASEQ3", 8) && seq.version == 3 &&
              seq.tap_layer < (seq.reserved & 65535) && (seq.reserved & 65535) < (seq.reserved >> 16))) &&
                seq.vocab >= 2 && seq.vocab <= 1 << 24 && seq.hidden && seq.hidden <= 65536 &&
                seq.special_base > 0 && seq.special_base <= seq.vocab && seq.target_base > 0 &&
                seq.target_base <= seq.vocab && tab.h.donor_base == seq.donor_base &&
                tab.lut.size() <= seq.vocab && seq.table_tag == tab.table_tag && seq.lut_tag == tab.lut_tag,
            "cache / table / LUT mismatch");
}
inline EpcaManifest manifest(const SequenceHeader &seq, int e, int shards, float cap = 0, bool v32 = false,
                             bool order = false) {
    EpcaManifest m{};
    std::memcpy(m.magic, "EPCAW001", 8);
    m.version = 1;
    m.header_bytes = sizeof(EpcaHeader);
    m.tensor_count = EPCA_TENSOR_COUNT;
    if (seq.version == 3) {
        std::memcpy(m.magic, "EPCAW031", 8);
        m.version = 31;
        m.tensor_count = cap ? EPCA_TENSORS_PR : EPCA_TENSORS_P;
        if (v32) {
            std::memcpy(m.magic, "EPCAW032", 8);
            m.version = 32;
            m.tensor_count = order ? EPCA_TENSORS_PRL_ORDER : EPCA_TENSORS_PRL;
        }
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
    m.value_hidden = K;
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
inline uint64_t layout(EpcaHeader &header, rt::Weights &w, bool exporting) {
    auto &m = header.manifest;
    bool v32 = m.version == 32, multi = m.version == 31 || v32;
    bool order = v32 && m.tensor_count == EPCA_TENSORS_PRL_ORDER;
    bool full = v32 || m.tensor_count == EPCA_TENSORS_PR;
    if (multi)
        require(!std::memcmp(m.magic, v32 ? "EPCAW032" : "EPCAW031", 8) && m.flags == EPCA_PROMPT_BANK &&
                    (v32 ? (order || m.tensor_count == EPCA_TENSORS_PRL)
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
                    w.order_gate == order, "adapter architecture mismatch");
    w.ecphoric = v32;
    w.order_gate = order;
    w.multi = multi;
    w.reasoning = full;
    require(m.header_bytes == sizeof(header) && m.hidden > 0 && m.hidden <= 65536 && m.vocab > 1 &&
                m.vocab <= 1 << 24 && m.special_base > 0 && m.special_base <= m.vocab && m.site_dim > 0 &&
                m.site_dim <= 24 * 4096 && m.site_dim % 768 == 0 && m.heads == A && m.width == B &&
                m.value_hidden == K && m.buckets == Buckets && m.nonlocal_heads == Nonlocal &&
                m.target_base > 0 && m.target_base <= m.vocab && m.donor_base > 0 &&
                m.donor_base <= 1 << 24 && valid_shards(m.shards) && m.flags <= EPCA_PROMPT_BANK &&
                m.rms_eps == Eps && m.folded_scale == Folded,
            "invalid EPCA manifest");
    profile(m).validate();
    uint32_t h = m.hidden, e = m.site_dim;
    uint32_t dims[EPCA_TENSORS_PRL_ORDER][2] = {
        {K, e}, {J, e}, {K, e},       {J, e}, {J, h}, {1, J}, {J, h},
        {1, J}, {1, J}, {A, Buckets}, {A, B}, {1, A}, {K, J}, {J, K},
        {A, h}, {1, A}, {h, J},       {J, h}, {J, h}, {J, h}, {1, J},
        {A, h}, {1, A}, {A, Buckets}, {A, B}, {1, A}, {A, h}, {1, A},
        {1, J}, {J, J}, {1, J},       {1, A}, {1, 1}, {1, 6}};
    uint64_t off = sizeof(header);
    int i = 0;
    for (auto [name, t] : w.tensors()) {
        EpcaTensor desc{};
        std::memcpy(desc.name, name, std::strlen(name));
        desc.rows = dims[i][0];
        desc.cols = dims[i][1];
        desc.byte_offset = off;
        desc.byte_size = 4ull * desc.rows * desc.cols;
        if (exporting) {
            require(unsigned(t->r) == desc.rows && unsigned(t->c) == desc.cols,
                    string("export shape ") + name);
            header.tensors[i] = desc;
        } else
            require(!std::memcmp(&header.tensors[i], &desc, sizeof(desc)),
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
inline rt::Weights load(const fs::path &path, EpcaManifest &m) {
    std::ifstream f(path, std::ios::binary);
    EpcaHeader h{};
    read_exact(f, &h);
    rt::Weights weights;
    require(layout(h, weights, false) == fs::file_size(path), "EPCA payload size mismatch");
    m = h.manifest;
    int i = 0;
    for (auto [name, t] : weights.tensors()) {
        auto d = h.tensors[i++];
        vector<float> values(d.byte_size / 4);
        read_exact(f, values.data(), values.size());
        for (float x : values)
            if (!std::isfinite(x))
                throw std::runtime_error(string("nonfinite ") + name);
        *t = M(d.rows, d.cols, values);
    }
    return weights;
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
    rt::Snapshot snapshot() const { return bank.snapshot(ids); }
    int restore(const rt::Snapshot &saved, const vector<int> &prompt) {
        int n = bank.restore(saved, prompt);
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
        bank.commit(accepted, path);
        for (int i = 0; i < int(path.size()); ++i)
            ids[start + i] = ids[start + path[i]];
        ids.resize(length());
        parents.clear();
        tree = {};
    }
};
} // namespace epca
