#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "engram_bpe_lut.cuh"
#include <cstring>
#include <memory>
#include <set>
#include <vector>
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

inline fs::path adapter_file(fs::path path) {
    if (!fs::is_directory(path)) return path;
    fs::path found;
    for (auto &f : fs::directory_iterator(path))
        if (f.path().extension() == ".epca") {
            require(found.empty(), "ambiguous adapter directory");
            found = f.path();
        }
    require(!found.empty(), "no .epca in import directory");
    return found;
}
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

inline bool prime(uint32_t n) {
    if (n < 2)
        return false;
    for (uint32_t i = 2; i <= n / i; ++i)
        if (n % i == 0)
            return false;
    return true;
}

// Each rank owns one head per order. Hash exactly the packed F/W_K
// columns used by that rank, independently of the training device count.
inline vector<float> rank_projection(const Mapping &file, int rank, uint64_t table_tag, int width) {
    require(file.size >= sizeof(EpcaHeader) && unsigned(rank) < 8, "bad projection");
    auto h = field<EpcaHeader>(file.p);
    auto &m = h.manifest;
    require((!memcmp(m.magic,"EPCAW032",8) || !memcmp(m.magic,"EPCAW033",8)) &&
            m.site_dim == 24 * width && m.table_tag == table_tag, "projection table mismatch");
    vector<float> out;
    out.reserve(2 * (K + J) * 3 * width);
    uint64_t off = sizeof(h);
    for (int i = 0; i < 4; ++i) {
        auto d = h.tensors[i];
        require(d.rows == (i % 2 ? J : K) && d.cols == m.site_dim && d.byte_offset == off &&
                d.byte_size == 4ull * d.rows * d.cols && (off += d.byte_size) <= file.size, "bad projection dimensions");
        auto p = reinterpret_cast<const float *>(file.p + d.byte_offset);
        for (unsigned row = 0; row < d.rows; ++row)
            for (int j = 0; j < 3; ++j) {
                auto a = p + row * d.cols + (8 * j + rank) * width;
                out.insert(out.end(), a, a + width);
            }
    }
    return out;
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
    Tables(const fs::path &egm, const fs::path &lut_path = {})
        : file(egm), lut(lut_path.empty() ? vector<SubwordEntry>{} : read_array<SubwordEntry>(lut_path, 1 << 24)) {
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
            rows.live.push_back(x.keep ? x.length : 0);
        }
        return rows;
    }
};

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
} // namespace epca
