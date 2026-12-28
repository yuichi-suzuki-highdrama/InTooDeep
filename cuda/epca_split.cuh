#pragma once
// Shared host views over EPCASEQ caches. Mappings own the document planes.
struct Doc {
    int n, prompt;
    const int *tokens;
    const float *weights, *tap, *hidden;
#ifdef __CUDACC__
    M final_state() const {
        M x(n, width);
        CU(cudaMemcpy(x.p, hidden, x.count * 4, cudaMemcpyHostToDevice));
        return x;
    }
#endif
    int width;
    bool cot = false;
};

struct Corpus {
    Mapping file;
    SequenceHeader h{};
    vector<Doc> docs;
    Corpus(const fs::path &path, const Tables &t) : Corpus(path, &t, t.lut_tag) {}
    explicit Corpus(const fs::path &path, const Tables *tables, uint64_t lut_tag) : file(path) {
        require(file.size >= sizeof(h), "truncated sequence cache");
        h = field<SequenceHeader>(file.p);
        if (tables)
            check_pair(h, *tables);
        else
            require(!memcmp(h.magic, "EPCASEQ3", 8) && h.version == 3 && h.hidden && h.hidden <= 65536 &&
                    h.vocab <= (1 << 24) && h.lut_tag == lut_tag, "invalid cache or LUT");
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
                require(std::isfinite(weights[i]) && weights[i] >= 0, "invalid CE weight");
            docs.push_back({n, prompt, ids, weights, tap, tap + h.version * n * h.hidden, int(h.hidden)});
            off += bytes;
        }
        require(!docs.empty(), "empty sequence cache");
    }
};

struct FitIndex {
    int opening, closing;
    set<vector<int>> exact, canonical;
    set<array<int, 16>> held;
    bool admit(const Doc &d, const vector<SubwordEntry> &lut, int special, bool lock, bool validation) {
        vector<int> ids(d.tokens, d.tokens + d.n + 1), normalized;
        bool fresh = exact.insert(ids).second;
        for (auto it = ids.begin(); it != ids.end(); ++it) {
            int id = *it;
            if (id == opening) {
                auto close = find(next(it), ids.end(), closing);
                if (close != ids.end()) {
                    it = close;
                    continue;
                }
            }
            if (id >= special)
                continue;
            if (id < lut.size() && lut[id].count) {
                auto &entry = lut[id];
                for (int j = 0; j < entry.count; ++j)
                    normalized.push_back(subword(entry, j));
            } else
                normalized.push_back(-id - 1);
        }
        bool unique = normalized.empty() || canonical.insert(normalized).second;
        if (!lock && !(fresh && unique)) return false;
        if (validation || !lock)
            for (auto stream : {&ids, &normalized})
                for (size_t j = 16; j <= stream->size(); ++j) {
                    array<int, 16> span;
                    copy_n(stream->data() + j - 16, 16, span.begin());
                    if (validation)
                        held.insert(span);
                    else if (held.contains(span))
                        return false;
                }
        return true;
    }
    void add(const Doc &d, const Tables &tables, int special, bool lock, bool validation) {
        require(admit(d, tables.lut, special, lock, validation), "duplicated Fit or locked document or held-out span in Fit document");
    }
};

uint32_t doc_bucket(int doc) {
    uint32_t x = uint32_t(doc) + 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    return x ^ (x >> 16);
}
bool calibration_doc(int doc) {
    return (doc_bucket(doc) & 7u) == 0;
}

using Sources = vector<pair<fs::path, bool>>;
struct Splits {
    vector<unique_ptr<Corpus>> files;
    vector<Doc> cal, val;
    Splits(Corpus &primary, const fs::path &root, const Sources &extra, const vector<SubwordEntry> &lut,
           int opening, int closing) {
        require(primary.h.version == 3, "v40 requires EPCASEQ3");
        FitIndex lock{opening, closing};
        auto load_docs = [&](const fs::path &file) -> const vector<Doc> & {
            auto &src = files.emplace_back(make_unique<Corpus>(file, nullptr, primary.h.lut_tag));
            require(!memcmp(&src->h, &primary.h, sizeof(primary.h)), "mismatched split");
            return src->docs;
        };
        auto hold = [&](Doc d, vector<Doc> *dst) {
            lock.admit(d, lut, primary.h.special_base, true, true);
            d.cot = d.prompt && d.prompt <= d.n;
            if (dst) dst->push_back(d);
        };
        // Complete pass one across ALL sources before admitting primary Fit.
        for (auto d : load_docs(root / "val/sequences.bin")) hold(d, &val);
        auto cal_file = root / "cal/sequences.bin";
        bool explicit_cal = fs::exists(cal_file);
        if (explicit_cal)
            for (auto d : load_docs(cal_file)) hold(d, &cal);
        else {
            // Older two-way caches have no document IDs. Use stable primary row ordinals.
            for (int i = 0; i < int(primary.docs.size()); ++i)
                if (calibration_doc(i)) hold(primary.docs[i], &cal);
            if (cal.empty() && primary.docs.size() > 1) hold(primary.docs.back(), &cal);
        }
        for (auto &[path, cot] : extra) {
            auto dir = fs::is_directory(path) ? path : path.parent_path();
            require(dir.filename() != "cal" && dir.filename() != "val", "held-out Fit source");
            for (auto part : {"cal", "val"}) {
                auto file = dir / part / "sequences.bin";
                if (fs::exists(file))
                    for (auto d : load_docs(file)) hold(d, nullptr);
            }
        }
        vector<Doc> fit;
        auto admit = [&](Doc d, bool cot) {
            if (!lock.admit(d, lut, primary.h.special_base, false, false)) return;
            require(!cot || (d.prompt && d.prompt <= d.n), "missing reasoning prompt");
            d.cot = cot || (d.prompt && d.prompt <= d.n);
            fit.push_back(d);
        };
        for (auto d : primary.docs) admit(d, false);
        for (auto &[path, cot] : extra)
            for (auto d : load_docs(fs::is_directory(path) ? path / "sequences.bin" : path)) admit(d, cot);
        require(!fit.empty(), "no admitted Fit documents");
        primary.docs.swap(fit);
    }
};
