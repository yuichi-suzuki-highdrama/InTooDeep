// Host only. Shares the file mappings and wire validation with the trainer.
#include "epca_host.cuh"
#include <iostream>
#include <map>
namespace epca::fit {
using namespace std;
#include "epca_split.cuh"

struct Args {
    string mode;
    Sources paths;
    int opening = 120029, closing = 120030, pad = 2;
    fs::path dir = ".", meta, tables, model, lut;
    int limit = 16384, minimum = 2, rank = -1;
    Args(int argc, char **argv) {
        require(argc >= 2, "select --extract-cues, --project-shard or --merge-shards");
        mode = argv[1];
        string primary;
        for (int i = 2; i < argc; i += 2) {
            require(i + 1 < argc, "missing argument");
            string arg = argv[i], v = argv[i + 1];
            auto number = [&] {
                size_t n;
                int x = stoi(v, &n);
                require(n == v.size(), "bad integer");
                return x;
            };
            if (arg == "--think-open") opening = number();
            else if (arg == "--think-close") closing = number();
            else if (arg == "--pad-id") pad = number();
            else if (arg == "--prefix" || arg == "--cache") {
                require(primary.empty(), "duplicate primary");
                primary = v;
            } else if (arg == "--fit-prefix" || arg == "--cot-fit-prefix")
                paths.emplace_back(v, arg == "--cot-fit-prefix");
            else if (arg == "--max-cues")
                limit = number();
            else if (arg == "--min-doc-freq")
                minimum = number();
            else if (arg == "--out-dir")
                dir = v;
            else if (arg == "--lut")
                lut = v;
            else if (arg == "--cues-meta")
                meta = v;
            else if (arg == "--rank")
                rank = number();
            else if (arg == "--tables")
                tables = v;
            else if (arg == "--rank-file" || arg == "--import-v33" || arg == "--import-v32")
                model = v;
            else
                throw runtime_error("unknown " + arg);
        }
        require(limit > 0 && limit <= MaxCues && minimum >= 1, "invalid cue limits");
        if (mode == "--extract-cues") {
            require(!primary.empty() && !lut.empty(), "need --prefix and --lut");
            paths.insert(paths.begin(), {primary, false});
        }
        fs::create_directories(dir);
        if (meta.empty())
            meta = dir / "cues_meta.bin";
    }
    fs::path shard(int i) const { return dir / ("cue_shard_r" + to_string(i) + ".bin"); }
};
struct Inventory {
    CueHeader h{};
    vector<Cue> cues;
    vector<float> packed;
    void write(fs::path path, const char *magic) {
        memcpy(h.magic, magic, 8);
        h.count = uint32_t(cues.size());
        ofstream out(path, ios::binary);
        out.exceptions(ios::failbit | ios::badbit);
        out.write((char *)&h, sizeof(h)).write((char *)cues.data(), 20 * h.count);
        if (!packed.empty())
            out.write((char *)packed.data(), packed.size() * 4);
        out.close();
        cout << path << " " << h.count << " cues\n";
    }
    void read(fs::path path, int rank = -1) {
        ifstream in(path, ios::binary);
        in.exceptions(ios::failbit | ios::badbit);
        in.read((char *)&h, sizeof(h));
        require(!memcmp(h.magic, rank < 0 ? "EPCAMET1" : "EPCASHD1", 8) && h.rank == uint32_t(rank) &&
                    h.count <= MaxCues && h.count &&
                    fs::file_size(path) == sizeof(h) + h.count * (20ull + (rank < 0 ? 0 : 8192)),
                "invalid cue file");
        cues.resize(h.count);
        in.read((char *)cues.data(), 20 * h.count);
        if (rank >= 0) {
            packed.resize(h.count * 2048);
            in.read((char *)packed.data(), packed.size() * 4);
        }
    }
};
void extract(const Args &o) {
    auto lut = read_array<SubwordEntry>(o.lut, 1 << 24);
    auto primary = o.paths.front().first;
    auto file = fs::is_directory(primary) ? primary / "sequences.bin" : primary;
    Inventory x;
    x.h.rank = UINT32_MAX;
    x.h.lut_hash = tag(lut.data(), lut.size() * 16);
    Corpus data(file, nullptr, x.h.lut_hash);
    int pad = o.pad, base = data.h.donor_base;
    require(base > 0 && base <= (1<<24) && unsigned(pad) < base, "invalid pad or donor base");
    for (auto &e : lut) {
        require((e.flags == EPCA_BARRIER && !e.count) ||
                (e.flags == EPCA_COMPLETE_UTF8 && e.count && e.count <= 4), "invalid LUT");
        for (int i = 0; i < e.count; ++i) require(subword(e,i) < base, "bad canonical ID");
    }
    Splits split(data, file.parent_path(), Sources(o.paths.begin()+1, o.paths.end()), lut, o.opening, o.closing);
    map<Gram, uint32_t> df;
    for (auto &d : data.docs) {
        set<Gram> unique;
        for (int i = 0; i <= d.n; ++i)
            cue_suffixes(suffix(lut.data(), int(lut.size()), d.tokens, i, pad), pad, base,
                         [&](Gram g){ unique.insert(g); });
        for (auto g : unique) ++df[g];
    }
    for (auto &[g, n] : df)
        if (n >= unsigned(o.minimum))
            x.cues.push_back({g, n});
    auto weight = [=](Cue a) { return uint64_t(a.df) * specificity(a.gram, pad, base); };
    sort(x.cues.begin(), x.cues.end(),
         [&](Cue a, Cue b) { return weight(a) == weight(b) ? a.gram < b.gram : weight(a) > weight(b); });
    if (x.cues.size() > size_t(o.limit))
        x.cues.resize(o.limit);
    require(!x.cues.empty(), "no eligible Fit cues");
    x.write(o.meta, "EPCAMET1");
}
// Same lane order, explicitly rounded FMAs and XOR butterfly as the CUDA cue projection.
float dot(const float *x, const float *w, int width) {
    float lane[32]{};
    for (int b = 0; b < width; b += 128)
        for (int j = 0; j < 4; j++)
            for (int l = 0; l < 32; l++) {
                int i = b + 4 * l + j;
                if (i < width) lane[l] = fmaf(x[i], w[i], lane[l]);
            }
    for (int d = 16; d; d /= 2)
        for (int l = 0; l < d; l++)
            lane[l] += lane[l + d];
    return lane[0];
}
void project(const Args &o) {
    require(unsigned(o.rank) < 8 && !o.model.empty() && !o.tables.empty(),
            "need --rank, --tables and --import-v33 or --import-v32");
    Inventory x;
    x.read(o.meta);
    x.h.rank = o.rank;
    Tables t(fs::is_directory(o.tables) ? o.tables / "donor.egm" : o.tables);
    int width = t.h.width, cols = 3 * width;
    auto path = adapter_file(o.model);
    Mapping model(path);
    auto w = model.size == 2ull * 768 * cols * 4 && memcmp(model.p, "EPCAW0", 6)
        ? read_array<float>(path, model.size / 4) : rank_projection(model, o.rank, t.table_tag, width);
    x.h.weights[o.rank] = tag(w.data(), w.size() * 4);
    x.packed.resize(x.h.count * 2048);
    vector<float> v(cols);
    for (int s = 0; s < 2; s++) {
        for (unsigned r = 0; r < 2 * x.h.count; r++) {
            auto gram = cue_row(x.cues[r % x.h.count].gram);
            for (int j = 0; j < 3; ++j) {
                auto row = t.hash[s].row(gram, o.rank + 8 * j, r >= x.h.count);
                auto data = t.file.p + t.h.data_offset[s] + row * width;
                auto scale = t.file.p + t.h.scale_offset[s] + row * (width / 32);
                for (int l = 0; l < width; ++l) v[j * width + l] = dequant(data[l], scale[l/32]);
            }
            auto dst = x.packed.data() + r * 1024;
            for (int j = 0; j < 768; j++) {
                float z = dot(v.data(), w.data() + (s * 768 + j) * cols, cols);
                if (!isfinite(z))
                    throw runtime_error("nonfinite cue");
                if (j < 256)
                    dst[s * 256 + j] = z;
                else if (!s)
                    dst[j + 256] = z;
                else
                    dst[j + 256] += z;
            }
        }
    }
    x.write(o.shard(o.rank), "EPCASHD1");
}
void merge(const Args &o) {
    Inventory sum;
    sum.read(o.meta);
    sum.packed.resize(sum.h.count * 2048);
    for (int r = 0; r < 8; r++) {
        Inventory x;
        x.read(o.shard(r), r);
        require(x.h.lut_hash == sum.h.lut_hash && x.h.count == sum.h.count &&
                    !memcmp(x.cues.data(), sum.cues.data(), 20 * x.h.count),
                "mismatched cue shards");
        sum.h.weights[r] = x.h.weights[r];
        for (size_t j = 0; j < x.packed.size(); j++)
            sum.packed[j] += x.packed[j];
    }
    require(all_of(sum.packed.begin(),sum.packed.end(),[](float v){return isfinite(v);}), "nonfinite merged cue");
    sum.write(o.dir / "cue_inventory.bin", "EPCACUE1");
}
} // namespace epca::fit
int main(int argc, char **argv) {
    try {
        epca::fit::Args args(argc, argv);
        if (args.mode == "--extract-cues")
            epca::fit::extract(args);
        else if (args.mode == "--project-shard")
            epca::fit::project(args);
        else if (args.mode == "--merge-shards")
            epca::fit::merge(args);
        else
            throw std::runtime_error("unknown mode");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}