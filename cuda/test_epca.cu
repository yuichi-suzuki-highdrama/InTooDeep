// Model-independent GPU tests. Exercise the actual exporter, reader and
// training forward pass against the standalone inference kernels.
#define EPCA_TEST
#include "epca_train.cu"
#include <chrono>

namespace epca::tests {
using namespace std;
using namespace fit;
constexpr int H = 128, V = 157, Special = 143, Width = 32, E = TableHeads * Width;
float worst = 0;
void close_enough(const vector<float> &a, const vector<float> &b, string name, float eps = 1e-4f) {
    require(a.size() == b.size(), name + " length");
    for (size_t i = 0; i < a.size(); ++i) {
        float error = abs(a[i] - b[i]);
        if (!(error < eps))
            throw runtime_error(name + " index " + to_string(i) + " error=" + to_string(error));
        worst = max(worst, error);
    }
}
template <class T> void tap_test() {
    constexpr int n = 9;
    auto raw = normal(n, 4 * H, .8f).cpu();
    vector<T> values(raw.begin(), raw.end());
    Device<T> source(values);
    M tap(n, H);
    rt::mean4<<<n, 256>>>(source.p, tap.p, H);
    auto after = source.cpu();
    require(!memcmp(after.data(), values.data(), values.size() * sizeof(T)), "tap modified the residual");
    auto result = tap.cpu();
    for (int t = 0; t < n; ++t)
        for (int j = 0; j < H; ++j) {
            auto x = values.data() + t * 4 * H + j;
            float want = .25f * (float(x[0]) + float(x[H]) + float(x[2 * H]) + float(x[3 * H]));
            require(want == result[t * H + j], "mean4 value");
        }
}

SubwordEntry entry(initializer_list<uint32_t> ids) {
    SubwordEntry e{};
    e.flags = ids.size() ? EPCA_COMPLETE_UTF8 : EPCA_BARRIER;
    for (uint32_t id : ids) {
        memcpy(e.ids + 3 * e.count, &id, 3);
        ++e.count;
    }
    return e;
}

void test_suffix() {
    // Whole characters may expand to several donor bytes. A target token
    // containing an incomplete character blocks traversal into the past.
    vector<SubwordEntry> lut{entry({}), entry({66051, 17}), entry({90000}), entry({31, 32, 33}),
                             entry({7})};
    vector<int> tokens{1, 0, 2, 1, 4, 3, 2, 1, 4, 2};
    vector<int> parents{-1, 0, 0, 2, 1, 3};
    int prefix = 4;
    Device<int> ids(tokens), tree(parents);
    Device<SubwordEntry> d(lut);
    Device<Suffix> out(tokens.size());
    build_suffixes<<<1, 32>>>(d.p, int(lut.size()), ids.p, 0, nullptr, int(tokens.size()), 2, out.p);
    auto linear = out.cpu();
    require(!linear[1].keep && linear[2].id[0] == 90000 && linear[2].id[1] == 2, "UTF-8 barrier");
    require(linear[3].id[0] == 17 && linear[3].id[1] == 66051 && linear[3].id[2] == 90000 &&
                linear[3].id[3] == 2,
            "24-bit suffix order");
    require(linear[5].id[0] == 33 && linear[5].id[3] == 7, "four-ID truncation");
    build_suffixes<<<1, 32>>>(d.p, int(lut.size()), ids.p, prefix, tree.p, int(parents.size()), 2, out.p);
    auto branches = out.cpu();
    for (int node = 0; node < int(parents.size()); ++node) {
        vector<int> path(tokens.begin(), tokens.begin() + prefix), tail;
        for (int j = node; j >= 0; j = parents[j])
            tail.push_back(tokens[prefix + j]);
        path.insert(path.end(), tail.rbegin(), tail.rend());
        Suffix expected = suffix(lut.data(), int(lut.size()), path.data(), int(path.size()) - 1, 2);
        require(expected.keep == branches[node].keep && !memcmp(expected.id, branches[node].id, 16),
                "tree suffix");
    }
    int invalid = -1;
    require(!suffix(lut.data(), int(lut.size()), &invalid, 0, 2).keep, "invalid ID accepted");
    cout << "PASS UTF-8 barrier, subword truncation, linear and speculative suffixes\n";
}

// Exercise the production grid-stride loop without allocating billions of floats.
__global__ void stride_probe(size_t n, size_t *last) {
    EACH(i, n) {
        static_assert(sizeof(i) == 8);
        if (i == n - 1)
            *last = i;
    }
}
void test_stride() {
    M shape;
    shape.r = 18000;
    shape.c = 120832;
    size_t n = shape.size();
    require(n == 18000ull * 120832 && n > INT_MAX, "prefill size overflow");
    Device<size_t> last(1);
    CU(cudaMemsetAsync(last.p, 0, sizeof(size_t)));
    stride_probe<<<blocks(n), 256>>>(n, last.p);
    require(last.cpu()[0] == n - 1, "grid stride truncated");
    cout << "PASS 64-bit prefill stride and element count\n";
}

void test_plan() {
    rt::Weights w;
    w.reasoning = true;
    rt::Runtime bank(w, 8, Special);
    bank.begin({0.f}); // Stage without model projections.
    auto reject = [&](vector<rt::Recall> plan) {
        try {
            bank.set_plan(plan);
        } catch (const runtime_error &) {
            return;
        }
        throw runtime_error("invalid plan accepted");
    };
    rt::Recall r;
    r.count = 1;
    r.cap = .25f;
    reject({r});
    bank.stage(2, {}, {}, nullptr);
    reject({r});
    reject({r, r, r});
    for (int count : {-1, 65}) {
        auto bad = r;
        bad.count = count;
        reject({r, bad});
    }
    for (int row : {-1, 1, 2, 8}) {
        auto bad = r;
        bad.count = 2;
        bad.rows[1] = row;
        reject({bad, r});
    }
    r.count = 64;
    bank.set_plan({r, r});
    require(bank.has_recall && bank.plan.count == 2, "valid plan rejected");
    bank.commit(1);
    require(!bank.has_recall && !bank.plan.p, "commit retained plan");
    bank.stage(4, {}, {}, nullptr);
    require(!bank.plan.p, "larger batch inherited plan");
    r.rows[0] = 1;
    bank.set_plan(vector<rt::Recall>(4, r));
    bank.commit(0);
    require(!bank.has_recall && !bank.plan.p, "rollback retained plan");
    bank.stage(1, {}, {}, nullptr);
    bank.set_plan({r});
    bank.begin();
    require(!bank.has_recall && !bank.plan.p && !bank.pending, "reset retained plan");
    cout << "PASS invalid set_plan rejection, commit, rollback and reset\n";
}

void test_gate() {
    constexpr int n = 9;
    vector<float> base(n * V, -9), margins{0, 1, 1.4f, 1.9f, 2.4f, 3, 5, 0, 0};
    for (int t = 0; t < n; ++t) {
        base[t * V + 1] = margins[t];
        base[t * V + V - 1] = 0;
        base[t * V + Special + 1] = -0.f;
    }
    base[7 * V + Special] = .25f; // special winner, short margin
    base[8 * V + 2] = .1f;        // two leading entries in the same shard
    for (int s : {1, 2, 4, 8}) {
        M z(n, V, base), gate(n, 1);
        rt::Profile cfg{};
        int active = rt::open(z, s, Special, cfg, gate);
        require(active == 5, "wrong number of open rows");
        auto got = gate.cpu();
        close_enough(got, {1, 1, 1, .5f, 0, 0, 0, 0, 1}, "margin ramp", 1e-6f);
        M dh = constant(n, H, -1);
        rt::scale_delta<<<blocks(dh.size()), 256>>>(dh.p, gate.p, dh.size(), H);
        auto hidden = dh.cpu();
        M delta = constant(n, V, 1);
        rt::add_logits<<<blocks(z.size()), 256>>>(z.p, delta.p, gate.p, z.size(), V, Special);
        auto after = z.cpu();
        for (int i = 0; i < n * V; ++i) {
            if (!got[i / V] || i % V >= Special)
                require(bit_cast<uint32_t>(after[i]) == bit_cast<uint32_t>(base[i]),
                        "protected logit changed");
            else
                require(after[i] == base[i] + 1, "normal logit untouched");
        }
        for (int i = 0; i < n * H; ++i)
            if (!got[i / H])
                require(bit_cast<uint32_t>(hidden[i]) == 0, "expected +0.0 delta");
        require(rt::open(z, s, Special, {0.f}, gate) == 0, "disabled gate");
        require(rt::open(z.view(4, V, 4 * V), s, Special, cfg, gate.view(4, 1)) == 0, "all closed gate");
    }
    require(!valid_shards(3) && !valid_shards(0), "invalid shards accepted");
    cout << "PASS hard cutoff, ramp, ties, special columns, bit-exact abstention, shards 1/2/4/8\n";
}

struct Fixture {
    fs::path dir = fs::temp_directory_path() /
                   ("epca-test-" + to_string(chrono::steady_clock::now().time_since_epoch().count()));
    EgmHeader header{};
    vector<SubwordEntry> lut;
    Fixture() {
        require(fs::create_directory(dir), "create test directory");
        for (int id = 0; id < V; ++id)
            lut.push_back(id == 0 || id >= Special ? entry({})
                                                   : entry({uint32_t(id + 9), uint32_t(66000 + id)}));
        ofstream l(dir / "lut.bin", ios::binary);
        l.write((const char *)lut.data(), lut.size() * 16);
        l.close();
        auto &h = header;
        memcpy(h.magic, "EPCAEGM1", 8);
        h.version = 1;
        h.header_bytes = sizeof(h);
        h.sites = 2;
        h.heads = 24;
        h.width = Width;
        h.group_size = 32;
        h.donor_base = EPCA_DONOR_BASE;
        h.pad_id = 2;
        h.layer_ids[0] = 1;
        h.layer_ids[1] = 14;
        uint64_t recipe[2][4] = {
            {76632096046245ULL, 4839876093313ULL, 35959672319349ULL, 73987337458391ULL},
            {67716810739261ULL, 51510806800915ULL, 30921347202721ULL, 82619226485591ULL}};
        memcpy(h.multiplier, recipe, sizeof(recipe));
        unsigned p = 17;
        size_t rows[2]{};
        for (int s = 0; s < 2; ++s)
            for (auto &v : h.prime[s]) {
                while (!prime(p))
                    ++p;
                rows[s] += v = p++;
            }
        size_t off = sizeof(h);
        for (int s = 0; s < 2; ++s) {
            h.data_offset[s] = off;
            off += rows[s] * Width;
        }
        for (int s = 0; s < 2; ++s) {
            h.scale_offset[s] = off;
            off += rows[s];
        }
        vector<Byte> raw(off);
        memcpy(raw.data(), &h, sizeof(h));
        for (size_t i = sizeof(h); i < h.scale_offset[0]; ++i)
            raw[i] = Byte(40 + rng() % 20 + 128 * (rng() % 2));
        for (size_t i = h.scale_offset[0]; i < off; ++i)
            raw[i] = Byte(125 + rng() % 4);
        ofstream f(dir / "donor.egm", ios::binary);
        f.write((const char *)raw.data(), raw.size());
        f.close();
    }
    ~Fixture() {
        error_code ec;
        for (auto name : {"lut.bin", "donor.egm", "model.epca", "bad.epca", "cues.bin"})
            fs::remove(dir / name, ec);
        fs::remove(dir, ec);
    }
};

void test_hash(const Tables &t) {
    // For each head, enumerate every residue and prove the rotation is
    // bijective. The small fixture uses distinct primes for all 48 heads.
    for (auto site : t.hash) {
        for (int h = 0; h < 24; ++h) {
            auto n = site.prime[h];
            vector<bool> seen(n);
            auto test = site;
            test.mul[0] = 1;
            for (uint32_t i = 0; i < n; ++i) {
                Suffix x{{i, 0, 0, 0}, true};
                auto old = test.row(x, h), rot = test.row(x, h, true);
                require(old == test.offset[h] + i && old != rot && rot >= test.offset[h] &&
                            rot < test.offset[h] + n && rot == test.row(x, h, true) &&
                            !seen[rot - test.offset[h]],
                        "derangement");
                seen[rot - test.offset[h]] = true;
            }
        }
    }
    require(dequant(56, 127) == 1.f && dequant(0xb8, 128) == -2.f && dequant(1, 127) == 1.f / 512 &&
                isnan(dequant(127, 127)) && isnan(dequant(0, 255)),
            "E4M3FN/UE8M0");
    cout << "PASS prime-head derangement, deterministic rows and FP8 scales\n";
}

M expand(const Tables &t, const Rows &rows, int site, bool shuffle) {
    // Independent host hash, FP8 expansion and lane indexing. Compare both
    // the fully resident and the out-of-core path to this result.
    int n = int(rows.live.size());
    const auto &h = t.h;
    vector<float> ref(n * E);
    size_t offset = 0;
    for (int head = 0; head < TableHeads; ++head) {
        uint64_t count = h.prime[site][head];
        for (int i = 0; i < n; ++i)
            if (rows.live[i]) {
                uint64_t hash = 0;
                for (int j = 0; j < 2 + head / 8; ++j)
                    hash ^= h.multiplier[site][j] * rows.suffixes[i].id[j];
                uint64_t r = hash % count;
                if (shuffle)
                    r = (r + 1 + (2654435769ULL * (1 + head / 8)) % (count - 1)) % count;
                for (int j = 0; j < Width; ++j) {
                    size_t ix = (r + offset) * Width + j;
                    int byte = t.file.p[h.data_offset[site] + ix],
                        exp = t.file.p[h.scale_offset[site] + ix / 32] - 127;
                    ref[i * E + head * Width + j] =
                        ldexpf(float(8 + (byte & 7)), exp + ((byte >> 3) & 15) - 10) *
                        (byte & 128 ? -1 : 1);
                }
            }
        offset += count;
    }
    Device<Byte> data(offset * Width, t.file.p + h.data_offset[site]),
        scales(offset, t.file.p + h.scale_offset[site]);
    Device<Suffix> suff(rows.suffixes);
    M out(n, E);
    lookup<<<dim3(n, 24), 64>>>(t.hash[site], data.p, scales.p, suff.p, Width, 0, 24, 0, shuffle, out.p);
    require(ref == out.cpu(), "resident lookup");
    require(ref == gather_table(t, rows, site, shuffle, 0, 24).cpu(), "paged lookup");
    return out;
}

void freeze(rt::Weights w) {
    constexpr int n = 67;
    rt::Runtime r(w, n + 16, Special, 1, 1234);
    r.begin();
    M tap = normal(n, H, .5f);
    rt::Projection p{normal(n, J, .6f), normal(n, J, .6f)};
    vector<Byte> live(n, 1);
    live[1] = 0;
    Device<Byte> flags(live);
    r.stage(n, tap, p, flags.p);
    r.commit(n);
    vector<int> ids(n);
    iota(ids.begin(), ids.end(), 0);
    auto saved = r.snapshot(ids);
    require(saved.ids == ids && saved.keep == live, "invalid snapshot");
    r.enter_decode();
    for (float *t : {r.keys.p, r.values.p})
        CU(cudaMemset(t + n * J, 255, 16 * J * 4));
    CU(cudaMemset(r.keep.p + n, 1, 16));
    M query = normal(4, H, .5f), one = constant(4, 1, 1);
    r.stage(4, {}, {}, nullptr);
    auto expected = r.query(query, one).cpu();
    for (float x : expected)
        require(isfinite(x), "decode read poisoned row");
    r.commit(2);
    require(r.written == n && r.committed == n + 2 && r.snapshot(ids).ids.size() == n, "frozen length");
    for (auto plane : {r.keys, r.values})
        for (float v : plane.view(16, J, n * J).cpu())
            require(bit_cast<uint32_t>(v) == 0xffffffffu, "frozen row changed");
    for (auto cfg : {rt::Profile{0}, rt::Profile{1, 2.4f, 1, true}}) {
        r.begin(cfg);
        require(!r.restore(saved, ids), "cache isolation");
    }
    r.begin({Boost});
    auto changed = ids;
    changed[50]++;
    require(r.restore(saved, changed) == 50, "common prefix length");
    r.begin({Boost});
    require(r.restore(saved, ids) == n, "positive-alpha cache sharing");
    require(r.snapshot(ids).keys == saved.keys && r.snapshot(ids).values == saved.values,
            "snapshot contents");
    r.enter_decode();
    r.stage(4, {}, {}, nullptr);
    require(r.query(query, one).cpu() == expected, "snapshot forward parity");
    r.commit(0);
    r.begin();
    auto other = saved;
    other.identity++;
    require(!r.restore(other, ids), "wrong model identity");
    cout << "PASS frozen prompt bank, poisoned decode rows, prefix rollback, sharing and isolation\n";
}

void test_session(const fs::path &root) {
    Session s(root / "model.epca", root / "donor.egm", root / "lut.bin", 32, 2);
    auto cfg = profile(s.settings());
    cfg.prompt_bank = false;
    vector<int> prompt{1, 4, 0, 8, 5}, candidates{11, 12, 13, 14, 15};
    vector<int> parents{-1, 0, 0, 2, 1}, path{0, 2, 3};
    auto x = normal(5, H, .7f), tap = normal(5, H, .4f), head = normal(V, H, .02f);
    CU(cudaMemsetAsync(head.p + Special * H, 0, size_t(V - Special) * H * 4));
    s.begin(cfg);
    s.stage(prompt, tap);
    s.commit(5);
    auto prefix = s.snapshot();
    s.enter_decode();
    s.stage(candidates, tap, parents);
    M logits = mm(x, head, false, true);
    require(s.apply(logits, x, head) > 0, "empty session query");
    bool rejected = false;
    try {
        s.commit(3, {0, 1, 3});
    } catch (const exception &) {
        rejected = true;
    }
    require(rejected && s.length() == 5, "accepted sibling path");
    s.commit(3, path);
    auto branch = s.snapshot();
    require(branch.ids == vector<int>({1, 4, 0, 8, 5, 11, 13, 14}), "committed token history");
    s.begin(cfg);
    require(s.restore(prefix, prompt) == 5, "session restore");
    s.enter_decode();
    for (int slot : path) {
        s.stage({candidates[slot]}, tap.view(1, H, slot * H));
        M q = x.view(1, H, slot * H), z = mm(q, head, false, true);
        s.apply(z, q, head);
        close_enough(z.cpu(), logits.view(1, V, slot * V).cpu(), "file session tree parity");
        s.commit(1);
    }
    auto linear = s.snapshot();
    close_enough(branch.keys, linear.keys, "committed branch keys");
    close_enough(branch.values, linear.values, "committed branch values");
    s.begin({Boost});
    require(s.restore(prefix, prompt) == 5, "session alpha sharing");
    s.enter_decode();
    require(!s.needs_tap(), "decode requested a frozen tap");
    s.stage(candidates, {}, parents);
    s.commit(0);
    require(s.length() == 5 && s.snapshot().keys == prefix.keys, "speculative rollback");
    s.begin({0});
    require(!s.needs_tap() && !s.restore(prefix, prompt), "disabled prefix");
    s.stage(prompt);
    auto before = logits.cpu();
    require(!s.apply(logits, x, head) && before == logits.cpu(), "disabled session modified logits");
    s.commit(5);
    s.begin({1, 2.4f, 1, true});
    require(!s.restore(prefix, prompt), "shuffled prefix");
    s.stage(prompt, tap);
    s.commit(5);
    require(prefix.keys != s.snapshot().keys, "shuffle did not derange the table");
    Session other(root / "model.epca", root / "donor.egm", root / "lut.bin", 32);
    require(!other.restore(prefix, prompt), "snapshot with no explicit model key escaped its session");
    cout << "PASS file-backed CUDA session, branch validation, rollback and prefix ownership\n";
}

void parity(const Fixture &fixture, const Tables &t) {
    constexpr int prompt = 72, nodes = 6, n = prompt + nodes;
    vector<int> parents{-1, 0, 0, 2, 1, 3}, ids(n);
    Device<int> tree(parents);
    for (int i = 0; i < n; ++i)
        ids[i] = (i % 11 == 3) ? 0 : i + 1;
    auto rows = t.select(ids.data(), 0, n);
    auto branch = t.select(ids.data(), prompt, nodes, 0, parents.data());
    copy(branch.suffixes.begin(), branch.suffixes.end(), rows.suffixes.begin() + prompt);
    copy(branch.live.begin(), branch.live.end(), rows.live.begin() + prompt);
    Device<Byte> keep(rows.live);
    Basis basis;
    basis.C = normal(K, H, .04f);
    basis.mean = normal(1, H, .1f);
    basis.P = normal(H, J, .12f);
    for (int s = 0; s < 2; ++s) {
        basis.F[s] = normal(K, E, .025f);
        basis.G[s] = normal(K / 2, E, .03f);
    }
    Model model(false, basis.P);
    model.V2.x = normal(J, K, .045f);
    model.Wg.x = normal(A, H, .03f);
    model.bias.x = normal(A, Buckets, .25f);
    model.sink.x = normal(A, B, .2f);
    auto weights = export_weights(model, basis);
    SequenceHeader seq{};
    seq.hidden = H;
    seq.vocab = V;
    seq.special_base = Special;
    seq.tap_layer = 13;
    seq.target_base = 140;
    seq.donor_base = t.h.donor_base;
    seq.lut_tag = t.lut_tag;
    seq.table_tag = t.table_tag;
    auto meta = manifest(seq, E, 1);
    auto path = fixture.dir / "model.epca";
    save(path, meta, weights);
    EpcaManifest m{};
    auto w = load(path, m);
    require(m.tau_margin == 2.4f && m.alpha == 1.f && m.delta_margin == 1.f && m.folded_scale == .15f,
            "gate settings");
    auto bad = fixture.dir / "bad.epca";
    fs::copy_file(path, bad);
    {
        fstream f(bad, ios::in | ios::out | ios::binary);
        f.seekp(128 + 32);
        f.put(1);
    }
    bool rejected = false;
    try {
        load(bad, m);
    } catch (const exception &) {
        rejected = true;
    }
    require(rejected, "bad tensor offset accepted");
    freeze(w);

    M h = normal(n, H, .6f), tap = normal(n, H, .8f), head = normal(V, H, .03f);
    M centered(n, H, tap.cpu());
    center<<<blocks(centered.size()), 256>>>(centered.p, basis.mean.p, centered.size(), H);
    for (bool control : {false, true}) {
        Batch b;
        b.n = n;
        b.x = h;
        b.ctx = mm(centered, basis.C, false, true);
        b.real = {M(n, J), M(n, K)};
        for (int s = 0; s < 2; ++s) {
            auto e = expand(t, rows, s, control);
            place(b.real.val, s * K, mm(e, basis.F[s], false, true));
            place(b.real.key, s * K / 2, mm(e, basis.G[s], false, true));
        }
        b.y.resize(n);
        for (int i = 0; i < n; ++i)
            b.y[i].keep = float(rows.live[i]);
        b.labels = upload(b.y);
        auto train = model.forward(b, b.real);
        auto ref = train.delta.cpu();
        // Recompute each root-to-leaf path as an independent causal sequence.
        auto slice = [](M x, const vector<int> &indices) {
            M out(int(indices.size()), x.c);
            for (int i = 0; i < out.r; ++i)
                CU(cudaMemcpyAsync(out.p + i * x.c, x.p + indices[i] * x.c, x.c * 4,
                                   cudaMemcpyDeviceToDevice));
            return out;
        };
        for (int node = 0; node < nodes; ++node) {
            vector<int> path_ids(prompt), tail;
            iota(path_ids.begin(), path_ids.end(), 0);
            for (int j = node; j >= 0; j = parents[j])
                tail.push_back(prompt + j);
            path_ids.insert(path_ids.end(), tail.rbegin(), tail.rend());
            Batch a;
            a.n = int(path_ids.size());
            a.labels = slice(b.labels, path_ids);
            a.x = slice(h, path_ids);
            a.ctx = slice(b.ctx, path_ids);
            a.real = {slice(b.real.val, path_ids), slice(b.real.key, path_ids)};
            auto last = model.forward(a, a.real).delta.view(1, H, (a.n - 1) * H).cpu();
            copy(last.begin(), last.end(), ref.begin() + (prompt + node) * H);
        }
        for (int shards : {1, 2, 4, 8}) {
            Projector projector(w.f, w.wk, shards);
            auto projected = projector.apply(t, rows, control);
            rt::Runtime r(w, n, Special, shards);
            r.begin({Daily, 2.4f, 1, control, false});
            auto step = [&](int start, int len, const int *parents_dev) {
                auto x = h.view(len, H, start * H);
                r.stage(len, tap.view(len, H, start * H),
                        {projected.values.view(len, J, start * J), projected.keys.view(len, J, start * J)},
                        keep.p + start);
                auto actual = r.query(x, constant(len, 1, 1), parents_dev).cpu();
                vector<float> expected(ref.begin() + start * H, ref.begin() + (start + len) * H);
                close_enough(actual, expected, "train/runtime hidden parity");
                M base = mm(x, head, false, true);
                auto z = base.cpu(), change = mm(M(len, H, expected), head, false, true).cpu();
                for (int i = 0; i < len; ++i) {
                    auto row = z.begin() + i * V;
                    vector<int> pick(V);
                    iota(pick.begin(), pick.end(), 0);
                    partial_sort(pick.begin(), pick.begin() + 2, pick.end(),
                                 [&](int a, int b) { return row[a] == row[b] ? a < b : row[a] > row[b]; });
                    float g =
                        pick[0] >= Special ? 0.f : clamp(2.4f - (row[pick[0]] - row[pick[1]]), 0.f, 1.f);
                    for (int j = 0; j < Special; ++j)
                        row[j] += g * change[i * V + j];
                }
                require(r.apply(base, x, head, parents_dev) > 0, "no active queries");
                close_enough(base.cpu(), z, "full logits");
            };
            step(0, prompt, nullptr);
            r.commit(prompt);
            r.enter_decode();
            step(prompt, nodes, tree.p);
            close_enough(r.keys.cpu(), train.kn.cpu(), "normalized keys");
            close_enough(r.values.cpu(), train.v.cpu(), "values");
            r.commit(4, {0, 2, 3, 5});
            close_enough(r.keys.view(1, J, (prompt + 3) * J).cpu(), train.kn.view(1, J, (n - 1) * J).cpu(),
                         "tree commit");
            r.begin({Daily, 2.4f, 1, control, false});
            for (int i = 0; i < 9; ++i) {
                step(i, 1, nullptr);
                r.commit(1);
            }
        }
    }
    test_session(fixture.dir);
    cout << "PASS trainer/runtime export, both controls, prefill, decode, tree, commit, max_abs=" << worst
         << '\n';
}

void test_eviction(bool dump) {
    rt::ThinkSelector state;
    EpcaManifest m{};
    m.think_open = 80;
    m.think_close = 81;
    state.advance(80, {}, 0, 2, m, {});
    // Row 1 outranks the rest. All other entries tie on order and peak,
    // so starting the victim search at the oldest row alone is insufficient.
    for (int i = 1; i <= 96; ++i)
        state.advance(7, {{unsigned(i + 2), i == 1 ? 201u : 200u, 2, 2}, true}, i, 2, m, {});
    auto r = state.advance(81, {}, 97, 2, m, {});
    require(r.count == 64, "eviction capacity");
    for (int i = 0; i < r.count; ++i)
        require(r.rows[i] == (i == 63 ? 1 : 96 - i), "eviction age tie-break");
    if (dump) {
        cout << "EVICTION";
        for (int row : r.rows)
            cout << ' ' << row;
        cout << '\n';
    }
    cout << "PASS 96-entry eviction tie-break\n";
}

void test_selector() {
    rt::ThinkSelector state;
    EpcaManifest m{};
    m.rho_cap = .25f;
    m.think_open = 80;
    m.think_close = 81;
    rt::Phases cfg;
    cfg.first_refresh = 4;
    cfg.refresh_every = 2;
    auto push = [&](int token, int row, Suffix suffix) {
        return state.advance(token, suffix, row, 2, m, cfg);
    };
    Suffix duplicate{{5, 6, 7, 8}, true}, fresh{{9, 7, 2, 2}, true};
    state.seed(duplicate);
    push(80, 0, {});
    push(3, 1, duplicate);
    push(4, 2, fresh);
    push(5, 3, fresh);
    require(!state.published.count, "early publication");
    auto r = push(6, 4, {{11, 2, 2, 2}, true});
    require(r.count == 1 && r.rows[0] == 2 && r.cap == .125f, "prompt or repeated gram admitted");
    for (int i = 5; i <= 70; ++i) {
        r = push(7, i, {{unsigned(i + 20), 5, 6, 7}, true});
        require(r.rows[0] == (i == 5 ? 2 : i - (i % 2)), "periodic publication");
    }
    require(r.count == 64 && find(r.rows, r.rows + 64, 2) == r.rows + 64, "specificity or capacity");
    push(8, 71, {{99, 5, 6, 7}, true});
    r = push(81, 72, {});
    require(r.rows[0] == 71 && r.cap == .25f && !state.thinking, "final publication");
    cout << "PASS v3.1 deduplication, specificity, recency and phase caps" << endl;
}

void test_v31(const Fixture &fixture, const Tables &t) {
    constexpr int prompt = 6, n = 202;
    Basis basis;
    basis.P = normal(H, J, .12f);
    for (int site = 0; site < 2; ++site) {
        basis.F[site] = normal(K, E, .025f);
        basis.G[site] = normal(K / 2, E, .03f);
    }
    Model model(false, basis.P, true, true);
    model.bias.x = normal(A, Buckets, .4f);
    model.R->bias.x = normal(A, Buckets, .3f);
    auto w = export_weights(model, basis);
    SequenceHeader seq{};
    seq.version = 3;
    seq.hidden = H;
    seq.vocab = V;
    seq.special_base = Special;
    seq.tap_layer = 11;
    seq.reserved = 21 | (31 << 16);
    seq.target_base = 140;
    seq.donor_base = t.h.donor_base;
    seq.lut_tag = t.lut_tag;
    seq.table_tag = t.table_tag;
    auto m = manifest(seq, E, 1, .25f);
    m.think_open = Special;
    m.think_close = Special + 1;
    auto file = fixture.dir / "model.epca";
    save(file, m, w);
    M head = normal(V, H, .04f), mix = normal(n, J, .8f);
    auto folded = mm(mix, mm(head, w.out), false, true).cpu();
    auto unfolded = mm(mm(mix, w.out, false, true), head, false, true).cpu();
    close_enough(folded, unfolded, "W_corr");
    rt::Runtime bank(w, n, Special);
    require(folded != unfolded && bank.project_logits(mix, head, 0, n).cpu() == folded,
            "calibration must use FP32 folded projection");
    cout << "PASS v3.1 W_corr max_abs=" << worst << endl;

    vector<int> ids(n);
    for (int i = 0; i < n; ++i)
        ids[i] = 1 + int(rng() % 130);
    ids[prompt - 1] = m.think_open;
    ids[n - 2] = m.think_close;
    auto hidden = normal(n, H, .5f), raw = normal(3 * n, H, .7f);
    auto original = raw.cpu();
    auto taps = [&](int start, int len) {
        M out(len, 3 * H);
        for (int k = 0; k < 3; ++k)
            CU(cudaMemcpyAsync(out.p + k * len * H, raw.p + (k * n + start) * H, len * H * 4,
                               cudaMemcpyDeviceToDevice));
        return out;
    };
    vector<float> z(n * V, -0.f);
    z[0] = 8;
    z[V + Special] = 1;
    z[(prompt + 10) * V] = 5;
    auto run = [&](bool serial, bool reasoning, float scale = .5f, bool continuation = false) {
        Session session(file, fixture.dir / "donor.egm", fixture.dir / "lut.bin", n);
        auto cfg = profile(session.settings());
        cfg.local_scale = scale;
        cfg.continuation_enabled = continuation;
        session.begin(cfg);
        session.set_prompt_length(prompt);
        session.prepare(head);
        vector<float> result;
        auto step = [&](int start, int len, bool tree, bool rollback = false) {
            vector<int> parents;
            if (tree) {
                parents.resize(len);
                iota(parents.begin(), parents.end(), -1);
            }
            vector<int> tokens(ids.begin() + start, ids.begin() + start + len);
            auto entry = session.needs_tap() ? taps(start, len) : M{};
            session.stage(tokens, entry, parents);
            vector<float> before(z.begin() + start * V, z.begin() + (start + len) * V);
            M logits(len, V, before);
            session.apply(logits, hidden.view(len, H, start * H), head);
            auto after = logits.cpu();
            for (int i = 0; i < len * V; ++i)
                if (i % V >= Special || before[(i / V) * V] > 3 || start + i / V == 1)
                    require(bit_cast<uint32_t>(before[i]) == bit_cast<uint32_t>(after[i]),
                            "v31 abstention");
            if (rollback) {
                session.commit(0);
                return;
            }
            result.insert(result.end(), after.begin(), after.end());
            vector<int> path;
            if (tree) {
                path.resize(len);
                iota(path.begin(), path.end(), 0);
            }
            session.commit(len, path);
        };
        step(0, prompt, false);
        session.enter_decode();
        require(session.needs_tap() == (reasoning || continuation), "reasoning capture flag");
        if (serial) {
            for (int i = prompt; i < n; ++i) {
                step(i, 1, false);
                if (reasoning && i == prompt + 62)
                    require(!session.recall_size(), "early refresh");
                if (reasoning && i == prompt + 63)
                    require(session.recall_size() > 0, "missing refresh");
            }
        } else {
            step(prompt, 66, true, true);
            require(!session.recall_size() && session.length() == prompt, "rollback leaked reasoning");
            if (reasoning) {
                // A sibling closes reasoning right before publication. The
                // accepted chain must see neither its phase nor its K/V.
                step(prompt, 63, false);
                int at = prompt + 63;
                session.stage({int(m.think_close), ids[at], ids[at + 1]}, taps(at - 1, 3), {-1, -1, 1});
                M branch_logits = constant(3, V, 0);
                session.apply(branch_logits, hidden.view(3, H, (at - 1) * H), head);
                auto chain = branch_logits.view(2, V, V).cpu();
                result.insert(result.end(), chain.begin(), chain.end());
                session.commit(2, {1, 2});
                require(session.needs_tap() && session.recall_size() > 0, "sibling phase leak");
                step(prompt + 65, 5, true);
            } else
                step(prompt, 70, true);
            step(prompt + 70, n - prompt - 70, false);
        }
        require(session.needs_tap() == continuation && bool(session.recall_size()) == reasoning,
                "final refresh");
        if (continuation) {
            require(session.bank_materialized_tokens() == prompt && session.committed_tokens() == n,
                    "unflushed continuation");
            session.flush_continuation();
            auto saved = session.snapshot();
            require(session.frozen_read_limit() == prompt && session.bank_materialized_tokens() == n &&
                        equal(saved.ids.begin(), saved.ids.end(), ids.begin()), "continuation bounds");
            auto next = [&](bool reuse) {
                session.begin(cfg);
                session.set_prompt_length(n);
                vector<int> prefix(ids.begin(), ids.begin() + n - 1);
                if (reuse)
                    require(session.restore(saved, prefix) == n - 1, "restore accepted path");
                else {
                    session.stage(prefix, taps(0, n - 1));
                    session.commit(n - 1);
                }
                session.stage({ids[n - 1]}, taps(n - 1, 1));
                M out = constant(1, V, 0);
                session.apply(out, hidden.view(1, H, (n - 1) * H), head);
                session.commit(1);
                return out.cpu();
            };
            close_enough(next(true), next(false), "continuation next-turn parity");
        }
        return result;
    };
    auto serial = run(true, true);
    close_enough(serial, run(false, true), "v31 speculative refresh");
    // Compare the exact training path against serial inference, including R.
    vector<float> ce(n, 1);
    ids.push_back(1);
    auto x = hidden.cpu();
    Doc doc{n, prompt, ids.data(), ce.data(), original.data(), x.data(), H};
    Features features;
    features.init(doc, basis, t, Projector(basis.F, basis.G, 1), head, Special, m);
    auto b = features.batch(doc, Special);
    auto pred = mm(model.forward(b, b.real).delta, head, false, true).cpu();
    auto expected = z;
    for (int i = 2; i < n; ++i)
        if (!z[i * V])
            for (int j = 0; j < Special; ++j)
                expected[i * V + j] += pred[i * V + j] * features.plan[i].scale;
    close_enough(serial, expected, "v31 training parity");
    // With no prompt boundary a longer document cannot change the prefix.
    auto causal = [&](int len) {
        auto planes = taps(0, len).cpu();
        Doc d{len, 0, ids.data(), ce.data(), planes.data(), x.data(), H};
        Features f;
        Projector projector(basis.F, basis.G, 1);
        f.init(d, basis, t, projector, head, Special, m);
        auto batch = f.batch(d, Special);
        require(!batch.prompt, "training substituted document length");
        auto train = model.forward(batch, batch.real).mix;
        auto rows = t.select(ids.data(), 0, len);
        Device<Byte> live(rows.live);
        bank.begin();
        bank.stage(len, taps(0, len), Projector(w.f, w.wk, 1).apply(t, rows, false), live.p);
        auto input = bank.projection_input(batch.x, constant(len, 1, 1));
        close_enough(input.cpu(), train.cpu(), "causal training/runtime parity");
        bank.commit(len);
        return input.view(prompt, J).cpu();
    };
    close_enough(causal(prompt), causal(n), "unsegmented prefix invariance");
    cout << "PASS causal v3.1 training and runtime prefix invariance\n";
    require(raw.cpu() == original, "tap mutated");
    for (bool order : {false, true}) {
        model.L = make_unique<LocalParams>();
        if (order)
            model.L->order = make_unique<Param>(normal(1, 6, .5f));
        auto ecphoric = export_weights(model, basis);
        auto meta = manifest(seq, E, 1, .25f, true, order);
        meta.think_open = m.think_open;
        meta.think_close = m.think_close;
        save(file, meta, ecphoric);
        auto disabled = run(true, true, 0);
        require(!memcmp(serial.data(), disabled.data(), serial.size() * sizeof(float)),
                "zero-scale v31 bit parity");
        auto linear = run(true, true);
        require(linear != serial, "local path inactive");
        auto tree = run(false, true);
        close_enough(linear, tree, "v32 speculative suffix alignment");
        require(tree == run(false, true, .5f, true), "turn one changed");
        Features local;
        local.init(doc, basis, t, Projector(basis.F, basis.G, 1), head, Special, meta);
        auto batch = local.batch(doc, Special);
        auto dz = mm(model.forward(batch, batch.real).delta, head, false, true).cpu();
        auto want = z;
        for (int i = 2; i < n; ++i)
            if (!z[i * V])
                for (int j = 0; j < Special; ++j)
                    want[i * V + j] += dz[i * V + j] * local.plan[i].scale;
        close_enough(linear, want, "v32 training/runtime parity");

        auto selective = ecphoric;
        selective.selective = true;
        selective.bd = constant(1, 1, 0);
        selective.demand = constant(16, H, 0);
        selective.bh = constant(1, 16, 0);
        selective.wd = constant(1, 19, 0);
        selective.wc = constant(1, 12, 0);
        selective.bc = constant(1, 1, 0);
        meta.version = 33;
        memcpy(meta.magic, "EPCAW033", 8);
        meta.tensor_count += EPCA_GATE_TENSORS;
        // d=.5, c=.5. Close at each stage separately and check signed zeros.
        for (float theta : {.75f, .30f}) {
            selective.threshold = theta;
            save(file, meta, selective);
            auto closed = run(true, true);
            require(!memcmp(closed.data(), z.data(), z.size() * 4), "selective abstention");
        }
        selective.threshold = .25f;
        selective.power = 2;
        save(file, meta, selective);
        auto active = run(false, true);
        require(active != z, "selective reader did not open at equality");
        close_enough(active, run(true, true), "selective graph and batch");
        model.selective = true;
        auto delta = mm(model.forward(batch, batch.real).delta, head, false, true).cpu();
        model.selective = false;
        want = z;
        for (int i = 2; i < n; ++i)
            if (!z[i * V])
                for (int j = 0; j < Special; ++j)
                    want[i * V + j] += delta[i * V + j] * local.plan[i].scale / 16;
        close_enough(active, want, "selective training/runtime parity");

        // Exercise both descriptor counts. A disabled B0 must recover the
        // exact frozen reader, including the signed zeros on closed rows.
        auto saved_rng = rng;
        Inventory inv;
        for (int i=0; i<12; ++i)
            inv.cues.push_back({{10+i,42,2,2},1});
        Prospective p(model,inv.size(),8,-100.f);
        p.save(fixture.dir / "cues.bin",inv,selective);
        meta.version = 40;
        memcpy(meta.magic,"EPCAW040",8);
        meta.tensor_count += EPCA_PROSPECTIVE_TENSORS;
        save(file,meta,selective);
        auto prospective = run(false,true);
        close_enough(prospective,run(true,true),"B0 serial and tree");
        close_enough(prospective,run(false,true,.5f,true),"B0 snapshot and continuation");
        require(equal(active.begin(),active.begin()+(prompt-1)*V,prospective.begin()),"future cue leak");
        if (!getenv("EPCA_PROSPECTIVE_RHO") && !getenv("HY41_EPCA_PROSPECTIVE_RHO") &&
            !getenv("EPCA_PROSPECTIVE_K") && !getenv("HY41_EPCA_PROSPECTIVE_K")) {
            require(prospective != active,"inactive B0");
            selective.rho_0_cap = 0;
            save(file,meta,selective);
            require(active==run(false,true),"disabled B0 changed B1");
        }
        rng = saved_rng;
    }
    cout << "PASS v4.0 roundtrip, prompt boundary, serial/tree and prefix reuse\n";
    cout << "PASS v3.3 demand, coherence, conditional graph, threshold and power\n";
    cout << "PASS v3.2 roundtrip, zero scale, linear/tree alignment and continuation parity\n";
    m.rho_cap = 0;
    save(file, m, w);
    auto muted = run(false, false);
    w.reasoning = false;
    m.tensor_count = EPCA_TENSORS_P;
    save(file, m, w);
    require(muted == run(false, false) && muted != serial, "muted R must match absent R");
    cout << "PASS v3.1 gates, trainer, serial/tree/chunk refresh, rollback, muted bank max_abs=" << worst
         << endl;
}

void test_sink() {
    constexpr int n = 70;
    M k = constant(n, J, 0), v = constant(n, J, 1), q = constant(n, J, 0), zero = constant(1, n * J, 0);
    vector<Byte> live(n, 1);
    live[2] = 0;
    Device<Byte> flags(live);
    M gate = constant(n, 1, 1), mix(n, J);
    rt::Attention f{q.p, gate.p, zero.p, zero.p, zero.p, zero.p, zero.p, mix.p};
    rt::attend<<<n, 256>>>({k.p, v.p, flags.p}, f, n, 0, nullptr);
    auto got = mix.cpu();
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < J; ++j) {
            int count = max(0, i + 1 - (j < J / 2 ? 2 : 0));
            count -= count >= 3;
            float want = .5f * count / (1.f + count);
            require(abs(got[i * J + j] - want) < 1e-6f, "null sink denominator or causal mask");
        }
    for (int i = 0; i < 8; ++i)
        require(bucket(i ? 1 << (i - 1) : 0) == i, "distance bucket");
    require(bucket(5000) == 7, "distance saturation");
    cout << "PASS null sink, nonlocal and full heads, logarithmic buckets\n";
}

void test_factorization() {
    M a(2, 2, {4, 1, 1, 2}), b(2, 1, {3, -1});
    auto sol = spd(chol(a), b).cpu();
    close_enough({4.15f * sol[0] + sol[1], sol[0] + 2.15f * sol[1]}, {3, -1}, "ridge solve", 1e-5f);
    M m = normal(13, 41, .25f);
    auto [left, right] = randomized_svd(m, 19);
    close_enough(mm(left, right).cpu(), m.cpu(), "low-rank padding", 1e-5f);
    auto [l, r] = randomized_svd(m, 8);
    auto reduced = mm(l, r).cpu(), orig = m.cpu();
    double ss = 0, energy = 0;
    for (size_t i = 0; i < orig.size(); ++i) {
        ss += pow(double(reduced[i] - orig[i]), 2);
        energy += double(orig[i]) * orig[i];
    }
    require(ss > 0 && ss < energy * .4, "truncated SVD");
    cout << "PASS ridge and randomized SVD reconstruction\n";
}
void test_cue_host() {
    require(hindsight_credit(.5,.75)==0 && hindsight_credit(.5,.125)==.375 &&
            hindsight_credit(.5,-1)==.5 && hindsight_credit(-1,-2)==0, "counterfactual credit");
    Gram g{4100,3000,1260,1200};
    vector<Gram> grams;
    cue_suffixes(cue_row(g),2,8192,[&](Gram q){grams.push_back(q);});
    require(grams.size()==3 && grams.front()==Gram{4100,3000,2,2} && grams.back()==g &&
            specificity(g,2,8192)>specificity(grams[1],2,8192),"cue suffixes");
    require(!disjoint(g,entry({45,1260})) && !disjoint(g,entry({})) && disjoint(g,entry({502})),
            "gold exclusion");
    rt::Weights w;
    w.grams = grams;
    w.prospective_k = 2;
    require(rt::cue_top(w,{1,1,2},{g})==vector<int>{0,1} &&
            rt::cue_top(w,{-1,0,2},{})==vector<int>{2,1},"cue ties, threshold and seen mask");
    auto sha = cue_digest(reinterpret_cast<const Byte *>("abc"),3);
    require(sha[0]==0xba && sha[1]==0x78 && sha[31]==0xad,"SHA256");
    cout << "PASS host cue formats, masking, gold exclusion, credit and SHA-256\n";
}
void test_cue_scores(bool bench) {
    auto saved = rng;
    rng.seed(40);
    int n = bench ? MaxCues : 67;
    auto x = normal(1,RetRank,.2f), e = normal(n,RetRank,.2f);
    rng = saved;
    M z(n,1);
    auto run = [&]{rt::score_cues<<<(n+7)/8,256>>>(x.p,e.p,n,z.p);};
    run();
    close_enough(z.cpu(),mm(e,x,false,true).cpu(),"cue scores",1e-5f);
    if (bench) {
        auto start=chrono::steady_clock::now();
        for (int i=0;i<100;++i) run();
        CU(cudaDeviceSynchronize());
        cout << n << " cue scores, " << chrono::duration<double,micro>(chrono::steady_clock::now()-start).count()/100
             << " us per pass\n";
    }
    // With one zero key and a zero sink the attention mass, read gate
    // and trust sigmoid are each 1/2. Earlier prompt positions stay frozen.
    M zero=constant(2,J,0), ones=constant(2,J,1), mix=constant(2,J,1);
    rt::Attention a{zero.p,ones.p,zero.p,nullptr,zero.p,zero.p,zero.p,mix.p};
    rt::attend<<<2,256>>>({zero.p,ones.p,nullptr},a,1,0,nullptr,0,nullptr,zero.p,zero.p,.25f,1);
    auto y=mix.cpu();
    for (int i=0;i<2*J;++i) require(y[i]==(i<J ? 1.f : 1.03125f),"bounded prompt-end read");
    cout << "PASS prospective scores and bounded read\n";
}
} // namespace epca::tests

int main(int argc, char **argv) try {
    using namespace epca;
    using namespace epca::tests;
    if (argc==2 && string(argv[1])=="--host-check") {
        test_cue_host();
        return 0;
    }
    Context device;
    if (argc==2 && string(argv[1])=="--bench-cues") {
        test_cue_scores(true);
        return 0;
    }
    if ((argc == 8 || argc == 9) && std::string(argv[1]) == "--forward") {
        // Export actual Session logits for an independent PyTorch comparison.
        Tables tables(argv[3], argv[4]);
        fit::Corpus data(argv[5], tables);
        require(data.h.version == 3, "expected three tap planes");
        auto head = Frozen(argv[6]).load();
        require(head.c == data.h.hidden && head.r == data.h.vocab, "test head mismatch");
        std::ofstream stream(argv[7], std::ios::binary);
        stream.exceptions(std::ios::badbit | std::ios::failbit);
        for (const auto &doc : data.docs) {
            Session session(argv[2], argv[3], argv[4], doc.n);
            if (argc == 9) {
                auto cfg = profile(session.settings());
                std::string mode = argv[8];
                require(mode == "--base" || mode == "--shuffle", "invalid control");
                cfg.shuffle = mode == "--shuffle";
                if (mode == "--base")
                    cfg.alpha = 0;
                session.begin(cfg);
            }
            require(doc.prompt <= doc.n, "test prompt must end at a predictor");
            session.set_prompt_length(doc.prompt);
            auto hidden = doc.final_state();
            int split = doc.prompt ? std::min(doc.n, doc.prompt) : doc.n;
            for (int start : {0, split}) {
                if (start == doc.n)
                    break;
                if (start)
                    session.enter_decode();
                int count = start ? doc.n - start : split;
                M taps(count, 3 * doc.width);
                for (int j = 0; j < 3; ++j)
                    CU(cudaMemcpy(taps.p + j * count * doc.width, doc.tap + (j * doc.n + start) * doc.width,
                                  count * doc.width * 4, cudaMemcpyHostToDevice));
                session.stage(std::vector<int>(doc.tokens + start, doc.tokens + start + count), taps);
                auto x = hidden.view(count, doc.width, start * doc.width);
                auto logits = mm(x, head, false, true);
                session.apply(logits, x, head);
                auto values = logits.cpu();
                stream.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
                session.commit(count);
            }
        }
        stream.close();
        return 0;
    }
    test_cue_host();
    test_cue_scores(false);
    test_stride();
    test_plan();
    bool regressions = argc == 2 && std::string(argv[1]) == "--regressions";
    test_eviction(regressions);
    if (regressions)
        return 0;
    BL(cusolverDnCreate(&fit::solver));
    tap_test<float>();
    tap_test<__nv_bfloat16>();
    std::cout << "PASS read-only mean4, FP32 and BF16\n";
    test_suffix();
    test_gate();
    test_sink();
    test_factorization();
    Fixture fixture;
    Tables tables(fixture.dir / "donor.egm", fixture.dir / "lut.bin");
    test_hash(tables);
    parity(fixture, tables);
    test_selector();
    test_v31(fixture, tables);
    CU(cudaDeviceSynchronize());
    BL(cusolverDnDestroy(fit::solver));
    std::cout << "PASS all CUDA tests\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "test_epca: " << e.what() << '\n';
    return 1;
}
