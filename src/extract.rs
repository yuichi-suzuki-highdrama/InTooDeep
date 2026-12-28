//! Select tensors by the Hugging Face index and stream only the requested
//! byte ranges. The large embedding planes are never materialized in RAM.
use crate::{arg, bridge, json_file, tag, write_file, write_json};
use anyhow::{Context, Result, bail, ensure};
use clap::ArgMatches;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};

#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

#[derive(Clone)]
struct Tensor {
    file: PathBuf,
    name: String,
    dtype: String,
    shape: Vec<u64>,
    offset: u64,
    bytes: u64,
}

impl Tensor {
    fn dimensions(&self) -> Result<(u32, u32)> {
        let [r, c] = self.shape.as_slice() else {
            bail!("{} must be a matrix", self.name)
        };
        ensure!(*r > 0 && *c > 0, "empty matrix {}", self.name);
        Ok((u32::try_from(*r)?, u32::try_from(*c)?))
    }

    fn check(&self, rows: u32, cols: u32, element: u64) -> Result<()> {
        ensure!(
            self.shape == [rows as u64, cols as u64]
                && u64::from(rows)
                    .checked_mul(cols as u64)
                    .and_then(|x| x.checked_mul(element))
                    == Some(self.bytes),
            "invalid shape or byte length for {}, expected [{rows}, {cols}] at {element} bytes",
            self.name
        );
        Ok(())
    }

    fn copy(&self, out: &mut impl Write) -> Result<()> {
        let mut file = File::open(&self.file)?;
        file.seek(SeekFrom::Start(self.offset))?;
        let mut buf = vec![0; self.bytes.min(8 << 20) as usize];
        let mut left = self.bytes;
        while left > 0 {
            let n = left.min(buf.len() as u64) as usize;
            file.read_exact(&mut buf[..n])?;
            out.write_all(&buf[..n])?;
            left -= n as u64;
        }
        Ok(())
    }

    fn is_fp8(&self) -> bool {
        matches!(self.dtype.as_str(), "F8_E4M3" | "F8_E4M3FN" | "F8_E4M3_FN")
    }

    fn scale(&self, rows: u32, cols: u32) -> Result<()> {
        ensure!(
            matches!(
                self.dtype.as_str(),
                "F8_E8M0" | "F8_E8M0FNU" | "U8" | "UE8M0"
            ),
            "{} expected UE8M0, got {}",
            self.name,
            self.dtype
        );
        self.check(rows, cols, 1)
    }
}

fn header(path: &Path) -> Result<BTreeMap<String, Tensor>> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let length = file.metadata()?.len();
    let mut word = [0; 8];
    file.read_exact(&mut word)?;
    let n = u64::from_le_bytes(word);
    ensure!(
        (2..=100_000_000).contains(&n) && n + 8 <= length,
        "invalid safetensors header length"
    );
    let mut raw = vec![0; n as usize];
    file.read_exact(&mut raw)?;
    let mut obj: BTreeMap<String, Value> = serde_json::from_slice(&raw)?;
    obj.remove("__metadata__");
    let mut result = BTreeMap::new();
    let mut spans = Vec::new();
    for (name, value) in obj {
        let Entry {
            dtype,
            shape,
            data_offsets: [start, end],
        } = serde_json::from_value(value).with_context(|| format!("invalid tensor {name}"))?;
        ensure!(
            start <= end && end <= length - 8 - n,
            "invalid offsets for {name}"
        );
        if start != end {
            spans.push((start, end));
        }
        result.insert(
            name.clone(),
            Tensor {
                file: path.into(),
                name,
                dtype,
                shape,
                offset: 8 + n + start,
                bytes: end - start,
            },
        );
    }
    spans.sort_unstable();
    ensure!(
        spans.windows(2).all(|w| w[0].1 <= w[1].0),
        "overlapping tensor data"
    );
    Ok(result)
}

struct Checkpoint {
    files: BTreeMap<String, PathBuf>,
    headers: HashMap<PathBuf, BTreeMap<String, Tensor>>,
}

impl Checkpoint {
    fn open(source: &Path) -> Result<Self> {
        let path = if source.is_dir() {
            source.join("model.safetensors.index.json")
        } else {
            source.to_owned()
        };
        let mut files = BTreeMap::new();
        let mut headers = HashMap::new();
        if path.is_file() && path.extension().is_some_and(|e| e == "json") {
            let index = json_file(&path)?;
            let root = path.parent().context("missing index directory")?;
            for (key, name) in index["weight_map"]
                .as_object()
                .context("missing weight_map")?
            {
                let rel = Path::new(name.as_str().context("expected a shard filename")?);
                ensure!(
                    rel.components().all(|p| matches!(p, Component::Normal(_)))
                        && rel.extension().is_some_and(|e| e == "safetensors"),
                    "invalid shard path"
                );
                files.insert(key.clone(), root.join(rel));
            }
        } else {
            let paths = if source.is_dir() {
                let mut paths = vec![];
                for entry in fs::read_dir(source)? {
                    let p = entry?.path();
                    if p.extension().is_some_and(|e| e == "safetensors") {
                        paths.push(p)
                    }
                }
                paths
            } else {
                vec![path]
            };
            for p in paths {
                let info = header(&p)?;
                for key in info.keys() {
                    ensure!(
                        files.insert(key.clone(), p.clone()).is_none(),
                        "ambiguous tensor {key}"
                    );
                }
                headers.insert(p, info);
            }
        }
        ensure!(!files.is_empty(), "no safetensors at {}", source.display());
        Ok(Self { files, headers })
    }

    fn load(&mut self, key: &str) -> Result<Tensor> {
        let p = self.files.get(key).context("tensor not indexed")?;
        if !self.headers.contains_key(p) {
            self.headers.insert(p.clone(), header(p)?);
        }
        self.headers[p]
            .get(key)
            .cloned()
            .with_context(|| format!("index references missing tensor {key}"))
    }

    fn optional(&mut self, names: &[&str]) -> Result<Option<Tensor>> {
        for name in names {
            if self.files.contains_key(*name) {
                return self.load(name).map(Some);
            }
            let suffix = format!(".{name}");
            let mut iter = self.files.keys().filter(|x| x.ends_with(&suffix));
            if let Some(key) = iter.next().cloned() {
                ensure!(iter.next().is_none(), "ambiguous tensor {name}");
                return self.load(&key).map(Some);
            }
        }
        Ok(None)
    }

    fn find(&mut self, names: &[&str]) -> Result<Tensor> {
        self.optional(names)?
            .with_context(|| format!("missing tensor, tried {}", names.join(", ")))
    }

    fn site(&mut self, layer: u32, tails: &[&str]) -> Result<Tensor> {
        let names: Vec<_> = tails
            .iter()
            .map(|t| format!("layers.{layer}.engram.{t}"))
            .collect();
        self.find(&names.iter().map(String::as_str).collect::<Vec<_>>())
    }

    const HEAD: &'static [&'static str] = &["lm_head.weight", "head.weight", "output.weight"];
}

pub fn native_base(root: &Path) -> Result<Option<u32>> {
    if !root.join("model.safetensors.index.json").exists()
        && !fs::read_dir(root)?
            .any(|e| e.is_ok_and(|e| e.path().extension().is_some_and(|x| x == "safetensors")))
    {
        return Ok(None);
    }
    let mut checkpoint = Checkpoint::open(root)?;
    let keys: Vec<_> = checkpoint
        .files
        .keys()
        .filter(|k| k.ends_with("engram_layer.lookup_table") || k.ends_with("engram.lookup_table"))
        .cloned()
        .collect();
    let mut base = None;
    for key in keys {
        let t = checkpoint.load(&key)?;
        let size = match t.dtype.as_str() {
            "I32" | "U32" => 4,
            "I64" | "U64" => 8,
            _ => bail!("expected integer canonical lookup"),
        };
        ensure!(
            t.bytes > 0
                && t.bytes <= 128 << 20
                && t.shape == [t.bytes / size]
                && t.bytes % size == 0,
            "invalid canonical lookup shape"
        );
        let mut raw = Vec::new();
        t.copy(&mut raw)?;
        let mut max_id = 0;
        for v in raw.chunks_exact(size as usize) {
            let mut buf = [0; 8];
            buf[..v.len()].copy_from_slice(v);
            let id = u64::from_le_bytes(buf);
            ensure!(id < 1 << 24, "invalid native canonical ID");
            max_id = max_id.max(id as u32);
        }
        ensure!(
            base.is_none_or(|b| b == max_id + 1),
            "inconsistent native canonical bases"
        );
        base = Some(max_id + 1);
    }
    Ok(base)
}

fn matrix(path: &Path, t: &Tensor, scale: Option<&Tensor>) -> Result<(u32, u32)> {
    let (r, c) = t.dimensions()?;
    let (dtype, size) = match t.dtype.as_str() {
        "F32" => (1, 4),
        "BF16" => (2, 2),
        "F16" => (3, 2),
        _ if t.is_fp8() => (4, 1),
        _ => bail!("unsupported {} dtype {}", t.name, t.dtype),
    };
    t.check(r, c, size)?;
    let block = if dtype == 4 { 32 } else { 0 };
    ensure!(
        scale.is_some() == (dtype == 4),
        "missing or unexpected scales for {}",
        t.name
    );
    if let Some(s) = scale {
        s.scale(r.div_ceil(32), c.div_ceil(32))?;
    }
    write_file(path, |out| {
        out.write_all(b"EPCAMAT1")?;
        for n in [dtype, r, c, block, block, 0] {
            out.write_all(&n.to_le_bytes())?;
        }
        t.copy(out)?;
        if let Some(s) = scale {
            s.copy(out)?
        }
        Ok(())
    })?;
    Ok((r, c))
}

/// Keep target tap selection independent of the donor's two table sites.
pub fn tap_layers(spec: &str) -> Result<[u32; 3]> {
    let ids = spec
        .split(',')
        .map(str::parse::<u16>)
        .collect::<Result<Vec<_>, _>>()?;
    ensure!(
        ids.len() == 3 && ids[0] < ids[1] && ids[1] < ids[2],
        "expected three increasing tap layers"
    );
    Ok([ids[0].into(), ids[1].into(), ids[2].into()])
}

pub fn target_head(root: &Path, dest: &Path) -> Result<(u32, u32)> {
    let mut ckpt = Checkpoint::open(root)?;
    // A corrupt or ambiguous output head must not silently fall back to
    // otherwise valid input embeddings.
    let head = if let Some(head) = ckpt.optional(Checkpoint::HEAD)? {
        head
    } else {
        let cfg = json_file(&root.join("config.json"))?;
        ensure!(
            cfg["tie_word_embeddings"] == true || cfg["text_config"]["tie_word_embeddings"] == true,
            "target needs lm_head.weight or tied embeddings"
        );
        ckpt.find(&["embed_tokens.weight", "embed.weight"])?
    };
    matrix(dest, &head, None)
}

struct Site {
    table: Tensor,
    scales: Tensor,
    wkv: Tensor,
    projection_scale: Option<Tensor>,
    q: Tensor,
    k: Tensor,
}

impl Site {
    fn load(checkpoint: &mut Checkpoint, layer: u32, rows: u32, d: u32) -> Result<Self> {
        let table = checkpoint.site(
            layer,
            &[
                "embed.weight",
                "embed_tokens.weight",
                "embedding.weight",
                "table.weight",
            ],
        )?;
        let scales = checkpoint.site(
            layer,
            &[
                "embed.scale",
                "embed.weight_scale_inv",
                "embed_tokens.weight_scale_inv",
                "embed_tokens.scale",
                "embedding.scale",
                "table.scale",
            ],
        )?;
        let (_, width) = table.dimensions()?;
        ensure!(
            table.is_fp8() && width % 32 == 0 && width <= 4096,
            "expected E4M3FN with 32-channel groups"
        );
        table.check(rows, width, 1)?;
        scales.scale(rows, width / 32)?;
        let wkv = checkpoint.site(
            layer,
            &[
                "wkv.weight",
                "wkv_proj.weight",
                "W_V",
                "W_V.weight",
                "w_v.weight",
                "v_proj.weight",
            ],
        )?;
        let shape = wkv.dimensions()?;
        ensure!(
            (shape.0 == 5 * d || shape.0 == d) && shape.1 == 24 * width,
            "invalid W_KV / W_V shape"
        );
        let projection_scale = if wkv.is_fp8() {
            Some(checkpoint.site(
                layer,
                &[
                    "wkv.scale",
                    "wkv.weight_scale_inv",
                    "wkv_proj.weight_scale_inv",
                    "W_V.scale",
                    "w_v.scale",
                    "v_proj.weight_scale_inv",
                ],
            )?)
        } else {
            None
        };
        let q = checkpoint.site(layer, &["q_weight", "q_weight.weight", "q_norm.weight"])?;
        let k = checkpoint.site(layer, &["k_weight", "k_weight.weight", "k_norm.weight"])?;
        ensure!(
            q.dimensions()? == (4, d) && k.dimensions()? == (4, d),
            "invalid q_weight/k_weight shape"
        );
        Ok(Self {
            table,
            scales,
            wkv,
            projection_scale,
            q,
            k,
        })
    }
}

pub fn primes(start: u32) -> Result<[u32; 48]> {
    ensure!((2..=100_000_000).contains(&start), "invalid prime start");
    let mut out = [0; 48];
    let mut next = start;
    for x in &mut out {
        while (2..)
            .take_while(|n| n * n <= next)
            .any(|n| next.is_multiple_of(n))
        {
            next += 1;
        }
        *x = next;
        next += 1;
    }
    Ok(out)
}

fn table_header(
    sites: &[Site; 2],
    layers: [u32; 2],
    prime: [u32; 48],
    base: u32,
    pad: u32,
) -> Result<Vec<u8>> {
    let width = sites[0].table.dimensions()?.1;
    ensure!(
        sites[1].table.dimensions()?.1 == width,
        "site width mismatch"
    );
    let mut bytes = b"EPCAEGM1".to_vec();
    for n in [1, 4096, 2, 24, width, 32, base, pad, layers[0], layers[1]] {
        bytes.extend(n.to_le_bytes());
    }
    for l in layers {
        for mul in bridge::multipliers(l, base) {
            bytes.extend(mul.to_le_bytes());
        }
    }
    for n in prime {
        bytes.extend(n.to_le_bytes());
    }
    let mut off = 4096u64;
    for plane in [false, true] {
        for site in sites {
            bytes.extend(off.to_le_bytes());
            off += if plane {
                site.scales.bytes
            } else {
                site.table.bytes
            };
        }
    }
    ensure!(bytes.len() == 336, "internal EGM layout mismatch");
    bytes.resize(4096, 0);
    Ok(bytes)
}

pub fn run(m: &ArgMatches) -> Result<Value> {
    let src = arg(m, "donor-safetensors");
    let root = if src.is_dir() {
        src
    } else {
        src.parent().context("missing model directory")?
    };
    let config = root.join("config.json");
    let cfg = if config.exists() {
        json_file(&config)?
    } else {
        Value::Null
    };
    let cfg = cfg.get("text_config").unwrap_or(&cfg);
    let option = |key: &str, default: u32| -> Result<u32> {
        match cfg.get(key) {
            Some(v) => Ok(u32::try_from(
                v.as_u64()
                    .with_context(|| format!("expected integer {key}"))?,
            )?),
            None => Ok(default),
        }
    };
    let layers = if let Some(ids) = cfg.get("engram_layer_ids") {
        serde_json::from_value::<[u32; 2]>(ids.clone())?
    } else {
        [1, 14]
    };
    ensure!(
        layers[0] != layers[1]
            && layers.iter().all(|&l| l < 100_000)
            && option("engram_n_heads", 8)? == 8
            && option("engram_max_ngram_size", 4)? == 4,
        "expected two sites, eight heads per order (2/3/4)"
    );
    let base = option(
        "engram_compressed_vocab_size",
        m.get_one::<u32>("donor-base")
            .copied()
            .unwrap_or(bridge::DONOR_BASE),
    )?;
    let pad = option("engram_pad_token_id", 2)?;
    ensure!(
        (3..=1 << 24).contains(&base)
            && pad < base
            && m.get_one::<u32>("donor-base").is_none_or(|&b| b == base),
        "invalid or mismatched donor base/pad"
    );
    let start = m
        .get_one::<u32>("prime-start")
        .copied()
        .unwrap_or(option("engram_vocab_size", 16_000_000)?);
    let prime = primes(start)?;
    let counts = [prime[..24].iter().sum(), prime[24..].iter().sum()];
    if let Some(v) = cfg.get("engram_num_embeddings") {
        ensure!(v == &json!(counts), "prime totals disagree with config");
    }
    let mut checkpoint = Checkpoint::open(src)?;
    let head = checkpoint.find(Checkpoint::HEAD)?;
    let (vocab, d) = head.dimensions()?;
    ensure!(
        d <= 65536 && base <= vocab,
        "invalid donor hidden size or vocabulary"
    );
    if vocab == 129_280 {
        ensure!(
            base == bridge::DONOR_BASE,
            "expected donor canonical base 99092"
        );
    }
    let sites = [
        Site::load(&mut checkpoint, layers[0], counts[0], d)?,
        Site::load(&mut checkpoint, layers[1], counts[1], d)?,
    ];
    let header = table_header(&sites, layers, prime, base, pad)?;
    let out = arg(m, "out-dir");
    matrix(&out.join("lm_head.bin"), &head, None)?;
    for (i, s) in sites.iter().enumerate() {
        matrix(
            &out.join(format!("wkv{i}.bin")),
            &s.wkv,
            s.projection_scale.as_ref(),
        )?;
        matrix(&out.join(format!("q{i}.bin")), &s.q, None)?;
        matrix(&out.join(format!("k{i}.bin")), &s.k, None)?;
    }
    write_file(&out.join("donor.egm"), |f| {
        f.write_all(&header)?;
        for s in &sites {
            s.table.copy(f)?;
        }
        for s in &sites {
            s.scales.copy(f)?;
        }
        Ok(())
    })?;
    let report = json!({"format":"EPCAEGM1","layers":layers,"rows":counts,
        "width":sites[0].table.shape[1],"donor_base":base,"pad_id":pad,
        "donor_vocab":vocab,"hidden":d,"table_tag":tag(&header)});
    write_json(&out.join("donor.json"), &report)?;
    Ok(report)
}

pub fn fit_file(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join("sequences.bin")
    } else {
        path.into()
    }
}

// Index record boundaries without materializing the four hidden-state planes.
struct Record {
    start: u64,
    bytes: u64,
    prompt: usize,
    ids: Vec<u32>,
}

fn scan(
    path: &Path,
    header: &[u8; 56],
    mut visit: impl FnMut(Record) -> Result<()>,
) -> Result<usize> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let len = file.metadata()?.len();
    let mut actual = [0; 56];
    file.read_exact(&mut actual)?;
    ensure!(actual == *header, "incompatible Fit cache");
    let word = |v: &[u8]| u32::from_le_bytes(v[..4].try_into().unwrap());
    let hidden = u64::from(word(&header[12..]));
    let mut start = 56;
    let mut count = 0;
    while start < len {
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)?;
        let n = word(&prefix) as usize;
        let prompt = word(&prefix[4..]) as usize;
        ensure!((2..=4097).contains(&n) && prompt <= n, "invalid Fit record");
        let bytes = 8 + 4 * (n as u64 + (1 + 4 * hidden) * (n as u64 - 1));
        ensure!(bytes <= len - start, "truncated Fit record");
        let mut raw = vec![0; 4 * n];
        file.read_exact(&mut raw)?;
        let ids: Vec<_> = raw.chunks_exact(4).map(word).collect();
        ensure!(
            ids.iter().all(|&id| id < word(&header[16..])),
            "invalid Fit token"
        );
        visit(Record {
            start,
            bytes,
            prompt,
            ids,
        })?;
        count += 1;
        start += bytes;
        file.seek(SeekFrom::Start(start))?;
    }
    Ok(count)
}

#[derive(Default)]
struct Locked {
    raw: HashSet<Vec<u32>>,
    canonical: HashSet<Vec<u32>>,
    held: HashSet<[u32; 16]>,
}

// Match visible prompt and answer content even if the reasoning span
// changes, or the same content is split into different target tokens.
fn normalized(ids: &[u32], lut: &[u8], special: u32, markers: (u32, u32)) -> Vec<u32> {
    let mut out = vec![];
    let mut tokens = ids.iter().copied();
    while let Some(id) = tokens.next() {
        if id == markers.0 && tokens.clone().any(|x| x == markers.1) {
            tokens.find(|&x| x == markers.1);
            continue;
        }
        if id >= special {
            continue;
        }
        let at = id as usize * 16;
        if let Some(entry) = lut
            .get(at..at + 16)
            .filter(|e| e[1] == 1 && (1..=4).contains(&e[0]))
        {
            for x in entry[4..].chunks_exact(3).take(entry[0] as usize) {
                out.push(u32::from_le_bytes([x[0], x[1], x[2], 0]));
            }
        } else {
            out.push(!id);
        }
    }
    out
}

fn draw(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9e3779b97f4a7c15);
    let mut x = *seed;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

pub fn assemble_fit(m: &ArgMatches) -> Result<Value> {
    let root = arg(m, "locked-prefix");
    let out = arg(m, "out-dir");
    let target = crate::number(m, "target-tokens") as usize;
    let cap = crate::number(m, "max-shard-tokens") as usize;
    ensure!(
        target > 0 && (2..i32::MAX as usize).contains(&cap),
        "invalid token limits"
    );
    let seed = crate::string(m, "seed").parse::<u64>()?;
    let mut rng = seed;
    let mut hdr = [0; 56];
    File::open(fit_file(root))?.read_exact(&mut hdr)?;
    ensure!(
        &hdr[..12] == b"EPCASEQ3\x03\x00\x00\x00",
        "expected EPCASEQ3 cache"
    );
    let special = u32::from_le_bytes(hdr[20..24].try_into()?);
    let lut = if let Some(path) = m.get_one::<PathBuf>("lut") {
        fs::read(path)?
    } else {
        let meta = json_file(&root.join("cache.json"))?;
        fs::read(
            root.join(meta["bridge"].as_str().context("missing bridge")?)
                .join("target_to_donor_lut.bin"),
        )?
    };
    ensure!(
        tag(&lut).to_le_bytes() == hdr[40..48],
        "incompatible Fit LUT"
    );
    let markers = (
        crate::number(m, "think-open"),
        crate::number(m, "think-close"),
    );
    ensure!(markers.0 != markers.1, "identical reasoning markers");
    let mut sources = vec![];
    for (kind, key) in [
        ("general", "source"),
        ("cot", "cot-source"),
        ("negative", "negative-source"),
    ] {
        for dir in m.get_many::<PathBuf>(key).into_iter().flatten() {
            ensure!(
                dir.is_dir()
                    && !matches!(
                        dir.file_name().and_then(|v| v.to_str()),
                        Some("val" | "cal")
                    ),
                "expected Fit cache root"
            );
            sources.push((kind, dir));
        }
    }
    ensure!(!sources.is_empty(), "expected at least one source");
    let mut locked = Locked::default();
    let mut counts = [0; 3];
    let mut held_counts = vec![0; sources.len()];
    // Lock all validation sets before admitting anything, including from earlier sources.
    for (i, dir) in std::iter::once(root)
        .chain(sources.iter().map(|s| s.1.as_path()))
        .enumerate()
    {
        for (split, sub) in ["", "cal", "val"].iter().enumerate() {
            let path = dir.join(sub).join("sequences.bin");
            if (i != 0 && split == 0) || ((split == 1 || i != 0) && !path.try_exists()?) {
                continue;
            }
            let n = scan(&path, &hdr, |r| {
                let canon = normalized(&r.ids, &lut, special, markers);
                if split != 0 {
                    for ids in [&r.ids, &canon] {
                        locked
                            .held
                            .extend(ids.windows(16).map(|w| <[u32; 16]>::try_from(w).unwrap()));
                    }
                }
                if !canon.is_empty() {
                    locked.canonical.insert(canon);
                }
                locked.raw.insert(r.ids);
                Ok(())
            })?;
            if i == 0 {
                counts[split] = n;
            } else {
                held_counts[i - 1] += n;
            }
        }
    }
    let mut seen = Locked::default();
    let mut scans = vec![];
    let mut groups = vec![];
    for (i, &(kind, dir)) in sources.iter().enumerate() {
        let (mut exact, mut span, mut duplicate, mut invalid) = (0, 0, 0, 0);
        let mut candidates = vec![];
        scan(&fit_file(dir), &hdr, |r| {
            let canon = normalized(&r.ids, &lut, special, markers);
            if locked.raw.contains(&r.ids) || locked.canonical.contains(&canon) {
                exact += 1;
            } else if [&r.ids, &canon]
                .iter()
                .any(|ids| ids.windows(16).any(|w| locked.held.contains(w)))
            {
                span += 1;
            } else if r.ids.len() > cap
                || (kind == "cot" && (r.prompt == 0 || r.prompt >= r.ids.len()))
            {
                invalid += 1;
            } else if !seen.raw.insert(r.ids.clone())
                || (!canon.is_empty() && !seen.canonical.insert(canon))
            {
                duplicate += 1;
            } else {
                candidates.push((draw(&mut rng), r));
            }
            Ok(())
        })?;
        candidates.sort_by_key(|c| c.0);
        scans.push(json!({"source":i,"bucket":kind,"held_out":held_counts[i],"locked_exact":exact,
                         "held_out_span":span,"duplicate":duplicate,"invalid_length":invalid,"eligible":candidates.len()}));
        groups.push(candidates);
    }
    let mut mass = vec![0; sources.len()];
    let mut docs = vec![0; sources.len()];
    let mut buckets = BTreeMap::new();
    let mut selected = BTreeMap::<&str, Vec<(usize, Record)>>::new();
    let mut total = 0;
    while total < target {
        let Some(i) = (0..groups.len())
            .filter(|&i| !groups[i].is_empty())
            .min_by_key(|&i| {
                (
                    buckets.get(sources[i].0).copied().unwrap_or(0usize),
                    mass[i],
                )
            })
        else {
            break;
        };
        let (_, record) = groups[i].pop().unwrap();
        let kind = sources[i].0;
        mass[i] += record.ids.len();
        docs[i] += 1;
        *buckets.entry(kind).or_default() += record.ids.len();
        total += record.ids.len();
        selected.entry(kind).or_default().push((i, record));
    }
    ensure!(total > 0, "no eligible documents");
    fs::create_dir_all(out)?;
    ensure!(
        fs::read_dir(out)?.next().is_none(),
        "output directory must be empty"
    );
    let mut shards = vec![];
    for (kind, group) in selected {
        let mut pending = &group[..];
        while !pending.is_empty() {
            let mut tokens = 0;
            let n = pending
                .iter()
                .take_while(|(_, r)| {
                    if tokens + r.ids.len() > cap {
                        return false;
                    }
                    tokens += r.ids.len();
                    true
                })
                .count();
            let (batch, rest) = pending.split_at(n);
            pending = rest;
            let name = format!("shard{:02}", shards.len());
            write_file(&out.join(&name).join("sequences.bin"), |writer| {
                writer.write_all(&hdr)?;
                for (i, r) in batch {
                    let mut file = File::open(fit_file(sources[*i].1))?;
                    file.seek(SeekFrom::Start(r.start))?;
                    let mut prefix = vec![0; 8 + r.ids.len() * 4];
                    file.read_exact(&mut prefix)?;
                    ensure!(
                        prefix[..4] == (r.ids.len() as u32).to_le_bytes()
                            && prefix[4..8] == (r.prompt as u32).to_le_bytes()
                            && prefix[8..]
                                .chunks_exact(4)
                                .zip(&r.ids)
                                .all(|(a, id)| a == id.to_le_bytes()),
                        "Fit tokens changed"
                    );
                    writer.write_all(&prefix)?;
                    let mut left = r.bytes - prefix.len() as u64;
                    if kind == "negative" {
                        let bytes = 4 * (r.ids.len() - 1);
                        file.seek_relative(bytes as i64)?;
                        writer.write_all(&vec![0; bytes])?;
                        left -= bytes as u64;
                    }
                    ensure!(
                        std::io::copy(&mut file.take(left), writer)? == left,
                        "truncated shard"
                    );
                }
                Ok(())
            })?;
            shards.push(json!({"name":name,"bucket":kind,"docs":n,"tokens":tokens,
                "option":if kind=="cot" {"--cot-fit-prefix"} else {"--fit-prefix"}}));
        }
    }
    let strata: Vec<_> = sources
        .iter()
        .enumerate()
        .map(|(i, (kind, _))| {
            json!({"bucket":kind,"source":i,
        "tokens":mass[i],"docs":docs[i]})
        })
        .collect();
    let audit = json!({"format":"epca-fit-audit-v1","seed":seed,"target_tokens":target,"max_shard_tokens":cap,
        "tokens":total,"docs":docs.iter().sum::<usize>(),"sources":scans,"strata":strata,
        "locked":{"fit":counts[0],"cal":counts[1],"val":counts[2]},"shards":shards,
        "exact_overlap":0,"cal_val_span_overlap":0});
    write_json(&out.join("fit_audit.json"), &audit)?;
    Ok(audit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_overlap_ignores_reasoning_and_token_boundaries() {
        let mut lut = [0u8; 48];
        for (i, ids) in [&[5u8][..], &[7], &[5, 7]].iter().enumerate() {
            let entry = &mut lut[i * 16..][..16];
            entry[0] = ids.len() as u8;
            entry[1] = 1;
            for (j, id) in ids.iter().enumerate() {
                entry[4 + 3 * j] = *id;
            }
        }
        let key = |ids: &[u32]| normalized(ids, &lut, 10, (11, 12));
        assert_eq!(key(&[0, 11, 0, 0, 12, 1]), key(&[2]));
        assert_ne!(key(&[0, 11, 1]), key(&[0]));
    }

    #[test]
    fn reference_primes_are_global() {
        let p = primes(16_000_000).unwrap();
        assert_eq!(p[..24].iter().sum::<u32>(), 384_006_168);
        assert_eq!(p[24..].iter().sum::<u32>(), 384_016_682);
        assert_eq!((p[0], p[47]), (16_000_057, 16_000_889));
    }

    #[test]
    fn full_size_plane_offsets_are_64_bit() -> Result<()> {
        // Recreate the reference header without allocating the actual planes.
        let tensor = |rows: u32, cols: u32| Tensor {
            name: "table".into(),
            file: PathBuf::new(),
            dtype: "U8".into(),
            shape: vec![rows.into(), cols.into()],
            offset: 0,
            bytes: u64::from(rows) * u64::from(cols),
        };
        let sites = [384_006_168, 384_016_682].map(|n| Site {
            table: tensor(n, 256),
            scales: tensor(n, 8),
            wkv: tensor(5 * 5120, 6144),
            projection_scale: None,
            q: tensor(4, 5120),
            k: tensor(4, 5120),
        });
        let header = table_header(&sites, [1, 14], primes(16_000_000)?, bridge::DONOR_BASE, 2)?;
        let offset = |i| u64::from_le_bytes(header[i..i + 8].try_into().unwrap());
        assert_eq!(header.len(), 4096);
        assert_eq!(offset(304), 4096);
        assert_eq!(offset(312), 4096 + 384_006_168 * 256);
        assert_eq!(offset(320), 4096 + 768_022_850 * 256);
        assert_eq!(offset(328), offset(320) + 384_006_168 * 8);
        assert_eq!(offset(328) + 384_016_682 * 8, 202_758_036_496);
        Ok(())
    }

    #[test]
    fn reject_bad_index_and_overlapping_ranges() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path();
        write_json(
            &root.join("model.safetensors.index.json"),
            &json!({"weight_map":{"v":"../x.safetensors"}}),
        )?;
        ensure!(Checkpoint::open(root).is_err(), "traversal accepted");
        let p = root.join("single.safetensors");
        let data =
            serde_json::to_vec(&json!({"x":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},
            "y":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}))?;
        fs::write(
            &p,
            [&(data.len() as u64).to_le_bytes()[..], &data[..], &[0, 0]].concat(),
        )?;
        assert!(header(&p).is_err());
        fs::write(&p, u64::MAX.to_le_bytes())?;
        assert!(header(&p).is_err());
        Ok(())
    }
}
