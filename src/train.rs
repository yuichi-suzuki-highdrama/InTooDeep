//! Capture and training orchestration. Keep the cache portable and validate
//! both the CUDA process exit status and its binary output.
use crate::{PendingFile, arg, extract, json_file, number, string, tag, write_file, write_json};
use anyhow::{Context, Result, bail, ensure};
use clap::ArgMatches;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[derive(Deserialize)]
struct State {
    split: String,
    input_ids: Vec<u32>,
    #[serde(default)]
    tap: Vec<Vec<f32>>,
    #[serde(default)]
    taps: Vec<Vec<Vec<f32>>>,
    final_h: Vec<Vec<f32>>,
    #[serde(default)]
    prompt_len: u32,
    weights: Option<Vec<f32>>,
}

fn word(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn wide(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}

fn read_prefix<const N: usize>(path: &Path) -> Result<[u8; N]> {
    let mut b = [0; N];
    File::open(path)
        .with_context(|| format!("open {}", path.display()))?
        .read_exact(&mut b)?;
    Ok(b)
}

fn meta_u32(v: &Value, name: &str) -> Result<u32> {
    Ok(u32::try_from(
        v[name]
            .as_u64()
            .with_context(|| format!("missing {name}"))?,
    )?)
}

fn relative_to(base: &Path, other: &Path) -> Result<PathBuf> {
    let a = base.canonicalize()?;
    let b = other.canonicalize()?;
    let common = a
        .components()
        .zip(b.components())
        .take_while(|(x, y)| x == y)
        .count();
    if common == 0 {
        return Ok(b);
    }
    let mut rel = PathBuf::new();
    for _ in a.components().skip(common) {
        rel.push("..");
    }
    rel.extend(b.components().skip(common));
    Ok(if rel.as_os_str().is_empty() {
        ".".into()
    } else {
        rel
    })
}

// Python sends binary frames on stdout. Both capture paths go through the
// same bounds and finiteness checks before any cache file is published.
struct Writer<'a> {
    dst: [&'a mut dyn Write; 3],
    counts: [u64; 3],
    hidden: u32,
    vocab: u32,
    layers: Vec<u32>,
}

impl Writer<'_> {
    fn accept(&mut self, split: u32, n: u32, prompt: u32, src: &mut impl Read) -> Result<()> {
        ensure!(
            split <= 2 && (2..=4097).contains(&n) && prompt <= n,
            "invalid document length or split"
        );
        let out = &mut self.dst[split as usize];
        out.write_all(&n.to_le_bytes())?;
        out.write_all(&prompt.to_le_bytes())?;
        let mut ids = vec![0; n as usize * 4];
        src.read_exact(&mut ids)?;
        ensure!(
            ids.as_chunks::<4>()
                .0
                .iter()
                .all(|x| word(x, 0) < self.vocab),
            "ID outside vocabulary"
        );
        out.write_all(&ids)?;
        let mut buf = vec![0; 65536];
        let mut pos = 0;
        let size = (1 + (1 + self.layers.len()) * self.hidden as usize) * (n as usize - 1);
        while pos < size {
            let take = (size - pos).min(buf.len() / 4);
            let part = &mut buf[..4 * take];
            src.read_exact(part)?;
            for x in part.as_chunks::<4>().0 {
                let v = f32::from_bits(word(x, 0));
                ensure!(
                    v.is_finite() && (pos >= n as usize - 1 || v >= 0.),
                    "invalid weight or hidden state"
                );
                pos += 1;
            }
            out.write_all(part)?;
        }
        self.counts[split as usize] += 1;
        Ok(())
    }

    fn import(&mut self, src: &Path) -> Result<()> {
        for (idx, line) in BufReader::new(File::open(src)?).lines().enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let s: State = serde_json::from_str(line.trim_start_matches('\u{feff}'))
                .with_context(|| format!("state line {}", idx + 1))?;
            let split = match s.split.as_str() {
                "train" => 0,
                "val" => 1,
                "cal" => 2,
                _ => bail!("expected train, cal or val"),
            };
            let n = s.input_ids.len();
            ensure!(
                (2..=4097).contains(&n),
                "expected 2..4097 contiguous tokens"
            );
            let mut buf = vec![];
            for id in s.input_ids {
                buf.extend(id.to_le_bytes());
            }
            let weights = s.weights.unwrap_or_else(|| vec![1.; n - 1]);
            ensure!(weights.len() == n - 1, "expected L-1 CE weights");
            for x in weights {
                buf.extend(x.to_le_bytes());
            }
            let planes = match self.layers.len() {
                1 if s.taps.is_empty() => vec![s.tap],
                3 if s.tap.is_empty() && s.taps.len() == 3 => s.taps,
                _ => bail!("expected tap for v21 or three taps for v31, v32, v33 or v40"),
            };
            for plane in planes.into_iter().chain([s.final_h]) {
                ensure!(
                    (n - 1..=n).contains(&plane.len()),
                    "expected L-1 or L hidden rows"
                );
                for row in plane.into_iter().take(n - 1) {
                    ensure!(row.len() == self.hidden as usize, "wrong hidden width");
                    for x in row {
                        buf.extend(x.to_le_bytes());
                    }
                }
            }
            self.accept(split, n as u32, s.prompt_len, &mut buf.as_slice())?;
        }
        Ok(())
    }

    fn capture(&mut self, m: &ArgMatches) -> Result<()> {
        let mut cmd = Command::new(arg(m, "python"));
        cmd.arg(arg(m, "hook"))
            .arg("dump")
            .arg("--target-model")
            .arg(arg(m, "target-model"))
            .arg("--corpus")
            .arg(arg(m, "corpus"))
            .arg(if self.layers.len() == 3 {
                "--tap-layers"
            } else {
                "--tap-layer"
            })
            .arg(
                self.layers
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
            )
            .arg("--hidden")
            .arg(self.hidden.to_string())
            .arg("--device")
            .arg(string(m, "device"));
        if m.get_flag("trust-remote-code") {
            cmd.arg("--trust-remote-code");
        }
        let mut child = cmd
            .stdout(Stdio::piped())
            .spawn()
            .context("start Transformers capture")?;
        let result = (|| -> Result<()> {
            let mut input = BufReader::new(child.stdout.take().unwrap());
            while !input.fill_buf()?.is_empty() {
                let mut hdr = [0; 12];
                input.read_exact(&mut hdr)?;
                self.accept(word(&hdr, 0), word(&hdr, 4), word(&hdr, 8), &mut input)?;
            }
            Ok(())
        })();
        if result.is_err() {
            let _ = child.kill();
        }
        let status = child.wait()?;
        result?;
        ensure!(status.success(), "state capture failed ({status})");
        Ok(())
    }
}

pub fn dump(m: &ArgMatches) -> Result<Value> {
    let multi = m
        .get_one::<String>("arch")
        .is_some_and(|s| matches!(s.as_str(), "v31" | "v32" | "v33" | "v40"));
    let layers = if multi {
        ensure!(
            m.value_source("tap-layer") != Some(clap::parser::ValueSource::CommandLine),
            "use --tap-layers with v31, v32, v33 or v40"
        );
        extract::tap_layers(
            m.get_one::<String>("tap-layers")
                .map_or("11,21,31", String::as_str),
        )?
        .to_vec()
    } else {
        ensure!(
            !m.contains_id("tap-layers"),
            "use --arch v31, v32, v33 or v40 for --tap-layers"
        );
        vec![number(m, "tap-layer")]
    };
    let (out, bridge, donor) = (arg(m, "out-dir"), arg(m, "bridge"), arg(m, "donor-engram"));
    let b = json_file(&bridge.join("bridge.json"))?;
    let d = json_file(&donor.join("donor.json"))?;
    ensure!(
        b["donor_base"] == d["donor_base"] && b["donor_vocab"] == d["donor_vocab"],
        "bridge and donor checkpoint disagree"
    );
    // Do not replace a usable cache's head if capture later rejects a document.
    let head_path = out.join("target_head.bin");
    let head = PendingFile::reserve(&head_path)?;
    let (vocab, hidden) = extract::target_head(arg(m, "target-model"), &head.tmp)?;
    let special = m
        .get_one::<u32>("special-base")
        .copied()
        .unwrap_or(vocab.min(120_000));
    ensure!(
        (2..=1 << 24).contains(&vocab)
            && (1..=65536).contains(&hidden)
            && special > 0
            && special <= vocab
            && meta_u32(&b, "target_vocab")? <= vocab,
        "bad target dimensions"
    );
    let lut_tag = tag(&fs::read(bridge.join("target_to_donor_lut.bin"))?);
    let table_tag = tag(&read_prefix::<4096>(&donor.join("donor.egm"))?);
    ensure!(
        b["lut_tag"] == lut_tag && d["table_tag"] == table_tag,
        "input tag mismatch"
    );
    let format = if multi { "EPCASEQ3" } else { "EPCASEQ1" };
    let mut hdr = format.as_bytes().to_vec();
    for v in [
        layers.len() as u32,
        hidden,
        vocab,
        special,
        meta_u32(&b, "target_base")?,
        meta_u32(&b, "donor_base")?,
        layers[0],
        if multi {
            layers[1] | layers[2] << 16
        } else {
            0
        },
    ] {
        hdr.extend(v.to_le_bytes());
    }
    hdr.extend(lut_tag.to_le_bytes());
    hdr.extend(table_tag.to_le_bytes());
    let mut counts = [0; 3];
    let cal_path = out.join("cal/sequences.bin");
    let (cal_file, handle) = PendingFile::new(&cal_path)?;
    let mut cal = std::io::BufWriter::new(handle);
    cal.write_all(&hdr)?;
    write_file(&out.join("sequences.bin"), |train| {
        write_file(&out.join("val/sequences.bin"), |val| {
            train.write_all(&hdr)?;
            val.write_all(&hdr)?;
            let mut writer = Writer {
                dst: [train, val, &mut cal],
                counts,
                layers: layers.clone(),
                hidden,
                vocab,
            };
            if m.get_flag("states") {
                writer.import(arg(m, "corpus"))?;
            } else {
                writer.capture(m)?;
            }
            counts = writer.counts;
            ensure!(
                counts[..2].iter().all(|&n| n > 0),
                "provide both train and val documents"
            );
            cal.flush()?;
            Ok(())
        })
    })?;
    drop(cal);
    if counts[2] > 0 {
        cal_file.publish()?;
    }
    head.publish()?;
    let mut doc = json!({"format":format,"train":counts[0],"val":counts[1],"vocab":vocab,"hidden":hidden,
        "bridge":relative_to(out,bridge)?,"donor":relative_to(out,donor)?});
    if counts[2] > 0 {
        doc["cal"] = json!(counts[2]);
    }
    if multi {
        doc["tap_layers"] = json!(layers);
    }
    write_json(&out.join("cache.json"), &doc)?;
    Ok(doc)
}

fn verify(path: &Path, seq: &[u8; 56]) -> Result<Value> {
    verify_payload(path, seq, &path.with_file_name("cues.bin"))
}

fn verify_payload(path: &Path, seq: &[u8; 56], cues: &Path) -> Result<Value> {
    let h = read_prefix::<4096>(path)?;
    let u = |i| word(&h, i);
    let f = |i| f32::from_bits(u(i));
    let (hidden, vocab, e) = (u(20), u(24), u(28));
    let multi = &seq[..8] == b"EPCASEQ3";
    let prospective = u(8) == 40;
    let selective = prospective || u(8) == 33;
    let v32 = u(8) == 32 || selective;
    let dv = u(40);
    if selective {
        ensure!(
            matches!(dv, 256 | 512) && (0.0..=1.0).contains(&f(2048)) && u(2052) <= 2,
            "invalid selective gate settings or d_v"
        );
    } else {
        ensure!(dv == 256, "invalid legacy d_v");
    }
    if multi {
        let valid = if prospective {
            &h[..8] == b"EPCAW040" && matches!(u(16), 52 | 53)
        } else if selective {
            &h[..8] == b"EPCAW033" && matches!(u(16), 39 | 40)
        } else if v32 {
            &h[..8] == b"EPCAW032" && matches!(u(16), 33 | 34)
        } else {
            &h[..8] == b"EPCAW031" && u(8) == 31 && matches!(u(16), 19 | 28)
        };
        ensure!(
            valid
                && u(68) == 1
                && u(112) == word(seq, 36)
                && (0.0..=1.0).contains(&f(116))
                && (f(116) == 0.
                    || ((v32 || u(16) == 28)
                        && u(120) != u(124)
                        && u(120) < vocab
                        && u(124) < vocab)),
            "invalid multi-tap adapter"
        );
    } else {
        ensure!(
            &h[..8] == b"EPCAW001" && u(8) == 1 && u(16) == 17,
            "invalid v21 adapter"
        );
    }
    ensure!(
        u(12) == 4096
            && hidden == word(seq, 12)
            && vocab == word(seq, 16)
            && e > 0
            && e <= 24 * 4096
            && e % 768 == 0
            && [u(32), u(36), u(40), u(44), u(48)] == [8, 64, dv, 8, 4]
            && h[52..64] == seq[20..32]
            && matches!(u(64), 1 | 2 | 4 | 8)
            && u(68) <= 1
            && u(92) == word(seq, 32)
            && h[96..112] == seq[40..56],
        "invalid EPCA manifest or mismatched cache"
    );
    ensure!(
        [f(72), f(76), f(80)].iter().all(|v| v.is_finite())
            && f(72) > 0.
            && f(76) > 0.
            && f(80) >= 0.
            && f(84) == 0.15
            && f(88) == 1e-5,
        "invalid gate or scale"
    );
    let mut offset = 4096;
    let mut shapes = vec![
        ("F0", 256, e),
        ("W_K0", 512, e),
        ("F1", 256, e),
        ("W_K1", 512, e),
        ("U_K", 512, hidden),
        ("b_K", 1, 512),
        ("W_Q", 512, hidden),
        ("gamma_Q", 1, 512),
        ("gamma_K", 1, 512),
        ("dist_bias", 8, 8),
        ("sink_key", 8, 64),
        ("sink_bias", 1, 8),
        ("W_V1", dv, 512),
        ("W_V2", 512, dv),
        ("W_g", 8, hidden),
        ("b_g", 1, 8),
        ("W_out", hidden, 512),
    ];
    if multi {
        for (i, name) in [
            (4, "U_K_tap_0"),
            (6, "W_Q_P"),
            (7, "gamma_Q_P"),
            (9, "pos_bias_P"),
            (10, "sink_key_P"),
            (11, "sink_bias_P"),
            (14, "W_g_P"),
            (15, "b_g_P"),
        ] {
            shapes[i].0 = name;
        }
        shapes.extend([("U_K_tap_1", 512, hidden), ("U_K_tap_2", 512, hidden)]);
        if v32 || u(16) == 28 {
            shapes.extend([
                ("W_Q_R", 512, hidden),
                ("gamma_Q_R", 1, 512),
                ("W_g_R", 8, hidden),
                ("b_g_R", 1, 8),
                ("pos_bias_R", 8, 8),
                ("sink_key_R", 8, 64),
                ("sink_bias_R", 1, 8),
                ("W_rho", 8, hidden),
                ("b_rho", 1, 8),
            ]);
        }
    }
    if v32 {
        shapes.extend([
            ("gamma_K_L", 1, 512),
            ("W_V_L", 512, 512),
            ("gamma_V_L", 1, 512),
            ("b_L", 1, 8),
            ("lambda_L_logit", 1, 1),
        ]);
        if matches!(u(16), 34 | 40 | 53) {
            shapes.push(("order_gate_L", 1, 6));
        }
    }
    if selective {
        shapes.extend([
            ("b_demand", 1, 1),
            ("W_demand", 16, hidden),
            ("b_demand_hidden", 1, 16),
            ("w_demand", 1, 19),
            ("w_coherence", 1, 12),
            ("b_coherence", 1, 1),
        ]);
    }
    let b1 = shapes.len();
    if prospective {
        shapes.extend([
            ("W_ret", 128, 4 * hidden),
            ("W_Q_0", 512, hidden),
            ("gamma_Q_0", 1, 512),
            ("W_g_0", 8, hidden),
            ("b_g_0", 1, 8),
            ("sink_key_0", 8, 64),
            ("sink_bias_0", 1, 8),
            ("W_rho_0", 8, hidden),
            ("b_rho_0", 1, 8),
            ("U_K_0_down", 16, 3 * hidden),
            ("U_K_0_up", 512, 16),
            ("gamma_K_0", 1, 512),
            ("b_K_0", 1, 512),
        ]);
    }
    for (i, (name, r, c)) in shapes.into_iter().enumerate() {
        let pos = if i < b1 {
            128 + i * 48
        } else {
            2112 + (i - b1) * 48
        };
        let size = u64::from(r) * u64::from(c) * 4;
        let mut id = [0; 24];
        id[..name.len()].copy_from_slice(name.as_bytes());
        ensure!(
            h[pos..pos + 24] == id
                && u(pos + 24) == r
                && u(pos + 28) == c
                && wide(&h, pos + 32) == offset
                && wide(&h, pos + 40) == size,
            "invalid EPCA tensor {name}"
        );
        offset += size;
    }
    ensure!(
        fs::metadata(path)?.len() == offset,
        "EPCA payload size mismatch"
    );
    let mut input = BufReader::new(File::open(path)?);
    let mut buffer = vec![0; 65536];
    input.read_exact(&mut buffer[..4096])?;
    let mut left = offset - 4096;
    while left > 0 {
        let n = left.min(buffer.len() as u64) as usize;
        input.read_exact(&mut buffer[..n])?;
        ensure!(
            buffer[..n]
                .as_chunks::<4>()
                .0
                .iter()
                .all(|x| f32::from_bits(word(x, 0)).is_finite()),
            "nonfinite EPCA payload"
        );
        left -= n as u64;
    }
    let mut result = json!({
        "format": if selective {"epca-selective-v33-f32-le-row-major"} else if v32 {"epca-ecphoric-v32-f32-le-row-major"} else if multi {"EPCAW031"} else {"EPCAW001"},
        "tensors":u(16),"bytes":offset,"shards":u(64),
        "tau_margin":f(72),"delta_margin":f(76),"alpha":f(80),"folded_scale":f(84)
    });
    if v32 {
        result["magic"] = json!(if selective { "EPCAW033" } else { "EPCAW032" });
        if selective {
            result["d_v"] = json!(dv);
            result["fact_gate_threshold"] = json!(f(2048));
            result["fact_gate_power"] = json!(u(2052));
        }
        result["order_gate"] = json!(matches!(u(16), 34 | 40 | 53));
    }
    if prospective {
        let n = u(2068) as usize;
        ensure!(
            matches!(u(2056), 8 | 16 | 32)
                && (0.0..=0.25).contains(&f(2060))
                && f(2064).is_finite()
                && (1..=32768).contains(&n)
                && u(2072) == 128,
            "invalid prospective manifest"
        );
        ensure!(
            fs::metadata(cues)?.len() == 16 + 528 * n as u64,
            "invalid cues.bin length"
        );
        let raw = fs::read(cues)?;
        let digest = Sha256::digest(&raw);
        ensure!(
            &raw[..8] == b"EPCART40"
                && word(&raw, 8) == n as u32
                && word(&raw, 12) == 128
                && digest[..] == h[2076..2108],
            "invalid cues.bin or SHA-256 mismatch"
        );
        let mut seen = std::collections::HashSet::new();
        ensure!(
            raw[16..16 + n * 16]
                .chunks_exact(16)
                .all(|g| seen.insert(g) && g.chunks_exact(4).all(|x| word(x, 0) < u(60)))
                && raw[16 + n * 16..]
                    .chunks_exact(4)
                    .all(|x| f32::from_bits(word(x, 0)).is_finite()),
            "invalid cue payload"
        );
        result["magic"] = json!("EPCAW040");
        result["format"] = json!("epca-prospective-v40-f32-le-row-major");
        result["cue_count"] = json!(n);
        result["retriever_rank"] = json!(128);
        result["prospective_k"] = json!(u(2056));
        result["rho_0_cap"] = json!(f(2060));
        result["tau_cue"] = json!(f(2064));
        result["cues_sha256"] = json!(format!("{digest:x}"));
    }
    if multi {
        result["rho_cap"] = json!(f(116));
        result["tap_layers"] = json!([u(92), u(112) & 65535, u(112) >> 16]);
    }
    Ok(result)
}

pub fn inventory(mode: &str, m: &ArgMatches) -> Result<Value> {
    let mut command = Command::new(arg(m, "exe"));
    command.arg(format!("--{mode}"));
    for id in m.ids() {
        let key = id.as_str();
        if key == "exe" || key == "projection" {
            continue;
        }
        if let Ok(Some(paths)) = m.try_get_many::<PathBuf>(key) {
            for path in paths {
                command.arg(format!("--{key}")).arg(path);
            }
        } else if let Ok(Some(n)) = m.try_get_one::<u32>(key) {
            command.arg(format!("--{key}")).arg(n.to_string());
        }
    }
    let output = command
        .output()
        .context("launch epca_cue_inventory, check --exe")?;
    ensure!(
        output.status.success(),
        "inventory failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let dir = arg(m, "out-dir");
    let path = match mode {
        "extract-cues" => m
            .get_one::<PathBuf>("cues-meta")
            .cloned()
            .unwrap_or_else(|| dir.join("cues_meta.bin")),
        "project-shard" => dir.join(format!("cue_shard_r{}.bin", number(m, "rank"))),
        _ => dir.join("cue_inventory.bin"),
    };
    let h = read_prefix::<88>(&path)?;
    let count = word(&h, 8);
    let (magic, rank, stride) = match mode {
        "extract-cues" => (b"EPCAMET1", u32::MAX, 20),
        "project-shard" => (b"EPCASHD1", number(m, "rank"), 8212),
        _ => (b"EPCACUE1", u32::MAX, 8212),
    };
    ensure!(
        &h[..8] == magic
            && (1..=32768).contains(&count)
            && word(&h, 12) == rank
            && fs::metadata(&path)?.len() == 88 + u64::from(count) * stride,
        "invalid inventory output"
    );
    Ok(json!({"file":path,"cue_count":count}))
}

fn adapter_file(path: &Path) -> Result<PathBuf> {
    if !path.is_dir() {
        return Ok(path.to_owned());
    }
    let mut found = None;
    for entry in fs::read_dir(path)? {
        let file = entry?.path();
        if file.extension().is_some_and(|s| s == "epca") {
            ensure!(found.is_none(), "ambiguous adapter directory");
            found = Some(file);
        }
    }
    found.context("missing .epca in import directory")
}

pub fn invoke(m: &ArgMatches, calibrate: bool) -> Result<Value> {
    let cache = arg(m, "cache");
    let root = if calibrate && !cache.join("cache.json").exists() {
        cache.parent().context("missing cache root")?
    } else {
        cache
    };
    let meta = json_file(&root.join("cache.json"))?;
    let donor = root.join(meta["donor"].as_str().context("missing donor")?);
    let bridge = if calibrate {
        root.join(meta["bridge"].as_str().context("missing bridge")?)
    } else {
        arg(m, "bridge").to_owned()
    };
    let seq = if calibrate {
        root.join("val/sequences.bin")
    } else {
        root.join("sequences.bin")
    };
    let header = read_prefix::<56>(&seq)?;
    let multi = &header[..8] == b"EPCASEQ3" && word(&header, 8) == 3;
    let packed = word(&header, 36);
    let layers = [word(&header, 32), packed & 65535, packed >> 16];
    ensure!(
        (multi && layers[0] < layers[1] && layers[1] < layers[2])
            || (&header[..8] == b"EPCASEQ1" && word(&header, 8) == 1),
        "invalid sequence header"
    );
    ensure!(
        tag(&fs::read(bridge.join("target_to_donor_lut.bin"))?) == wide(&header, 40)
            && tag(&read_prefix::<4096>(&donor.join("donor.egm"))?) == wide(&header, 48),
        "bridge or table does not match cache"
    );
    let head = root.join("target_head.bin");
    let mut inputs = vec![
        seq.clone(),
        head.clone(),
        root.join("cache.json"),
        bridge.join("target_to_donor_lut.bin"),
        bridge.join("anchors.bin"),
        donor.join("donor.egm"),
    ];
    let stage0 = !calibrate && m.get_flag("stage0-ceilings");
    let prospective =
        !calibrate && (stage0 || m.get_one::<String>("arch").is_some_and(|v| v == "v40"));
    let training = prospective && m.contains_id("cue-inventory");
    if prospective {
        ensure!(
            multi
                && (training || stage0)
                && !m.get_flag("joint")
                && (m.contains_id("import-v33") != m.contains_id("import-v32")),
            "v40 requires one frozen import and --cue-inventory for training"
        );
        inputs.push(root.join("val/sequences.bin"));
        inputs.push(root.join("cal/sequences.bin"));
        if training {
            inputs.push(arg(m, "cue-inventory").to_owned());
        }
        if let Some(path) = m.get_one::<PathBuf>("import-v33") {
            let file = adapter_file(path)?;
            ensure!(
                verify(&file, &header)?["magic"] == "EPCAW033",
                "expected v33 reader"
            );
            inputs.push(file);
        }
    } else if !calibrate {
        for key in [
            "import-v33",
            "cue-inventory",
            "prospective-k",
            "tau-cue",
            "report",
        ] {
            ensure!(!m.contains_id(key), "--{key} requires v40");
        }
    }
    if calibrate {
        inputs.push(arg(m, "weights").to_owned());
    } else {
        if let Some(path) = m.get_one::<PathBuf>("import-v32") {
            ensure!(
                verify(&adapter_file(path)?, &header)?["magic"] == "EPCAW032",
                "expected v32 reader"
            );
            inputs.push(adapter_file(path)?);
        }
        for key in ["fit-prefix", "cot-fit-prefix"] {
            for path in m.get_many::<PathBuf>(key).into_iter().flatten() {
                let file = extract::fit_file(path);
                ensure!(
                    read_prefix::<56>(&file)? == header,
                    "mismatched {key} cache"
                );
                inputs.push(file);
            }
        }
    }
    let check_output = |path: &Path| -> Result<()> {
        if let Ok(path) = path.canonicalize() {
            ensure!(
                !inputs
                    .iter()
                    .any(|input| input.canonicalize().is_ok_and(|p| p == path)),
                "output would overwrite an input file"
            );
        }
        Ok(())
    };
    let mut command = Command::new(arg(m, "exe"));
    command
        .arg("--cache")
        .arg(seq)
        .arg("--head")
        .arg(head)
        .arg("--bridge")
        .arg(bridge)
        .arg("--donor")
        .arg(donor)
        .arg("--shards")
        .arg(string(m, "shards"));
    let out = m.get_one::<PathBuf>("out").map(PathBuf::as_path);
    let stage_only = prospective && !training;
    let cues_path = out.map(|p| p.with_file_name("cues.bin"));
    let mut cues = None;
    let mut experiment = None;
    if prospective {
        let report = m
            .get_one::<PathBuf>("report")
            .cloned()
            .or_else(|| {
                out.map(|p| {
                    if stage_only {
                        p.to_owned()
                    } else {
                        p.with_extension("json")
                    }
                })
            })
            .context("specify --report or --out")?;
        check_output(&report)?;
        ensure!(
            stage_only || (out != Some(&report) && Some(&report) != cues_path.as_ref()),
            "use distinct report and weights paths"
        );
        experiment = Some(report);
    }
    let experiment_file = experiment
        .as_deref()
        .map(PendingFile::reserve)
        .transpose()?;
    if let Some(report) = &experiment_file {
        command.arg("--report").arg(&report.tmp);
        if stage0 {
            command.arg("--stage0-ceilings");
        }
        for key in ["import-v33", "cue-inventory"] {
            if let Some(path) = m.get_one::<PathBuf>(key) {
                command.arg(format!("--{key}")).arg(path);
            }
        }
        for key in ["prospective-k", "tau-cue"] {
            if let Some(v) = m.get_one::<String>(key) {
                ensure!(v.parse::<f32>()?.is_finite(), "invalid {key}");
                command.arg(format!("--{key}")).arg(v);
            }
        }
        if training {
            let file = cues_path.as_deref().context("v40 training needs --out")?;
            check_output(file)?;
            let pending = PendingFile::reserve(file)?;
            command.arg("--cues-out").arg(&pending.tmp);
            cues = Some(pending);
        }
    }
    let output = out
        .filter(|_| !stage_only)
        .map(PendingFile::reserve)
        .transpose()?;
    if let Some(file) = &output {
        check_output(file.path)?;
        command.arg("--out").arg(&file.tmp);
    }
    let report_path;
    let mut report = None;
    let mut selective_report = false;
    if calibrate {
        let weights = arg(m, "weights");
        selective_report = verify(weights, &header)?["magic"] == "EPCAW033";
        let budget = string(m, "max-loss-rate").parse::<f64>()?;
        ensure!((0.0..=1.0).contains(&budget), "expected loss rate in [0,1]");
        report_path = m.get_one::<PathBuf>("report").cloned().unwrap_or_else(|| {
            let mut name = weights.as_os_str().to_owned();
            name.push(".calibration.json");
            name.into()
        });
        check_output(&report_path)?;
        ensure!(out != Some(&report_path), "use distinct output paths");
        let file = PendingFile::reserve(&report_path)?;
        command
            .arg("--weights")
            .arg(weights)
            .arg("--report")
            .arg(&file.tmp)
            .arg("--max-loss-rate")
            .arg(budget.to_string());
        report = Some(file);
    } else {
        let arch = m.get_one::<String>("arch").map_or(
            if prospective {
                "v40"
            } else if multi {
                "v31"
            } else {
                "v21"
            },
            String::as_str,
        );
        ensure!(
            multi == (arch != "v21"),
            "architecture disagrees with cache"
        );
        let explicit = |key| m.value_source(key) == Some(clap::parser::ValueSource::CommandLine);
        if arch == "v33" || prospective {
            let threshold = string(m, "fact-gate-threshold").parse::<f32>()?;
            ensure!(
                (0.0..=1.0).contains(&threshold),
                "invalid fact gate threshold"
            );
            ensure!(
                (1..=i32::MAX as u32 - 4).contains(&number(m, "gate-epochs")),
                "invalid gate epochs"
            );
            for key in [
                "gate-supervision",
                "d-v",
                "fact-gate-threshold",
                "fact-gate-power",
            ] {
                command.arg(format!("--{key}")).arg(string(m, key));
            }
            command
                .arg("--gate-epochs")
                .arg(number(m, "gate-epochs").to_string());
            if let Some(path) = m.get_one::<PathBuf>("import-v32") {
                command.arg("--import-v32").arg(path);
            }
            for key in ["freeze-reader", "joint"] {
                if m.get_flag(key) {
                    command.arg(format!("--{key}"));
                }
            }
        } else {
            for key in [
                "gate-supervision",
                "gate-epochs",
                "d-v",
                "fact-gate-threshold",
                "fact-gate-power",
                "import-v32",
                "freeze-reader",
                "joint",
            ] {
                ensure!(!explicit(key), "--{key} requires --arm v33");
            }
        }
        for key in ["fit-prefix", "cot-fit-prefix"] {
            for path in m.get_many::<PathBuf>(key).into_iter().flatten() {
                command.arg(format!("--{key}")).arg(extract::fit_file(path));
            }
        }
        if matches!(arch, "v32" | "v33" | "v40") {
            let importance = string(m, "error-importance").parse::<f32>()?;
            ensure!(
                importance.is_finite() && importance >= 0.,
                "invalid error importance"
            );
            if m.get_flag("order-gate") {
                command.arg("--order-gate");
            } else if m.get_flag("no-order-gate") || (!prospective && !m.contains_id("import-v32"))
            {
                command.arg("--no-order-gate");
            }
            command
                .arg("--error-importance")
                .arg(importance.to_string());
        } else {
            ensure!(
                !m.get_flag("order-gate")
                    && !m.get_flag("no-order-gate")
                    && m.value_source("error-importance")
                        != Some(clap::parser::ValueSource::CommandLine),
                "local training options require --arch v32 or v33"
            );
        }
        if let Some(spec) = m.get_one::<String>("tap-layers") {
            ensure!(
                multi && extract::tap_layers(spec)? == layers,
                "tap layers disagree with cache"
            );
        }
        let cap = string(m, "rho-cap").parse::<f32>()?;
        ensure!(
            (0.0..=1.0).contains(&cap) && (multi || cap == 0.),
            "invalid rho-cap"
        );
        if multi {
            command.args(["--arch", arch, "--rho-cap", string(m, "rho-cap")]);
            command
                .arg("--tap-layers")
                .arg(format!("{},{},{}", layers[0], layers[1], layers[2]));
            for name in ["think-open", "think-close"] {
                command
                    .arg(format!("--{name}"))
                    .arg(number(m, name).to_string());
            }
            for name in ["margin-weight", "margin-target"] {
                let v = string(m, name).parse::<f32>()?;
                ensure!(v.is_finite() && v >= 0., "invalid {name}");
                command.arg(format!("--{name}")).arg(v.to_string());
            }
        }
        ensure!(number(m, "epochs") > 0, "epochs must be positive");
        command.arg("--epochs").arg(number(m, "epochs").to_string());
        for name in ["lr", "kl-retain", "kl-shuf"] {
            let val = string(m, name).parse::<f32>()?;
            ensure!(
                val.is_finite() && val >= 0. && (name != "lr" || val > 0.),
                "invalid {name}"
            );
            command.arg(format!("--{name}")).arg(val.to_string());
        }
    }
    let status = command
        .stdout(Stdio::inherit())
        .status()
        .context("launch epca_train, check --exe")?;
    ensure!(status.success(), "CUDA trainer failed ({status})");
    let mut result = match &output {
        Some(file) if training => verify_payload(&file.tmp, &header, &cues.as_ref().unwrap().tmp)?,
        Some(file) => verify(&file.tmp, &header)?,
        None => json!({}),
    };
    if let Some(report) = experiment_file {
        let data = json_file(&report.tmp)?;
        let val = &data["val"];
        ensure!(
            val["A_b1_frozen"]["tokens"].as_u64().is_some_and(|v| v > 0),
            "missing B1 report"
        );
        if stage0 {
            for key in ["veto_oracle", "amplitude_oracle", "pathway_oracle"] {
                ensure!(val[key]["nll"].is_number(), "missing {key}");
            }
        }
        if training {
            ensure!(
                result["magic"] == "EPCAW040"
                    && data["cal"]["rho_0_cap"].as_f64().map(|v| v as f32)
                        == result["rho_0_cap"].as_f64().map(|v| v as f32)
                    && data["cal"]["prospective_k"] == result["prospective_k"],
                "v40 report mismatch"
            );
            for key in [
                "B_prime_oracle_cue_nodonor",
                "C_oracle_cue_real_donor",
                "D_noisy_cue_real_donor",
                "E_v40_learned_real_donor",
                "F_v40_learned_shuf_b0",
            ] {
                ensure!(
                    val[key]["tokens"] == val["A_b1_frozen"]["tokens"]
                        && val[key]["vs_A_b1_frozen"]["p"].is_number(),
                    "missing {key}"
                );
            }
        }
        result["report"] = json!(report.path);
        result["val"] = val.clone();
        result["cal"] = data["cal"].clone();
        if let Some(cue) = cues {
            cue.publish()?;
        }
        report.publish()?;
    } else if !calibrate {
        let arch = m.get_one::<String>("arch").map(String::as_str);
        let local = matches!(arch, Some("v32" | "v33"));
        ensure!(
            local == result["order_gate"].is_boolean()
                && (arch == Some("v33")) == (result["magic"] == "EPCAW033")
                && (!local
                    || m.contains_id("import-v32")
                    || result["order_gate"] == m.get_flag("order-gate")),
            "trainer returned a different architecture"
        );
        if arch == Some("v33") {
            ensure!(
                result["d_v"] == string(m, "d-v").parse::<u32>()?
                    && result["fact_gate_power"] == string(m, "fact-gate-power").parse::<u32>()?
                    && result["fact_gate_threshold"].as_f64().map(|v| v as f32)
                        == Some(string(m, "fact-gate-threshold").parse::<f32>()?),
                "trainer returned different gate settings"
            );
            result["gate_supervision"] = json!(string(m, "gate-supervision"));
            result["freeze_reader"] = json!(m.get_flag("freeze-reader"));
        }
    }
    if let Some(file) = &report {
        let grid = json_file(&file.tmp)?;
        ensure!(
            grid["fact_gate_power"].is_number() == selective_report
                && grid["fact_gate_threshold"].is_number() == selective_report
                && grid["tokens"].as_u64().is_some_and(|n| n > 0)
                && grid["alpha"].as_f64().is_some_and(|v| v >= 0.0)
                && grid["tau_margin"].as_f64().is_some_and(|v| v > 0.0)
                && grid["grid"].as_array().is_some_and(|g| g.len()
                    == if selective_report { 1872 } else { 64 }
                    && g.iter().any(|r| r["feasible"] == true
                        && r["fact_gate_threshold"].as_f64().map(|v| v as f32)
                            == grid["fact_gate_threshold"].as_f64().map(|v| v as f32)
                        && r["fact_gate_power"] == grid["fact_gate_power"]
                        && r["alpha"].as_f64().map(|v| v as f32)
                            == grid["alpha"].as_f64().map(|v| v as f32)
                        && r["tau_margin"].as_f64().map(|v| v as f32)
                            == grid["tau_margin"].as_f64().map(|v| v as f32))),
            "invalid calibration report"
        );
        if output.is_some() {
            for key in [
                "alpha",
                "tau_margin",
                "delta_margin",
                "fact_gate_threshold",
                "fact_gate_power",
            ] {
                ensure!(
                    grid[key].as_f64().map(|v| v as f32) == result[key].as_f64().map(|v| v as f32),
                    "calibration report disagrees with weights for {key}"
                );
            }
        }
        result["calibration"] = json!({"alpha":grid["alpha"],"tau_margin":grid["tau_margin"],
            "tokens":grid["tokens"],"report":file.path});
        if selective_report {
            for key in ["fact_gate_threshold", "fact_gate_power"] {
                result["calibration"][key] = grid[key].clone();
            }
        }
    }
    if let Some(file) = output {
        file.publish()?;
    }
    if let Some(file) = report {
        file.publish()?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_invalid_frames() {
        let (mut a, mut b, mut c) = (Vec::new(), Vec::new(), Vec::new());
        let mut w = Writer {
            dst: [&mut a, &mut b, &mut c],
            counts: [0; 3],
            hidden: 1,
            vocab: 3,
            layers: vec![13],
        };
        let mut data = vec![0; 20];
        data[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(w.accept(0, 2, 1, &mut data.as_slice()).is_err());
        assert!(w.accept(3, 2, 1, &mut data.as_slice()).is_err());
        data.fill(0);
        w.accept(2, 2, 1, &mut data.as_slice()).unwrap();
        assert_eq!(w.counts, [0, 0, 1]);
    }
}
