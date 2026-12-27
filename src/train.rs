//! Capture and training orchestration. Keep the cache portable and validate
//! both the CUDA process exit status and its binary output.
use crate::{PendingFile, arg, extract, json_file, number, string, tag, write_file, write_json};
use anyhow::{Context, Result, bail, ensure};
use clap::ArgMatches;
use serde::Deserialize;
use serde_json::{Value, json};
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
    dst: [&'a mut dyn Write; 2],
    counts: [u64; 2],
    hidden: u32,
    vocab: u32,
    layers: Vec<u32>,
}

impl Writer<'_> {
    fn accept(&mut self, split: u32, n: u32, prompt: u32, src: &mut impl Read) -> Result<()> {
        ensure!(
            split <= 1 && (2..=4097).contains(&n) && prompt <= n,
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
                _ => bail!("expected train or val"),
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
                _ => bail!("expected tap for v21 or three taps for v31 or v32"),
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
        .is_some_and(|s| s == "v31" || s == "v32");
    let layers = if multi {
        ensure!(
            m.value_source("tap-layer") != Some(clap::parser::ValueSource::CommandLine),
            "use --tap-layers with v31 or v32"
        );
        extract::tap_layers(
            m.get_one::<String>("tap-layers")
                .map_or("11,21,31", String::as_str),
        )?
        .to_vec()
    } else {
        ensure!(
            !m.contains_id("tap-layers"),
            "use --arch v31 or v32 for --tap-layers"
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
    let mut counts = [0; 2];
    write_file(&out.join("sequences.bin"), |train| {
        write_file(&out.join("val/sequences.bin"), |val| {
            train.write_all(&hdr)?;
            val.write_all(&hdr)?;
            let mut writer = Writer {
                dst: [train, val],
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
                counts.iter().all(|&n| n > 0),
                "provide both train and val documents"
            );
            Ok(())
        })
    })?;
    head.publish()?;
    let mut doc = json!({"format":format,"train":counts[0],"val":counts[1],"vocab":vocab,"hidden":hidden,
        "bridge":relative_to(out,bridge)?,"donor":relative_to(out,donor)?});
    if multi {
        doc["tap_layers"] = json!(layers);
    }
    write_json(&out.join("cache.json"), &doc)?;
    Ok(doc)
}

fn verify(path: &Path, seq: &[u8; 56]) -> Result<Value> {
    let h = read_prefix::<4096>(path)?;
    let u = |i| word(&h, i);
    let f = |i| f32::from_bits(u(i));
    let (hidden, vocab, e) = (u(20), u(24), u(28));
    let multi = &seq[..8] == b"EPCASEQ3";
    let v32 = u(8) == 32;
    if multi {
        let valid = if v32 {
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
            && [u(32), u(36), u(40), u(44), u(48)] == [8, 64, 256, 8, 4]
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
        ("W_V1", 256, 512),
        ("W_V2", 512, 256),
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
        if u(16) == 34 {
            shapes.push(("order_gate_L", 1, 6));
        }
    }
    for (i, (name, r, c)) in shapes.into_iter().enumerate() {
        let pos = 128 + i * 48;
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
        "format": if v32 {"epca-ecphoric-v32-f32-le-row-major"} else if multi {"EPCAW031"} else {"EPCAW001"},
        "tensors":u(16),"bytes":offset,"shards":u(64),
        "tau_margin":f(72),"delta_margin":f(76),"alpha":f(80),"folded_scale":f(84)
    });
    if v32 {
        result["magic"] = json!("EPCAW032");
        result["order_gate"] = json!(u(16) == 34);
    }
    if multi {
        result["rho_cap"] = json!(f(116));
        result["tap_layers"] = json!([u(92), u(112) & 65535, u(112) >> 16]);
    }
    Ok(result)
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
    if calibrate {
        inputs.push(arg(m, "weights").to_owned());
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
    let output = out.map(PendingFile::reserve).transpose()?;
    if let Some(file) = &output {
        check_output(file.path)?;
        command.arg("--out").arg(&file.tmp);
    }
    let report_path;
    let mut report = None;
    if calibrate {
        let weights = arg(m, "weights");
        verify(weights, &header)?;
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
        let arch = m
            .get_one::<String>("arch")
            .map_or(if multi { "v31" } else { "v21" }, String::as_str);
        ensure!(
            multi == (arch != "v21"),
            "architecture disagrees with cache"
        );
        if arch == "v32" {
            let importance = string(m, "error-importance").parse::<f32>()?;
            ensure!(
                importance.is_finite() && importance >= 0.,
                "invalid error importance"
            );
            command
                .arg(if m.get_flag("order-gate") {
                    "--order-gate"
                } else {
                    "--no-order-gate"
                })
                .arg("--error-importance")
                .arg(importance.to_string());
        } else {
            ensure!(
                !m.get_flag("order-gate")
                    && !m.get_flag("no-order-gate")
                    && m.value_source("error-importance")
                        != Some(clap::parser::ValueSource::CommandLine),
                "local training options require --arch v32"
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
        Some(file) => verify(&file.tmp, &header)?,
        None => json!({}),
    };
    if !calibrate {
        let v32 = m.get_one::<String>("arch").is_some_and(|s| s == "v32");
        ensure!(
            v32 == result["order_gate"].is_boolean()
                && (!v32 || result["order_gate"] == m.get_flag("order-gate")),
            "trainer returned a different architecture"
        );
    }
    if let Some(file) = &report {
        let grid = json_file(&file.tmp)?;
        ensure!(
            grid["tokens"].as_u64().is_some_and(|n| n > 0)
                && grid["alpha"].as_f64().is_some_and(|v| v >= 0.0)
                && grid["tau_margin"].as_f64().is_some_and(|v| v > 0.0)
                && grid["grid"].as_array().is_some_and(|g| g.len() == 64
                    && g.iter().any(|r| r["feasible"] == true
                        && r["alpha"] == grid["alpha"]
                        && r["tau_margin"] == grid["tau_margin"])),
            "invalid calibration report"
        );
        if output.is_some() {
            for key in ["alpha", "tau_margin", "delta_margin"] {
                ensure!(
                    grid[key].as_f64().map(|v| v as f32) == result[key].as_f64().map(|v| v as f32),
                    "calibration report disagrees with weights for {key}"
                );
            }
        }
        result["calibration"] = json!({"alpha":grid["alpha"],"tau_margin":grid["tau_margin"],
            "tokens":grid["tokens"],"report":file.path});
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
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let mut w = Writer {
            dst: [&mut a, &mut b],
            counts: [0; 2],
            hidden: 1,
            vocab: 3,
            layers: vec![13],
        };
        let mut data = vec![0; 20];
        data[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(w.accept(0, 2, 1, &mut data.as_slice()).is_err());
        assert!(w.accept(2, 2, 1, &mut data.as_slice()).is_err());
    }
}
