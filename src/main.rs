//! InTooDeep command-line entry point.
mod bridge;
mod evaluate;
mod extract;
mod train;

use anyhow::{Context, Result, ensure};
use clap::{Arg, ArgAction, ArgMatches, Command, value_parser};
use serde_json::Value;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

fn opt(name: &'static str, help: &'static str) -> Arg {
    Arg::new(name).long(name).help(help)
}

fn path(name: &'static str, help: &'static str) -> Arg {
    opt(name, help).value_parser(value_parser!(PathBuf))
}

fn required(name: &'static str, help: &'static str) -> Arg {
    path(name, help).required(true)
}

fn cli() -> Command {
    let target = required(
        "target-model",
        "Local target checkpoint directory or tokenizer.json",
    );
    let bridge = required("bridge", "Directory produced by bridge");
    let out = required("out", "Output file");
    let out_dir = required("out-dir", "Output directory");
    let exe = path("exe", "CUDA trainer executable").default_value(if cfg!(windows) {
        "./cuda/epca_train.exe"
    } else {
        "./cuda/epca_train"
    });
    let cache = required("cache", "Sequence cache directory");
    let arch = opt(
        "arch",
        "Adapter architecture (default v21 for dump, v21/v31 inferred for training, explicit v32)",
    )
    .value_parser(["v21", "v31", "v32"]);
    let taps = opt(
        "tap-layers",
        "Three increasing layer indices for v31/v32 (default 11,21,31)",
    );
    let shards = opt("shards", "Donor projection partitions")
        .default_value("1")
        .value_parser(["1", "2", "4", "8"]);
    let model = |s: &'static str| required(s, "Local donor checkpoint directory or tokenizer.json");
    let number = |s, desc| opt(s, desc).value_parser(value_parser!(u32));
    let switch = |s, desc| opt(s, desc).action(ArgAction::SetTrue);
    Command::new("engram-graft")
        .about("InTooDeep — episodic prompt and local Engram cross-attention")
        .version(env!("CARGO_PKG_VERSION"))
        .subcommand_required(true)
        .arg_required_else_help(true)
        .subcommand(Command::new("extract")
            .about("Stream the two FP8 tables, scales, projections and donor head from safetensors")
            .arg(required("donor-safetensors", "Checkpoint directory, index JSON or safetensors file"))
            .arg(number("donor-base", "Expected canonical donor vocabulary size"))
            .arg(number("prime-start", "First candidate head size (default from config or 16000000)"))
            .arg(out_dir.clone()))
        .subcommand(Command::new("bridge")
            .about("Build the character-safe LUT and shared unembedding anchors")
            .arg(target.clone()).arg(model("donor-model"))
            .arg(number("target-base", "Check max target canonical ID + 1"))
            .arg(number("donor-base", "Check max donor canonical ID + 1"))
            .arg(out_dir.clone()))
        .subcommand(Command::new("dump")
            .about("Capture contiguous frozen states or import an existing JSONL state dump")
            .arg(target).arg(required("donor-engram", "Directory produced by extract"))
            .arg(bridge.clone()).arg(required("corpus", "JSONL documents with train and val splits"))
            .arg(switch("states", "Import input_ids, tap (v21) or taps (v31/v32), and final_h without Python"))
            .arg(arch.clone()).arg(taps.clone())
            .arg(number("tap-layer", "Zero-based read-only layer entry").default_value("13"))
            .arg(number("special-base", "First protected output ID (default 120000 or vocab size)"))
            .arg(path("python", "Python interpreter for Transformers capture").default_value("python"))
            .arg(path("hook", "Path to the standalone capture and serving module")
                .default_value("scripts/vllm_epca_hook.py"))
            .arg(opt("device", "Transformers device map or device").default_value("auto"))
            .arg(switch("trust-remote-code", "Allow custom model code from your local checkpoint"))
            .arg(out_dir))
        .subcommand(Command::new("train")
            .about("Fit the ridge bridge, factor W_V and train the adapter")
            .arg(exe.clone()).arg(cache.clone()).arg(bridge).arg(shards.clone())
            .arg(arch).arg(taps)
            .arg(switch("order-gate", "Learn six local site/order gates (v32)").conflicts_with("no-order-gate"))
            .arg(switch("no-order-gate", "Keep full local basis amplitude (v32 default)"))
            .arg(opt("error-importance", "CE multiplier on weighted base errors (v32)").default_value("2.5"))
            .arg(opt("rho-cap","Maximum reasoning trust, 0 disables the bank").default_value("0"))
            .arg(number("think-open","Opening marker ID").default_value("120029"))
            .arg(number("think-close","Closing marker ID").default_value("120030"))
            .arg(opt("margin-weight","v31/v32 hard rival loss coefficient").default_value("0.5"))
            .arg(opt("margin-target","v31/v32 target margin gain").default_value("0.5"))
            .arg(number("epochs", "Training passes").default_value("24"))
            .arg(opt("lr", "AdamW learning rate").default_value("0.0003"))
            .arg(opt("kl-retain", "Base-hit KL coefficient").default_value("2.5"))
            .arg(opt("kl-shuf", "Shuffled KL coefficient").default_value("1.5"))
            .arg(out.clone()))
        .subcommand(Command::new("calibrate")
            .about("Select a margin and strength using held-out sequences")
            .arg(exe).arg(cache).arg(shards)
            .arg(required("weights", "Input .epca file"))
            .arg(opt("max-loss-rate", "Maximum fraction of base hits lost").default_value("0.002"))
            .arg(path("out", "Optional new .epca with the selected defaults"))
            .arg(path("report", "Grid JSON, default <weights>.calibration.json")))
        .subcommand(Command::new("eval")
            .about("Run one deterministic arm against an OpenAI-compatible server")
            .arg(opt("url", "Server root or /v1 URL").required(true))
            .arg(required("suite", "JSONL evaluation cases"))
            .arg(opt("model", "Served model ID").default_value("default"))
            .arg(opt("alpha", "0 = base, 1 = daily, 3.333333 = recall boost").default_value("1.0"))
            .arg(switch("shuffle", "Request deranged donor rows"))
            .arg(opt("effort", "Reasoning effort, or omit to suppress the field").default_value("high"))
            .arg(number("max-tokens", "Response cap").default_value("4096"))
            .arg(number("seed", "First seed, incremented for each case").default_value("1214"))
            .arg(number("timeout", "Request timeout in seconds").default_value("900"))
            .arg(out))
        .subcommand(Command::new("compare")
            .about("Compare matched Base, Shuffled and EPCA JSON runs")
            .args(["base", "shuffled", "epca"].map(|s|
                Arg::new(s).required(true).value_parser(value_parser!(PathBuf)))))
}

fn arg<'a>(m: &'a ArgMatches, name: &str) -> &'a Path {
    m.get_one::<PathBuf>(name).expect("required path").as_path()
}

fn string<'a>(m: &'a ArgMatches, name: &str) -> &'a str {
    m.get_one::<String>(name).expect("required option")
}

fn number(m: &ArgMatches, name: &str) -> u32 {
    *m.get_one::<u32>(name).expect("required number")
}

fn json_file(path: &Path) -> Result<Value> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_slice(bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes))
        .with_context(|| format!("parse {}", path.display()))
}

// Reserve a sibling file exclusively. Keep an existing good checkpoint
// intact until the new output has been written and validated.
struct PendingFile<'a> {
    path: &'a Path,
    tmp: PathBuf,
    published: bool,
}

impl<'a> PendingFile<'a> {
    fn new(path: &'a Path) -> Result<(Self, File)> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut name = path.as_os_str().to_owned();
        name.push(".part");
        let tmp = PathBuf::from(name);
        let file = File::create_new(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        Ok((
            Self {
                path,
                tmp,
                published: false,
            },
            file,
        ))
    }

    fn reserve(path: &'a Path) -> Result<Self> {
        let (output, _) = Self::new(path)?;
        Ok(output)
    }

    fn publish(mut self) -> Result<()> {
        fs::rename(&self.tmp, self.path)
            .with_context(|| format!("publish {}", self.path.display()))?;
        self.published = true;
        Ok(())
    }
}

impl Drop for PendingFile<'_> {
    fn drop(&mut self) {
        if !self.published {
            let _ = fs::remove_file(&self.tmp);
        }
    }
}

fn write_file(path: &Path, write: impl FnOnce(&mut BufWriter<File>) -> Result<()>) -> Result<()> {
    let (pending, file) = PendingFile::new(path)?;
    let mut file = BufWriter::new(file);
    write(&mut file)
        .and_then(|()| Ok(file.flush()?))
        .with_context(|| format!("write {}", path.display()))?;
    drop(file);
    pending.publish()
}

fn write_json(path: &Path, value: &Value) -> Result<()> {
    write_file(path, |out| {
        serde_json::to_writer_pretty(&mut *out, value)?;
        Ok(out.write_all(b"\n")?)
    })
}

fn tag(bytes: &[u8]) -> u64 {
    bytes.iter().fold(14695981039346656037, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(1099511628211)
    })
}

fn main() -> Result<()> {
    ensure!(
        cfg!(target_endian = "little") && usize::BITS == 64,
        "requires a 64-bit little-endian host"
    );
    let args = cli().get_matches();
    let (command, m) = args.subcommand().expect("required subcommand");
    let report = match command {
        "extract" => extract::run(m),
        "bridge" => bridge::run(m),
        "dump" => train::dump(m),
        "train" | "calibrate" => train::invoke(m, command == "calibrate"),
        "eval" => evaluate::run(m),
        "compare" => evaluate::compare(m),
        _ => unreachable!(),
    }?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_outputs_preserve_previous_file() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("weights.epca");
        fs::write(&path, b"good")?;
        let result = write_file(&path, |out| {
            out.write_all(b"incomplete")?;
            anyhow::bail!("simulated interrupted write")
        });
        assert!(result.is_err());
        assert_eq!(fs::read(&path)?, b"good");
        let staged = PendingFile::reserve(&path)?;
        assert!(PendingFile::reserve(&path).is_err());
        fs::write(&staged.tmp, b"new")?;
        staged.publish()?;
        assert_eq!(fs::read(path)?, b"new");
        Ok(())
    }

    #[test]
    fn bilingual_quick_start_uses_the_cli() {
        let commands = |doc: &str| {
            let doc = doc.replace("\r\n", "\n");
            assert!(doc.starts_with("# InTooDeep (engram-graft)\n"));
            assert!(doc.contains("git clone \"$REPO_URL\" InTooDeep\n"));
            let mut result = Vec::new();
            for cmd in doc.replace("\\\n", " ").lines() {
                if cmd.starts_with("./target/release/engram-graft ") {
                    let args: Vec<_> = cmd.split_whitespace().map(str::to_owned).collect();
                    cli().try_get_matches_from(&args).unwrap();
                    result.push(args);
                }
            }
            result
        };
        let en = commands(include_str!("../README.md"));
        assert_eq!(en, commands(include_str!("../README.ja.md")));
        assert_eq!(
            en.iter().map(|v| v[1].as_str()).collect::<Vec<_>>(),
            [
                "extract",
                "bridge",
                "dump",
                "train",
                "calibrate",
                "train",
                "eval",
                "eval",
                "eval",
                "compare"
            ]
        );
    }

    #[test]
    fn cli_contract() {
        cli().debug_assert();
        let args = [
            "engram-graft",
            "train",
            "--cache",
            "c",
            "--bridge",
            "b",
            "--out",
            "w.epca",
        ];
        let parsed = cli().try_get_matches_from(args).unwrap();
        assert_eq!(string(parsed.subcommand().unwrap().1, "shards"), "1");
        assert!(
            cli()
                .try_get_matches_from(args.into_iter().chain(["--shards", "3"]))
                .is_err()
        );
    }
}
