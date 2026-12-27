//! Public command contract. No checkpoint, GPU, Python or external service.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::process::{Command, Output};
use std::thread;
use std::time::Duration;

fn cli(dir: &Path, args: &[&str]) -> Result<Output> {
    Ok(Command::new(env!("CARGO_BIN_EXE_engram-graft"))
        .current_dir(dir)
        .env_remove("EPCA_API_KEY")
        .env_remove("HTTP_PROXY")
        .env_remove("HTTPS_PROXY")
        .env_remove("ALL_PROXY")
        .env("NO_PROXY", "127.0.0.1")
        .args(args)
        .output()?)
}
fn success(dir: &Path, args: &[&str]) -> Result<Value> {
    let result = cli(dir, args)?;
    ensure!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    Ok(serde_json::from_slice(&result.stdout)?)
}

#[test]
fn help_lists_all_commands() -> Result<()> {
    let out = cli(Path::new("."), &["--help"])?;
    let help = String::from_utf8(out.stdout)?;
    for cmd in [
        "extract",
        "bridge",
        "dump",
        "train",
        "calibrate",
        "eval",
        "compare",
    ] {
        assert!(help.contains(cmd));
        assert!(cli(Path::new("."), &[cmd, "--help"])?.status.success());
    }
    Ok(())
}

#[test]
fn ecphoric_training_options() -> Result<()> {
    let dir = Path::new(".");
    for cmd in ["dump", "train"] {
        let help = String::from_utf8(cli(dir, &[cmd, "--help"])?.stdout)?;
        assert!(help.contains("v21, v31, v32"));
        if cmd == "train" {
            for arg in ["--order-gate", "--no-order-gate", "--error-importance"] {
                assert!(help.contains(arg));
            }
        }
    }
    let out = cli(
        dir,
        &[
            "train",
            "--cache",
            ".",
            "--bridge",
            ".",
            "--out",
            "unused.epca",
            "--arch",
            "v32",
            "--order-gate",
            "--no-order-gate",
        ],
    )?;
    assert!(!out.status.success());
    assert!(String::from_utf8(out.stderr)?.contains("cannot be used with"));
    Ok(())
}

#[test]
fn bridge_uses_raw_anchors_and_canonical_subwords() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let write = |name: &str, vocab: Value, merges: Value| {
        fs::write(
            root.join(name),
            json!({"model":{"type":"BPE","vocab":vocab,"merges":merges,"byte_fallback":true}})
                .to_string(),
        )
    };
    write(
        "a.json",
        json!({"a":0,"b":1,"A":2,"ab":3,"<0xE6>":4,"京":5}),
        json!([["a", "b"]]),
    )?;
    write("b.json", json!({"A":0,"a":1,"b":2,"京":3}), json!([]))?;
    let args = [
        "bridge",
        "--target-model",
        "a.json",
        "--donor-model",
        "b.json",
        "--out-dir",
        "bridge",
    ];
    let report = success(root, &args)?;
    assert_eq!(report["donor_base"], 3);
    let lut = fs::read(root.join("bridge/target_to_donor_lut.bin"))?;
    assert_eq!(lut.len(), 6 * 16);
    assert_eq!(&lut[48..58], &[2, 1, 0, 0, 0, 0, 0, 1, 0, 0]);
    assert_eq!(&lut[64..66], &[0, 2]);
    assert_eq!(&lut[80..85], &[1, 1, 0, 0, 2]);
    let anchors = fs::read(root.join("bridge/anchors.bin"))?;
    assert_eq!(&anchors[..8], b"EPCAANC1");
    assert_eq!(&anchors[12..20], &[0, 0, 0, 0, 1, 0, 0, 0]);
    assert_eq!(anchors.len(), 12 + 4 * 8);
    let mut wrong = args.to_vec();
    wrong.extend(["--donor-base", "4"]);
    assert!(!cli(root, &wrong)?.status.success());
    assert_eq!(lut, fs::read(root.join("bridge/target_to_donor_lut.bin"))?);
    Ok(())
}

fn serve(listener: TcpListener) -> Result<()> {
    for arm in 0..3 {
        for i in 0..3 {
            let (mut stream, _) = listener.accept()?;
            stream.set_read_timeout(Some(Duration::from_secs(5)))?;
            let mut reader = BufReader::new(&mut stream);
            let mut line = String::new();
            reader.read_line(&mut line)?;
            ensure!(
                line.trim() == "POST /v1/chat/completions HTTP/1.1",
                "unexpected endpoint"
            );
            let mut length = None;
            loop {
                line.clear();
                ensure!(reader.read_line(&mut line)? > 0, "short headers");
                if line.trim().is_empty() {
                    break;
                }
                if let Some(n) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = Some(n.trim().parse::<usize>()?);
                }
            }
            let mut data = vec![0; length.context("missing request length")?];
            reader.read_exact(&mut data)?;
            let req: Value = serde_json::from_slice(&data)?;
            assert_eq!(req["stream"], false);
            assert_eq!(req["temperature"], 0);
            assert_eq!(req["seed"], 1214 + i);
            assert_eq!(req["reasoning_effort"], "high");
            assert_eq!(req["model"], "demo");
            assert_eq!(req["ds_engram"], arm > 0);
            assert_eq!(req["ds_engram_shuffle"], arm == 1);
            assert_eq!(
                req["ds_engram_alpha"].as_f64(),
                Some(if arm == 0 { 0. } else { 3.333333 })
            );
            let (text, finish) = match i {
                0 if arm == 2 => ("<think>map</think>Paris", "stop"),
                0 => ("<think>Paris</think>Rome", "stop"),
                1 if arm == 1 => ("4", "length"),
                1 => ("4", "stop"),
                _ => ("<think>coordinates", "length"),
            };
            let body=json!({"choices":[{"message":{"content":text},"finish_reason":finish}],
                "usage":{"completion_tokens":11,"completion_tokens_details":{"reasoning_tokens":4}}}).to_string();
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )?;
        }
    }
    Ok(())
}

#[test]
fn actual_three_arm_http_requests_and_sign_test() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    fs::write(
        dir.join("cases.jsonl"),
        concat!(
            "{\"id\":\"geo\",\"prompt\":\"Capital of France?\",\"expected_keywords\":[\"paris\"]}\n",
            "{\"id\":\"math\",\"prompt\":\"2 + 2\",\"expected\":\"4\"}\n",
            "{\"id\":\"grid\",\"prompt\":\"Name the origin\",\"expected\":\"(0,0)\"}\n"
        ),
    )?;
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let url = format!("http://{}", listener.local_addr()?);
    let server = thread::spawn(move || serve(listener));
    for (i, name) in ["base.json", "shuffled.json", "epca.json"]
        .iter()
        .enumerate()
    {
        let mut args = vec![
            "eval",
            "--url",
            &url,
            "--model",
            "demo",
            "--suite",
            "cases.jsonl",
            "--out",
            name,
            "--alpha",
            if i == 0 { "0.0" } else { "3.333333" },
            "--timeout",
            "5",
        ];
        if i == 1 {
            args.push("--shuffle");
        }
        let r = success(dir, &args)?;
        assert_eq!(r["summary"]["complete_correct"], [1, 0, 2][i]);
        assert_eq!(r["summary"]["truncated"], [1, 2, 1][i]);
    }
    server.join().unwrap()?;
    let args = ["compare", "base.json", "shuffled.json", "epca.json"];
    let report = success(dir, &args)?;
    assert_eq!(report["epca_vs_base"]["win_ids"], json!(["geo"]));
    assert_eq!(report["epca_vs_shuffled"]["p_two_sided"], 0.5);
    assert_eq!(report["epca_vs_shuffled"]["finished_token_pairs"]["n"], 1);
    assert_eq!(report["shuffled_vs_base"]["raw_losses"], 0);
    let path = dir.join("epca.json");
    let mut run: Value = serde_json::from_slice(&fs::read(&path)?)?;
    run["rows"][1]["sampling"]["seed"] = json!(42);
    fs::write(path, run.to_string())?;
    assert!(!cli(dir, &args)?.status.success());
    Ok(())
}

#[test]
fn v31_cli_contract() -> Result<()> {
    for cmd in ["dump", "train"] {
        let text = String::from_utf8(cli(Path::new("."), &[cmd, "--help"])?.stdout)?;
        for flag in ["--arch", "v21", "v31", "--tap-layers"] {
            assert!(text.contains(flag), "{cmd} missing {flag}");
        }
        if cmd == "train" {
            for flag in [
                "--rho-cap",
                "--margin-weight",
                "--margin-target",
                "--think-open",
                "--think-close",
            ] {
                assert!(text.contains(flag));
            }
        }
    }
    let tmp = tempfile::tempdir()?;
    for spec in ["1,2", "11,11,31", "31,21,11", "1,2,65536"] {
        let bad = cli(
            tmp.path(),
            &[
                "dump",
                "--arch",
                "v31",
                "--tap-layers",
                spec,
                "--target-model",
                ".",
                "--bridge",
                ".",
                "--donor-engram",
                ".",
                "--out-dir",
                "out",
                "--corpus",
                "input",
            ],
        )?;
        assert!(!bad.status.success() && !tmp.path().join("out").exists());
    }
    Ok(())
}
