//! Deterministic paired evaluation. Score only visible text and keep censored
//! completions separate, including cases where a partial answer happens to hit.
use crate::{arg, json_file, number, string, write_json};
use anyhow::{Context, Result, ensure};
use clap::ArgMatches;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::time::{Duration, Instant};
use tokenizers::{NormalizedString, Normalizer, normalizers::NFKC};

fn fold(s: &str) -> String {
    let mut n = NormalizedString::from(s);
    NFKC.normalize(&mut n).expect("Unicode normalization");
    n.get().to_lowercase().replace('ß', "ss").replace('ς', "σ")
}

fn split_message(msg: &Value) -> Result<(String, String, bool)> {
    let mut answer = String::new();
    let mut reasoning = msg
        .get("reasoning_content")
        .and_then(Value::as_str)
        .or_else(|| msg["reasoning"].as_str())
        .unwrap_or("")
        .to_owned();
    let mut tail = msg["content"].as_str().unwrap_or("");
    ensure!(
        msg.is_object()
            && (msg["content"].is_string()
                || !reasoning.is_empty()
                || msg["tool_calls"].is_array()),
        "missing assistant message"
    );
    // Some servers consume the initial opening tag themselves.
    if let Some((thought, rest)) = tail.split_once("</think>")
        && !thought.contains("<think>")
    {
        reasoning.push_str(thought);
        tail = rest;
    }
    while let Some((before, rest)) = tail.split_once("<think>") {
        answer.push_str(before);
        let Some((text, after)) = rest.split_once("</think>") else {
            reasoning.push_str(rest);
            return Ok((answer.trim().into(), reasoning, true));
        };
        reasoning.push_str(text);
        tail = after;
    }
    answer.push_str(tail);
    Ok((answer.trim().into(), reasoning, false))
}

fn cases(text: &str) -> Result<Vec<Value>> {
    let mut ids = HashSet::new();
    let mut rows = vec![];
    for (i, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let c: Value =
            serde_json::from_str(line).with_context(|| format!("case line {}", i + 1))?;
        let id = &c["id"];
        ensure!(
            (id.is_number() || id.as_str().is_some_and(|s| !s.trim().is_empty()))
                && ids.insert(id.clone()),
            "duplicate or missing case id at line {}",
            i + 1
        );
        let request = &c["request"];
        let messages = &request["messages"];
        ensure!(
            (request.is_null() || request.is_object())
                && (messages.as_array().is_some_and(|v| !v.is_empty())
                    || (messages.is_null()
                        && c["prompt"].as_str().is_some_and(|s| !s.trim().is_empty()))),
            "missing prompt or invalid messages for {id}"
        );
        let valid = |v: &Value| v.as_str().is_some_and(|s| !s.trim().is_empty());
        let valid_group = |v: &Value| {
            v.as_array()
                .is_some_and(|a| !a.is_empty() && a.iter().all(valid))
        };
        let expected = &c["expected"];
        let keywords = &c["expected_keywords"];
        ensure!(
            expected.is_null() != keywords.is_null()
                && (valid(expected)
                    || valid_group(expected)
                    || (valid(&expected["name"]) && expected["arguments"].is_object())
                    || keywords.as_array().is_some_and(
                        |a| !a.is_empty() && a.iter().all(|v| valid(v) || valid_group(v))
                    )),
            "provide expected or nonempty expected_keywords for {id}"
        );
        ensure!(
            c["forbidden_chars"].is_null()
                || c["forbidden_chars"]
                    .as_array()
                    .is_some_and(|a| a.iter().all(valid)),
            "invalid forbidden_chars for {id}"
        );
        rows.push(c);
    }
    ensure!(!rows.is_empty(), "empty suite");
    Ok(rows)
}

fn keyword_hit(groups: &[Value], text: &str) -> bool {
    let hit = |term: &Value| term.as_str().is_some_and(|x| text.contains(&fold(x)));
    groups
        .iter()
        .all(|g| hit(g) || g.as_array().is_some_and(|a| a.iter().any(hit)))
}

// A keyword inside an explanation must not override the selected letter.
fn unambiguous_choice(c: &Value, folded: &str) -> bool {
    if c["domain"] != "MMLU-ProX-JA" {
        return true;
    }
    let clean = folded.replace("**", "");
    let mut choices = clean.lines().filter_map(|line| {
        line.trim()
            .strip_prefix("正解:")
            .or_else(|| line.trim().strip_prefix("answer:"))
    });
    let Some(answer) = choices.next() else {
        return false;
    };
    let selected = answer.trim().trim_end_matches(['.', '。']).trim_end();
    if choices.next().is_some() || !matches!(selected.as_bytes(), [b'a'..=b'j']) {
        return false;
    }
    c["expected_keywords"]
        .as_array()
        .is_none_or(|groups| keyword_hit(groups, &format!("正解: {selected}")))
}

fn score(c: &Value, msg: &Value, text: &str) -> (bool, usize, bool) {
    let folded = fold(text);
    let bleed: usize = c["forbidden_chars"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(|x| folded.matches(&fold(x)).count())
        .sum();
    let expected = &c["expected"];
    let correct = if let Some(groups) = c["expected_keywords"].as_array() {
        keyword_hit(groups, &folded)
    } else if let Some(exact) = expected.as_str() {
        text.trim() == exact.trim()
    } else if let Some(alts) = expected.as_array() {
        alts.iter()
            .any(|v| v.as_str().is_some_and(|s| fold(s.trim()) == folded.trim()))
    } else {
        let f = &msg["tool_calls"][0]["function"];
        let args = f["arguments"]
            .as_str()
            .and_then(|s| serde_json::from_str::<Value>(s).ok())
            .unwrap_or_else(|| f["arguments"].clone());
        msg["tool_calls"].as_array().is_some_and(|a| a.len() == 1)
            && expected["name"].is_string()
            && f["name"] == expected["name"]
            && args == expected["arguments"]
    };
    let strict = unambiguous_choice(c, &folded);
    // Diagnostic, not a language classifier. Ignore glyphs in the question or accepted names.
    let allowed = c.to_string();
    let script = bleed > 0
        || text.contains('\u{fffd}')
        || text.chars().any(|ch| {
            "这们问为时动经从进还实间类术联络统话别识图见无电导简书请观".contains(ch)
                && !allowed.contains(ch)
        });
    (correct && strict && bleed == 0, bleed, script)
}

fn make_row(case: Value, sampling: Value, reply: Value, elapsed: f64) -> Result<Value> {
    let choice = &reply["choices"][0];
    let msg = &choice["message"];
    let finish = choice["finish_reason"]
        .as_str()
        .context("missing finish_reason")?;
    let (answer, reasoning, incomplete) = split_message(msg)?;
    let (correct, bleed, script) = score(&case, msg, &answer);
    let truncated = finish == "length" || incomplete;
    let complete = matches!(finish, "stop" | "tool_calls") && !truncated;
    let usage = &reply["usage"];
    if let (Some(n), Some(t)) = (
        usage["completion_tokens"].as_u64(),
        usage["completion_tokens_details"]["reasoning_tokens"].as_u64(),
    ) {
        ensure!(n >= t, "invalid reasoning token count");
    }
    Ok(
        json!({"case":case,"sampling":sampling,"answer":answer,"reasoning":reasoning,
        "tool_calls":msg["tool_calls"],"finish_reason":finish,"complete":complete,
        "truncated":truncated,"correct":correct,"complete_correct":complete&&correct,
        "script_flag":script,"forbidden_count":bleed,"usage":usage,"latency_ms":elapsed}),
    )
}

fn profile(mut values: Vec<f64>) -> Value {
    if values.is_empty() {
        return Value::Null;
    }
    values.sort_unstable_by(f64::total_cmp);
    let n = values.len();
    let total = values.iter().sum::<f64>();
    json!({
        "n": n, "total": total, "mean": total / n as f64,
        "median": (values[(n - 1) / 2] + values[n / 2]) * 0.5,
        "p95": values[(95 * n).div_ceil(100) - 1]
    })
}

fn summary(rows: &[Value]) -> Value {
    let mut domains = BTreeMap::new();
    for row in rows {
        let name = row["case"]["domain"].as_str().unwrap_or("general");
        let entry = domains.entry(name).or_insert((0, 0));
        entry.0 += usize::from(row["complete_correct"] == true);
        entry.1 += 1usize;
    }
    let count = |key: &str| rows.iter().filter(|r| r[key] == true).count();
    let n = rows.len();
    let completion = |r: &Value| r["usage"]["completion_tokens"].as_u64();
    let reasoning =
        |r: &Value| r["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64();
    let counts = |read: &dyn Fn(&Value) -> Option<u64>| {
        profile(rows.iter().filter_map(read).map(|v| v as f64).collect())
    };
    let visible = |r: &Value| completion(r)?.checked_sub(reasoning(r)?);
    let domains: BTreeMap<_, _> = domains
        .into_iter()
        .map(|(name, (hits, n))| {
            (
                name,
                json!({"hits":hits, "n":n, "accuracy": hits as f64/n as f64}),
            )
        })
        .collect();
    json!({
        "total": n,
        "correct": count("correct"),
        "complete_correct": count("complete_correct"),
        "accuracy": count("complete_correct") as f64 / n as f64,
        "completed": count("complete"),
        "truncated": count("truncated"),
        "script_flags": count("script_flag"),
        "latency_ms": profile(rows.iter().filter_map(|r| r["latency_ms"].as_f64()).collect()),
        "completion_tokens": counts(&completion),
        "reasoning_tokens": counts(&reasoning),
        "non_reasoning_tokens": counts(&visible),
        "domains": domains
    })
}

pub fn run(m: &ArgMatches) -> Result<Value> {
    let url = string(m, "url").trim_end_matches('/');
    ensure!(
        url.starts_with("https://") || url.starts_with("http://"),
        "expected HTTP or HTTPS URL"
    );
    let endpoint = if url.ends_with("/v1/chat/completions") {
        url.to_owned()
    } else {
        format!(
            "{}/v1/chat/completions",
            url.strip_suffix("/v1").unwrap_or(url)
        )
    };
    let alpha = string(m, "alpha").parse::<f64>()?;
    let shuffle = m.get_flag("shuffle");
    let timeout = number(m, "timeout");
    let cap = number(m, "max-tokens");
    ensure!(
        alpha.is_finite() && alpha >= 0. && (!shuffle || alpha > 0.) && cap > 0 && timeout > 0,
        "invalid evaluation controls"
    );
    let arm = if alpha == 0. {
        "Base"
    } else if shuffle {
        "Shuffled"
    } else {
        "EPCA"
    };
    let cases = cases(&fs::read_to_string(arg(m, "suite"))?)?;
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(timeout.into())))
        .max_redirects(0)
        .build()
        .into();
    let mut rows = Vec::with_capacity(cases.len());
    for (i, case) in cases.into_iter().enumerate() {
        let mut request = case
            .get("request")
            .filter(|v| !v.is_null())
            .cloned()
            .unwrap_or_else(|| json!({}));
        if request["messages"].is_null() {
            request["messages"] = json!([{"role":"user","content":case["prompt"]}]);
        }
        let fields = request.as_object_mut().context("invalid case request")?;
        fields.remove("reasoning_effort");
        fields.remove("stream_options");
        let sampling = json!({"model":string(m,"model"),"temperature":0,"top_p":1.0,
            "seed":u64::from(number(m,"seed"))+i as u64,"stream":false,"max_tokens":cap,"n":1});
        fields.extend(sampling.as_object().unwrap().clone());
        if string(m, "effort") != "omit" {
            request["reasoning_effort"] = json!(string(m, "effort"));
        }
        let mut controls = sampling;
        controls["reasoning_effort"] = request["reasoning_effort"].clone();
        request["ds_engram"] = json!(alpha > 0.);
        request["ds_engram_alpha"] = json!(alpha);
        request["ds_engram_shuffle"] = json!(shuffle);
        let mut post = agent.post(&endpoint);
        if let Ok(key) = std::env::var("EPCA_API_KEY")
            && !key.is_empty()
        {
            post = post.header("Authorization", format!("Bearer {key}"));
        }
        let start = Instant::now();
        let reply: Value = post
            .send_json(&request)
            .with_context(|| format!("case {}", case["id"]))?
            .body_mut()
            .read_json()?;
        rows.push(make_row(
            case,
            controls,
            reply,
            start.elapsed().as_secs_f64() * 1000.,
        )?);
    }
    let stats = summary(&rows);
    let report = json!({"arm":arm,"alpha":alpha,"shuffle":shuffle,"summary":stats,"rows":rows});
    write_json(arg(m, "out"), &report)?;
    Ok(json!({"arm":arm,"summary":stats}))
}

// Exact two-tailed P under equal odds, conditional on non-ties. Sum relative
// to the central binomial coefficient so long, balanced runs never underflow.
fn paired_p(wins: usize, losses: usize) -> f64 {
    let n = wins + losses;
    let k = wins.min(losses);
    if k >= n / 2 {
        return 1.;
    }
    let mut weight = 1.;
    let mut total = if n.is_multiple_of(2) { 1. } else { 2. };
    let mut lower = 0.;
    for j in (1..=n / 2).rev() {
        weight *= j as f64 / (n - j + 1) as f64;
        total += 2. * weight;
        if j - 1 <= k {
            lower += weight;
        }
    }
    (2. * lower / total).min(1.)
}

fn paired(a: &[Value], b: &[Value]) -> Result<Value> {
    ensure!(!a.is_empty() && a.len() == b.len(), "unpaired runs");
    let (mut wins, mut losses) = (vec![], vec![]);
    let (mut shorter, mut longer, mut lengths) = (0, 0, 0);
    let (mut reference, mut candidate) = (0., 0.);
    let (mut raw_wins, mut raw_losses) = (0, 0);
    let mut seen = HashSet::new();
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        ensure!(
            x["case"].is_object()
                && x["case"] == y["case"]
                && x["sampling"].is_object()
                && x["sampling"] == y["sampling"],
            "unpaired cases or decoding settings at {i}"
        );
        let id = &x["case"]["id"];
        ensure!(
            !id.is_null() && seen.insert(id),
            "missing or duplicate case ID"
        );
        for row in [x, y] {
            ensure!(
                row["complete"].is_boolean()
                    && row["correct"].is_boolean()
                    && row["complete_correct"]
                        == json!(row["complete"] == true && row["correct"] == true),
                "invalid result at {i}"
            );
        }
        if x["correct"] != y["correct"] {
            if y["correct"] == true {
                raw_wins += 1;
            } else {
                raw_losses += 1;
            }
        }
        if x["complete_correct"] != y["complete_correct"] {
            if y["complete_correct"] == true {
                wins.push(id);
            } else {
                losses.push(id);
            }
        }
        if x["complete"] == true
            && y["complete"] == true
            && let (Some(u), Some(v)) = (
                x["usage"]["completion_tokens"].as_u64(),
                y["usage"]["completion_tokens"].as_u64(),
            )
        {
            lengths += 1;
            shorter += usize::from(v < u);
            longer += usize::from(v > u);
            reference += u as f64;
            candidate += v as f64;
        }
    }
    Ok(
        json!({"wins":wins.len(),"losses":losses.len(),"ties":a.len()-wins.len()-losses.len(),
        "win_ids":wins,"loss_ids":losses,"p_two_sided":paired_p(wins.len(),losses.len()),
        "raw_wins":raw_wins,"raw_losses":raw_losses,
        "finished_token_pairs":{"n":lengths,"shorter":shorter,"longer":longer,
        "reference_tokens":reference,"candidate_tokens":candidate,
        "relative_change":(reference > 0.).then(|| candidate/reference - 1.)}}),
    )
}

pub fn compare(m: &ArgMatches) -> Result<Value> {
    let runs = [
        json_file(arg(m, "base"))?,
        json_file(arg(m, "shuffled"))?,
        json_file(arg(m, "epca"))?,
    ];
    for (run, name) in runs.iter().zip(["Base", "Shuffled", "EPCA"]) {
        ensure!(
            run["arm"] == name && run["shuffle"] == (name == "Shuffled") && run["rows"].is_array(),
            "expected {name} run"
        );
    }
    ensure!(
        runs[0]["alpha"].as_f64() == Some(0.)
            && runs[1]["alpha"] == runs[2]["alpha"]
            && runs[1]["alpha"].as_f64().is_some_and(|x| x > 0.),
        "unmatched strengths"
    );
    let [b, s, e] = runs.each_ref().map(|r| r["rows"].as_array().unwrap());
    let vs_base = paired(b, e)?;
    let vs_shuffled = paired(s, e)?;
    Ok(
        json!({"base":summary(b),"shuffled":summary(s),"epca":summary(e),
        "epca_vs_base":vs_base,"epca_vs_shuffled":vs_shuffled,"shuffled_vs_base":paired(b,s)?}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_suite_is_scorable() -> Result<()> {
        let suite = cases(include_str!("../bench/public_3suite.jsonl"))?;
        assert_eq!(suite.len(), 3);
        for (case, answer) in suite.iter().zip(["Danube", "Vincent van Gogh", "B"]) {
            assert_eq!(score(case, &Value::Null, answer), (true, 0, false));
            assert!(!score(case, &Value::Null, "").0);
        }
        Ok(())
    }

    #[test]
    fn sign_test() {
        assert_eq!(paired_p(0, 0), 1.);
        assert_eq!(paired_p(3, 0), 0.25);
        assert!((paired_p(1, 5) - 14. / 64.).abs() < 1e-14);
        assert_eq!(paired_p(4, 5), 1.);
        assert!(paired_p(5100, 4900) > 0.04 && paired_p(5100, 4900) < 0.05);
    }

    #[test]
    fn thinking_is_not_an_answer() -> Result<()> {
        let c = json!({"id":1,"prompt":"City","expected_keywords":[["Rome","Roma"]]});
        let reply = |s: &str, finish: &str| json!({"choices":[{"message":{"content":s},"finish_reason":finish}]});
        let row = make_row(
            c.clone(),
            json!({}),
            reply("<think>Rome</think>Paris", "stop"),
            0.,
        )?;
        assert_eq!(row["answer"], "Paris");
        assert_eq!(row["correct"], false);
        let cut = make_row(c.clone(), json!({}), reply("<think>Rome", "length"), 0.)?;
        assert_eq!(cut["truncated"], true);
        assert_eq!(cut["answer"], "");
        let partial = make_row(c, json!({}), reply("idea</think>ＲＯＭＡ", "length"), 0.)?;
        assert_eq!(partial["correct"], true);
        assert_eq!(partial["complete_correct"], false);
        assert_eq!(paired(&[row], &[partial])?["ties"], 1);
        Ok(())
    }

    #[test]
    fn separate_reasoning_counts_and_finished_pairs() -> Result<()> {
        let example = |n: u64, thought: u64, latency: f64| {
            make_row(
                json!({"id":"sort","expected":"merge sort"}),
                json!({}),
                json!({"choices":[{"finish_reason":"stop","message":{
                "reasoning_content":"compare two sorted lists", "content":"merge sort"
            }}],"usage":{"completion_tokens":n,"completion_tokens_details":{"reasoning_tokens":thought}}}),
                latency,
            )
        };
        let first = example(10, 8, 2.)?;
        let second = example(7, 5, 1.)?;
        assert_eq!(first["answer"], "merge sort");
        assert_eq!(first["reasoning"], "compare two sorted lists");
        let totals = summary(&[first.clone(), second.clone()]);
        assert_eq!(totals["non_reasoning_tokens"]["total"], 4.);
        assert_eq!(totals["latency_ms"]["median"], 1.5);
        let result = paired(&[first], &[second])?;
        assert_eq!(result["finished_token_pairs"]["candidate_tokens"], 7.);
        assert!(example(3, 4, 0.).is_err());
        Ok(())
    }

    #[test]
    fn flags_and_multiple_choices() {
        let c = json!({"domain":"MMLU-ProX-JA","expected_keywords":[["正解: A"]],"forbidden_chars":["图"]});
        assert_eq!(score(&c, &Value::Null, "正解： A"), (true, 0, false));
        assert_eq!(score(&c, &Value::Null, "图 正解： A"), (false, 1, true));
        assert!(!score(&c, &Value::Null, "正解: A\n正解: B").0);
        assert!(!score(&c, &Value::Null, "正解: A / B").0);
        assert!(!score(&c, &Value::Null, "正解: Apple").0);
        assert!(!score(&c, &Value::Null, "候補は正解: A\n正解: B").0);
        assert!(cases(r#"{"id":1,"prompt":"Map","expected_keywords":[]}"#).is_err());
    }
}
