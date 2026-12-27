//! Build the constant-time serving LUT. Anchor pairs address raw rows of
//! the two lm_heads. Only the hash suffix uses compressed donor IDs.
use crate::{arg, extract, json_file, tag, write_file, write_json};
use anyhow::{Context, Result, anyhow, ensure};
use clap::ArgMatches;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::Path;
use tokenizers::normalizers::{
    Lowercase, NFD, NFKC, Replace, Sequence, Strip, StripAccents, replace::ReplacePattern,
};
use tokenizers::{NormalizedString, Normalizer, Tokenizer};

pub const TARGET_BASE: u32 = 92_620;
pub const DONOR_BASE: u32 = 99_092;

// NumPy scalar SeedSequence -> PCG64. The order of odd multipliers is
// newest first. Changing the bound changes *every* table lookup.
pub fn multipliers(layer: u32, base: u32) -> [u64; 4] {
    let n = u64::from(base);
    fn mix(x: u32, y: u32) -> u32 {
        let x = 0xca01f9ddu32
            .wrapping_mul(x)
            .wrapping_sub(0x4973f715u32.wrapping_mul(y));
        x ^ (x >> 16)
    }
    // Four 32-bit entropy slots, with scalar seed zero-extended to the pool.
    let mut h = 0x43b0d7e5u32;
    let mut hash = |x: u32| {
        let x = x ^ h;
        h = h.wrapping_mul(0x931e8875);
        let x = x.wrapping_mul(h);
        x ^ (x >> 16)
    };
    let mut p = [hash(layer * 10007), hash(0), hash(0), hash(0)];
    for i in 0..4 {
        for j in 0..4 {
            if i != j {
                p[j] = mix(p[j], hash(p[i]))
            }
        }
    }
    let mut h = 0x8b51f9ddu32;
    // Four little-endian u64 draws form the state and stream id.
    let mut words = [0u128; 4];
    for i in 0..8 {
        let v = p[i % 4] ^ h;
        h = h.wrapping_mul(0x58f38ded);
        let x = v.wrapping_mul(h);
        words[i / 2] |= ((x ^ (x >> 16)) as u128) << (32 * (i % 2));
    }
    let state = words[0] << 64 | words[1];
    let inc = ((words[2] << 64 | words[3]) << 1) | 1;
    let step = |s: u128| {
        s.wrapping_mul(0x2360ed051fc65da44385df649fccf645)
            .wrapping_add(inc)
    };
    let mut s = step(inc.wrapping_add(state));
    // Half-open integer draw; do not round via floating point.
    let high = (i64::MAX as u64) / n / 2;
    std::array::from_fn(|_| {
        loop {
            s = step(s);
            let x = ((s >> 64 ^ s) as u64).rotate_right((s >> 122) as u32);
            let m = x as u128 * high as u128;
            if (m as u64) >= high.wrapping_neg() % high {
                break 2 * ((m >> 64) as u64) + 1;
            }
        }
    })
}

fn normalizer() -> Result<Sequence> {
    let regex = |pattern: &str, to: &str| {
        Replace::new(ReplacePattern::Regex(pattern.into()), to).map_err(|e| anyhow!("{e}"))
    };
    Ok(Sequence::new(vec![
        NFKC.into(),
        NFD.into(),
        StripAccents.into(),
        Lowercase.into(),
        regex(r"[ \t\r\n]+", " ")?.into(),
        regex("^ $", "\u{e000}")?.into(),
        Strip::new(true, true).into(),
        regex("\u{e000}", " ")?.into(),
    ]))
}

fn canonical(tok: &Tokenizer, n: usize) -> Result<(Vec<u32>, u32)> {
    let norm = normalizer()?;
    let mut map = HashMap::new();
    let mut ids = Vec::with_capacity(n);
    for i in 0..n as u32 {
        let raw = tok
            .id_to_token(i)
            .with_context(|| format!("missing token {i}"))?;
        let text = tok
            .decode(&[i], false)
            .map_err(|e| anyhow!("decode {i}: {e}"))?;
        let key = if text.contains('\u{fffd}') {
            // Distinct byte fragments must not all map to the replacement glyph.
            raw
        } else {
            let mut s = NormalizedString::from(text.as_str());
            norm.normalize(&mut s).map_err(|e| anyhow!("{e}"))?;
            if s.get().is_empty() {
                text
            } else {
                s.get().to_owned()
            }
        };
        let next = map.len() as u32;
        ids.push(*map.entry(key).or_insert(next));
    }
    let base = ids.iter().max().context("empty vocabulary")? + 1;
    ensure!(base <= 1 << 24, "canonical IDs exceed LUT range");
    Ok((ids, base))
}

fn alphabet() -> HashMap<char, u8> {
    let mut next = 256;
    (0..=255u8)
        .map(|b| {
            let c = if matches!(b,33..=126|161..=172|174..=255) {
                char::from(b)
            } else {
                next += 1;
                char::from_u32(next - 1).unwrap()
            };
            (c, b)
        })
        .collect()
}

struct Vocab {
    tok: Tokenizer,
    pieces: Vec<Vec<u8>>,
}

fn piece(raw: &str, byte_level: bool, fallback: bool, bytes: &HashMap<char, u8>) -> Vec<u8> {
    if fallback
        && raw.len() == 6
        && raw.starts_with("<0x")
        && raw.ends_with('>')
        && let Ok(b) = u8::from_str_radix(&raw[3..5], 16)
    {
        return vec![b];
    }
    if byte_level {
        return raw
            .chars()
            .map(|c| bytes.get(&c).copied())
            .collect::<Option<Vec<_>>>()
            .unwrap_or_else(|| raw.as_bytes().to_vec());
    }
    raw.replace('▁', " ").into_bytes()
}

fn root(path: &Path) -> &Path {
    if path.is_dir() {
        path
    } else {
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
    }
}

impl Vocab {
    fn load(path: &Path) -> Result<Self> {
        let file = if path.is_dir() {
            path.join("tokenizer.json")
        } else {
            path.into()
        };
        let mut obj = json_file(&file)?;
        // Padding and truncation would introduce non-lexical rows into the LUT.
        obj["padding"] = Value::Null;
        obj["truncation"] = Value::Null;
        ensure!(
            obj["model"]["dropout"].as_f64().unwrap_or(0.) == 0.,
            "disable BPE dropout"
        );
        let tok: Tokenizer = serde_json::from_value(obj.clone())
            .with_context(|| format!("read tokenizer {}", file.display()))?;
        let n = tok.get_vocab_size(true);
        ensure!((1..=1 << 24).contains(&n), "invalid vocabulary size");
        let mut special = HashSet::new();
        let mut added = HashMap::new();
        for t in obj["added_tokens"].as_array().into_iter().flatten() {
            let id = u32::try_from(t["id"].as_u64().context("added token id")?)?;
            let raw = t["content"].as_str().context("added token content")?;
            ensure!(
                tok.token_to_id(raw) == Some(id),
                "inconsistent added token ID {id}"
            );
            if t["special"] == true {
                special.insert(id);
            }
            added.insert(id, raw);
        }
        if let Some(unknown) = obj["model"]["unk_token"]
            .as_str()
            .and_then(|s| tok.token_to_id(s))
        {
            special.insert(unknown);
        }
        if matches!(n, 120818 | 120832) {
            special.extend([120002, 120025, 120029, 120030]);
            special.extend(120118..120126);
        }
        let byte_level = obj["decoder"].to_string().contains("ByteLevel")
            || obj["pre_tokenizer"].to_string().contains("ByteLevel");
        let bytes = alphabet();
        let mut pieces = vec![];
        for i in 0..n as u32 {
            let raw = tok
                .id_to_token(i)
                .with_context(|| format!("expected contiguous vocabulary at {i}"))?;
            let p = if special.contains(&i) {
                vec![]
            } else if let Some(s) = added.get(&i) {
                s.as_bytes().to_vec()
            } else {
                piece(
                    &raw,
                    byte_level,
                    obj["model"]["byte_fallback"] == true,
                    &bytes,
                )
            };
            pieces.push(p);
        }
        Ok(Self { tok, pieces })
    }
}

fn entry(ids: &[u32]) -> [u8; 16] {
    let mut bytes = [0; 16];
    let tail = &ids[ids.len().saturating_sub(4)..];
    bytes[0] = tail.len() as u8;
    bytes[1] = if tail.is_empty() { 2 } else { 1 };
    for (lane, id) in bytes[4..].as_chunks_mut::<3>().0.iter_mut().zip(tail) {
        lane.copy_from_slice(&id.to_le_bytes()[..3]);
    }
    bytes
}

fn validate_base(
    name: &str,
    actual: u32,
    expected: Option<&u32>,
    profile: Option<u32>,
) -> Result<()> {
    ensure!(
        actual > 0 && actual <= 1 << 24,
        "invalid {name} canonical base"
    );
    for want in [expected.copied(), profile].into_iter().flatten() {
        ensure!(
            actual == want,
            "{name} canonical base {actual} does not match {want}"
        );
    }
    Ok(())
}

pub fn run(m: &ArgMatches) -> Result<Value> {
    let target_path = arg(m, "target-model");
    let target = Vocab::load(target_path)?;
    let donor = Vocab::load(arg(m, "donor-model"))?;
    let (canonical_ids, donor_base) = canonical(&donor.tok, donor.pieces.len())?;
    let target_lookup = extract::native_base(root(target_path))?;
    let target_base = match target_lookup {
        Some(b) => b,
        None => canonical(&target.tok, target.pieces.len())?.1,
    };
    validate_base(
        "target",
        target_base,
        m.get_one("target-base"),
        matches!(target.pieces.len(), 120818 | 120832).then_some(TARGET_BASE),
    )?;
    validate_base(
        "donor",
        donor_base,
        m.get_one("donor-base"),
        (donor.pieces.len() == 129280).then_some(DONOR_BASE),
    )?;

    let by_bytes: HashMap<&[u8], u32> = donor
        .pieces
        .iter()
        .enumerate()
        .filter(|(_, b)| !b.is_empty())
        .map(|(i, b)| (b.as_slice(), i as u32))
        .collect();
    let mut pairs = vec![];
    let mut lut = Vec::new();
    let mut live = 0;
    for (i, raw) in target.pieces.iter().enumerate() {
        let mut ids = Vec::new();
        if !raw.is_empty()
            && let Ok(s) = std::str::from_utf8(raw)
        {
            if let Some(&id) = by_bytes.get(raw.as_slice()) {
                pairs.push([i as u32, id]);
            }
            let enc = donor
                .tok
                .encode(s, false)
                .map_err(|e| anyhow!("encode token {i}: {e}"))?;
            let subwords = enc.get_ids();
            // Special pieces and lossy encodings terminate the entire suffix.
            if subwords
                .iter()
                .all(|&id| donor.pieces.get(id as usize).is_some_and(|b| !b.is_empty()))
                && subwords
                    .iter()
                    .flat_map(|&id| donor.pieces[id as usize].iter())
                    .eq(raw.iter())
            {
                ids.extend(subwords.iter().map(|&id| canonical_ids[id as usize]));
            }
        }
        live += usize::from(!ids.is_empty());
        lut.extend(entry(&ids));
    }
    ensure!(
        !pairs.is_empty() && live > 0,
        "no usable shared UTF-8 vocabulary"
    );
    let out = arg(m, "out-dir");
    for name in ["target_to_donor_lut.bin", "hy41_to_ds1214_lut.bin"] {
        write_file(&out.join(name), |f| Ok(f.write_all(&lut)?))?;
    }
    write_file(&out.join("anchors.bin"), |f| {
        f.write_all(b"EPCAANC1")?;
        f.write_all(&(pairs.len() as u32).to_le_bytes())?;
        for pair in &pairs {
            for id in pair {
                f.write_all(&id.to_le_bytes())?;
            }
        }
        Ok(())
    })?;
    let report = json!({"format":"EPCAANC1","target_vocab":target.pieces.len(),"donor_vocab":donor.pieces.len(),
        "target_base":target_base,"donor_base":donor_base,"native_lookup":target_lookup.is_some(),
        "anchors":pairs.len(),"live":live,"barriers":target.pieces.len()-live,"lut_tag":tag(&lut)});
    write_json(&out.join("bridge.json"), &report)?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn canonical_bounds_and_hash_recipe() {
        assert_eq!(
            multipliers(1, DONOR_BASE),
            [
                76632096046245,
                4839876093313,
                35959672319349,
                73987337458391
            ]
        );
        assert_eq!(
            multipliers(14, DONOR_BASE),
            [
                67716810739261,
                51510806800915,
                30921347202721,
                82619226485591
            ]
        );
        assert_eq!(multipliers(2, TARGET_BASE)[0], 81853575799317);
        assert!(validate_base("target", 120818, None, Some(TARGET_BASE)).is_err());
        assert!(validate_base("donor", TARGET_BASE, None, Some(DONOR_BASE)).is_err());
    }

    #[test]
    fn utf8_and_24_bit_tail() {
        let bytes = alphabet();
        assert_eq!(piece("Ġmap", true, false, &bytes), b" map");
        assert!(std::str::from_utf8(&piece("<0xE6>", false, true, &bytes)).is_err());
        assert_eq!(entry(&[])[..2], [0, 2]);
        let e = entry(&[111, 66051, 4, 5, 99091]);
        assert_eq!(&e[..7], &[4, 1, 0, 0, 3, 2, 1]);
        assert_eq!(&e[13..], &99091u32.to_le_bytes()[..3]);
    }

    #[test]
    fn normalize_case_accents_and_spaces() -> Result<()> {
        let n = normalizer()?;
        for (a, b) in [(" ＭÁP ", "map"), ("\n\t", " "), ("A\t  B", "a b")] {
            let mut s = NormalizedString::from(a);
            n.normalize(&mut s).unwrap();
            assert_eq!(s.get(), b);
        }
        Ok(())
    }
}
