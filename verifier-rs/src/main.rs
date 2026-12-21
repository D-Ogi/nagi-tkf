#![forbid(unsafe_code)]

mod bigint;
mod compact;
mod json;
mod kernel;
mod poly;
mod sha256;
mod wire;

use std::collections::BTreeMap;
use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use bigint::BigInt;
use compact::verify_ntkc_file;
use json::{encode_canonical_json, parse_json, JsonValue};
use sha256::{sha256, to_hex};
use wire::{
    read_regular_file_bounded, verify_ntkf_bytes, verify_ntkf_file, verify_ntkp_bytes,
    verify_ntkp_file, NtkfVerifySummary, MAX_FILE_BYTES, MAX_PACK_BYTES,
};

fn summary_to_json(s: &NtkfVerifySummary) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("status".to_string(), JsonValue::Str("ok".to_string()));
    m.insert(
        "root_merkle_sha256".to_string(),
        JsonValue::Str(s.root_merkle_sha256.clone()),
    );
    m.insert("profile".to_string(), JsonValue::Str(s.profile.to_string()));
    m.insert("embed_boot".to_string(), JsonValue::Bool(s.embed_boot));
    m.insert(
        "kobj_count".to_string(),
        JsonValue::Int(BigInt::from_usize(s.kobj_count)),
    );
    m.insert(
        "opdf_count".to_string(),
        JsonValue::Int(BigInt::from_usize(s.opdf_count)),
    );
    m.insert(
        "cert_count".to_string(),
        JsonValue::Int(BigInt::from_usize(s.cert_count)),
    );
    m.insert("kb_sha256".to_string(), JsonValue::Str(s.kb_sha256.clone()));
    let exact = s.exact_artifacts.iter().cloned().map(JsonValue::Str).collect();
    m.insert("exact_artifacts".to_string(), JsonValue::Array(exact));
    m.insert(
        "total_mdl_cost".to_string(),
        JsonValue::Int(BigInt::from_usize(s.total_mdl_cost)),
    );
    JsonValue::Object(m)
}

fn resolve_manifest_path(base_dir: &Path, rel: &str) -> Result<PathBuf, String> {
    let p = Path::new(rel);
    if p.is_absolute()
        || p.has_root()
        || matches!(p.components().next(), Some(std::path::Component::Prefix(_)))
    {
        return Err(format!(
            "manifest path '{}' must be relative without root or drive prefix",
            rel
        ));
    }
    Ok(base_dir.join(p))
}

fn verify_manifest_file_meta(
    entry: &JsonValue,
    group: &str,
    rel: &str,
    raw: &[u8],
) -> Result<(), String> {
    let exp_bytes = entry
        .get("bytes")
        .and_then(|v| v.as_usize())
        .ok_or_else(|| format!("[{}] {}: manifest missing or invalid integer 'bytes'", group, rel))?;
    if raw.len() != exp_bytes {
        return Err(format!(
            "[{}] {}: byte size {} != manifest {}",
            group,
            rel,
            raw.len(),
            exp_bytes
        ));
    }
    let exp_sha = entry
        .get("file_sha256")
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            format!(
                "[{}] {}: manifest missing or invalid string 'file_sha256'",
                group, rel
            )
        })?;
    let actual_sha = to_hex(&sha256(raw));
    if actual_sha != exp_sha {
        return Err(format!(
            "[{}] {}: file_sha256 {} != manifest {}",
            group, rel, actual_sha, exp_sha
        ));
    }
    Ok(())
}

fn parse_expected_embed_boot(entry: &JsonValue) -> Result<bool, String> {
    entry
        .get("embed_boot")
        .and_then(|v| v.as_bool())
        .ok_or_else(|| "manifest missing bool embed_boot".to_string())
}

fn parse_manifest_doc_merkles<'a>(entry: &'a JsonValue) -> Result<Vec<&'a str>, String> {
    let arr = entry
        .get("doc_merkles")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "valid_ntkp missing doc_merkles array".to_string())?;
    let mut out = Vec::with_capacity(arr.len());
    for elem in arr {
        let s = elem
            .as_str()
            .ok_or_else(|| "manifest doc_merkles element must be str".to_string())?;
        out.push(s);
    }
    Ok(out)
}

fn check_valid_ntkf_entry(base_dir: &Path, entry: &JsonValue, group: &str) -> Result<(), String> {
    let rel = entry
        .get("path")
        .and_then(|v| v.as_str())
        .ok_or("manifest entry missing path")?;
    let full = resolve_manifest_path(base_dir, rel)?;
    let raw = read_regular_file_bounded(&full, MAX_FILE_BYTES as u64)?;
    verify_manifest_file_meta(entry, group, rel, &raw)?;

    let summary = verify_ntkf_bytes(&raw)
        .map_err(|e| format!("[{}] {} FAILED verification: {}", group, rel, e))?;

    let exp_merkle = entry
        .get("root_merkle_sha256")
        .and_then(|v| v.as_str())
        .ok_or("manifest missing root_merkle_sha256")?;
    let exp_kb = entry
        .get("kb_sha256")
        .and_then(|v| v.as_str())
        .ok_or("manifest missing kb_sha256")?;
    let exp_mdl = entry
        .get("total_mdl_cost")
        .and_then(|v| v.as_usize())
        .ok_or("manifest missing total_mdl_cost")?;
    let exp_kobj = entry
        .get("kobj_count")
        .and_then(|v| v.as_usize())
        .ok_or("manifest missing kobj_count")?;
    let exp_opdf = entry
        .get("opdf_count")
        .and_then(|v| v.as_usize())
        .ok_or("manifest missing opdf_count")?;
    let exp_cert = entry
        .get("cert_count")
        .and_then(|v| v.as_usize())
        .ok_or("manifest missing cert_count")?;
    let exp_profile = entry
        .get("profile")
        .and_then(|v| v.as_str())
        .ok_or("manifest missing profile")?;
    let exp_boot = parse_expected_embed_boot(entry)?;

    if summary.root_merkle_sha256 != exp_merkle {
        return Err(format!(
            "[{}] {}: root_merkle_sha256 {} != {}",
            group, rel, summary.root_merkle_sha256, exp_merkle
        ));
    }
    if summary.profile != exp_profile {
        return Err(format!(
            "[{}] {}: profile {} != {}",
            group, rel, summary.profile, exp_profile
        ));
    }
    if summary.embed_boot != exp_boot {
        return Err(format!(
            "[{}] {}: embed_boot {} != {}",
            group, rel, summary.embed_boot, exp_boot
        ));
    }
    if summary.kb_sha256 != exp_kb {
        return Err(format!(
            "[{}] {}: kb_sha256 {} != {}",
            group, rel, summary.kb_sha256, exp_kb
        ));
    }
    if summary.total_mdl_cost != exp_mdl {
        return Err(format!(
            "[{}] {}: total_mdl_cost {} != {}",
            group, rel, summary.total_mdl_cost, exp_mdl
        ));
    }
    if summary.kobj_count != exp_kobj
        || summary.opdf_count != exp_opdf
        || summary.cert_count != exp_cert
    {
        return Err(format!(
            "[{}] {}: counts ({},{},{}) != ({},{},{})",
            group,
            rel,
            summary.kobj_count,
            summary.opdf_count,
            summary.cert_count,
            exp_kobj,
            exp_opdf,
            exp_cert
        ));
    }
    println!(
        "PASS [{}] {} (merkle={}.. kb={}.. boot={} mdl={} kobj={} opdf={} cert={})",
        group,
        rel,
        &summary.root_merkle_sha256[..12],
        &summary.kb_sha256[..12],
        summary.embed_boot,
        summary.total_mdl_cost,
        summary.kobj_count,
        summary.opdf_count,
        summary.cert_count
    );
    Ok(())
}

fn run_conformance(manifest_path: &Path) -> Result<(), String> {
    let raw = read_regular_file_bounded(manifest_path, MAX_FILE_BYTES as u64)?;
    let manifest = parse_json(&raw)?;
    let base_dir = manifest_path
        .parent()
        .ok_or("manifest path has no parent directory")?;

    let mut failures: Vec<String> = Vec::new();
    let mut total_checks = 0usize;

    let valid_ntkf = manifest
        .get("valid_ntkf")
        .and_then(|v| v.as_array())
        .ok_or("manifest missing valid_ntkf array")?;
    for entry in valid_ntkf {
        total_checks += 1;
        if let Err(e) = check_valid_ntkf_entry(base_dir, entry, "valid_ntkf") {
            eprintln!("FAIL {}", e);
            failures.push(e);
        }
    }

    let valid_ntkp = manifest
        .get("valid_ntkp")
        .and_then(|v| v.as_array())
        .ok_or("manifest missing valid_ntkp array")?;
    for entry in valid_ntkp {
        total_checks += 1;
        let rel = entry
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or("valid_ntkp missing path")?;
        let full = resolve_manifest_path(base_dir, rel)?;
        let raw_pack = read_regular_file_bounded(&full, MAX_PACK_BYTES)?;
        if let Err(msg) = verify_manifest_file_meta(entry, "valid_ntkp", rel, &raw_pack) {
            eprintln!("FAIL {}", msg);
            failures.push(msg);
            continue;
        }
        match verify_ntkp_bytes(&raw_pack) {
            Ok(res) => {
                let exp_cnt = entry
                    .get("doc_count")
                    .and_then(|v| v.as_usize())
                    .ok_or("valid_ntkp missing doc_count")?;
                let exp_merkles = parse_manifest_doc_merkles(entry)?;
                let actual_merkles: Vec<&str> = res
                    .docs
                    .iter()
                    .map(|d| d.root_merkle_sha256.as_str())
                    .collect();
                if res.doc_count != exp_cnt || actual_merkles != exp_merkles {
                    let msg = format!("[valid_ntkp] {}: doc_count or doc_merkles mismatch", rel);
                    eprintln!("FAIL {}", msg);
                    failures.push(msg);
                } else {
                    println!(
                        "PASS [valid_ntkp] {} (docs={} catalog_merkle={}..)",
                        rel,
                        res.doc_count,
                        &res.catalog_merkle_sha256[..12]
                    );
                }
            }
            Err(e) => {
                let msg = format!("[valid_ntkp] {} FAILED: {}", rel, e);
                eprintln!("FAIL {}", msg);
                failures.push(msg);
            }
        }
    }

    let invalid_ntkf = manifest
        .get("invalid_ntkf")
        .and_then(|v| v.as_array())
        .ok_or("manifest missing invalid_ntkf array")?;
    for entry in invalid_ntkf {
        total_checks += 1;
        let rel = entry
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or("invalid_ntkf missing path")?;
        let full = resolve_manifest_path(base_dir, rel)?;
        let raw_inv = read_regular_file_bounded(&full, MAX_FILE_BYTES as u64)?;
        if let Err(msg) = verify_manifest_file_meta(entry, "invalid_ntkf", rel, &raw_inv) {
            eprintln!("FAIL {}", msg);
            failures.push(msg);
            continue;
        }
        match verify_ntkf_bytes(&raw_inv) {
            Ok(_) => {
                let msg = format!("[invalid_ntkf] {} UNEXPECTEDLY ACCEPTED", rel);
                eprintln!("FAIL {}", msg);
                failures.push(msg);
            }
            Err(e) => {
                println!("PASS [invalid_ntkf] {} rejected ({})", rel, e);
            }
        }
    }

    let invalid_ntkp = manifest
        .get("invalid_ntkp")
        .and_then(|v| v.as_array())
        .ok_or("manifest missing invalid_ntkp array")?;
    for entry in invalid_ntkp {
        total_checks += 1;
        let rel = entry
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or("invalid_ntkp missing path")?;
        let full = resolve_manifest_path(base_dir, rel)?;
        let raw_inv = read_regular_file_bounded(&full, MAX_PACK_BYTES)?;
        if let Err(msg) = verify_manifest_file_meta(entry, "invalid_ntkp", rel, &raw_inv) {
            eprintln!("FAIL {}", msg);
            failures.push(msg);
            continue;
        }
        match verify_ntkp_bytes(&raw_inv) {
            Ok(_) => {
                let msg = format!("[invalid_ntkp] {} UNEXPECTEDLY ACCEPTED", rel);
                eprintln!("FAIL {}", msg);
                failures.push(msg);
            }
            Err(e) => {
                println!("PASS [invalid_ntkp] {} rejected ({})", rel, e);
            }
        }
    }

    let bundled = manifest
        .get("bundled_examples")
        .and_then(|v| v.as_array())
        .ok_or("manifest missing bundled_examples array")?;
    for entry in bundled {
        total_checks += 1;
        if let Err(e) = check_valid_ntkf_entry(base_dir, entry, "bundled_examples") {
            eprintln!("FAIL {}", e);
            failures.push(e);
        }
    }

    let passed = total_checks - failures.len();
    println!(
        "CONFORMANCE SUMMARY: {}/{} passed (valid_ntkf={}, valid_ntkp={}, invalid_ntkf={}, invalid_ntkp={}, bundled_examples={})",
        passed,
        total_checks,
        valid_ntkf.len(),
        valid_ntkp.len(),
        invalid_ntkf.len(),
        invalid_ntkp.len(),
        bundled.len()
    );
    if !failures.is_empty() {
        return Err(format!("{} conformance check(s) failed", failures.len()));
    }
    Ok(())
}

fn print_usage() {
    eprintln!("Usage:");
    eprintln!("  nagi-tkf-verifier [--] <path.ntkf>");
    eprintln!("  nagi-tkf-verifier --pack [--] <path.ntkp>");
    eprintln!("  nagi-tkf-verifier --compact --allow-compressed [--max-decoded-bytes N] [--] <path.ntkc>");
    eprintln!("  nagi-tkf-verifier --conformance [--] <conformance/manifest.json>");
}

fn print_canonical_json(val: &JsonValue) -> ExitCode {
    let out = encode_canonical_json(val);
    match String::from_utf8(out) {
        Ok(s) => {
            println!("{}", s);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("ERROR: failed to format canonical JSON as UTF-8: {}", e);
            ExitCode::FAILURE
        }
    }
}

fn run_verify_ntkf(path: &str) -> ExitCode {
    match verify_ntkf_file(Path::new(path)) {
        Ok(summary) => print_canonical_json(&summary_to_json(&summary)),
        Err(e) => {
            eprintln!("ERROR: {}", e);
            ExitCode::FAILURE
        }
    }
}

fn run_verify_pack(path: &str) -> ExitCode {
    match verify_ntkp_file(Path::new(path)) {
        Ok(res) => {
            let mut m = BTreeMap::new();
            m.insert("status".to_string(), JsonValue::Str("ok".to_string()));
            m.insert(
                "catalog_merkle_sha256".to_string(),
                JsonValue::Str(res.catalog_merkle_sha256),
            );
            m.insert(
                "doc_count".to_string(),
                JsonValue::Int(BigInt::from_usize(res.doc_count)),
            );
            m.insert(
                "doc_merkles".to_string(),
                JsonValue::Array(
                    res.docs
                        .iter()
                        .map(|d| JsonValue::Str(d.root_merkle_sha256.clone()))
                        .collect(),
                ),
            );
            print_canonical_json(&JsonValue::Object(m))
        }
        Err(e) => {
            eprintln!("ERROR: {}", e);
            ExitCode::FAILURE
        }
    }
}

fn run_verify_compact(path: &str, allow_compressed: bool, max_decoded_bytes: usize) -> ExitCode {
    match verify_ntkc_file(Path::new(path), allow_compressed, max_decoded_bytes) {
        Ok(s) => {
            let mut m = BTreeMap::new();
            m.insert("status".to_string(), JsonValue::Str("ok".to_string()));
            m.insert("format".to_string(), JsonValue::Str("NTKC-v1".to_string()));
            m.insert("payload_kind".to_string(), JsonValue::Str(s.payload_kind.to_string()));
            m.insert("codec".to_string(), JsonValue::Str(s.codec.to_string()));
            m.insert("decoded_bytes".to_string(), JsonValue::Int(BigInt::from_usize(s.decoded_bytes)));
            m.insert("encoded_bytes".to_string(), JsonValue::Int(BigInt::from_usize(s.encoded_bytes)));
            m.insert("micro_boot".to_string(), JsonValue::Str(s.micro_boot));
            m.insert("content_sha256".to_string(), JsonValue::Str(s.content_sha256));
            m.insert("file_sha256".to_string(), JsonValue::Str(s.file_sha256));
            if let Some(name) = s.tensor_name {
                m.insert("tensor_name".to_string(), JsonValue::Str(name));
            }
            if let Some(rows) = s.tensor_rows {
                m.insert("tensor_rows".to_string(), JsonValue::Int(BigInt::from_usize(rows as usize)));
            }
            if let Some(cols) = s.tensor_cols {
                m.insert("tensor_cols".to_string(), JsonValue::Int(BigInt::from_usize(cols as usize)));
            }
            if let Some(rank) = s.tensor_rank {
                m.insert("tensor_rank".to_string(), JsonValue::Int(BigInt::from_usize(rank as usize)));
            }
            if let Some(sha) = s.safetensors_sha256 {
                m.insert("safetensors_sha256".to_string(), JsonValue::Str(sha));
            }
            print_canonical_json(&JsonValue::Object(m))
        }
        Err(e) => {
            eprintln!("ERROR: {}", e);
            ExitCode::FAILURE
        }
    }
}

fn parse_compact_cli(args: &[String]) -> Result<(String, bool, usize), String> {
    let mut is_compact = false;
    let mut allow_compressed = false;
    let mut max_decoded_bytes = MAX_FILE_BYTES;
    let mut path: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--compact" => {
                is_compact = true;
                i += 1;
            }
            "--allow-compressed" => {
                allow_compressed = true;
                i += 1;
            }
            "--max-decoded-bytes" => {
                let val_str = args
                    .get(i + 1)
                    .ok_or("missing integer argument for --max-decoded-bytes")?;
                max_decoded_bytes = val_str
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-decoded-bytes value: {}", val_str))?;
                i += 2;
            }
            "--" => {
                if path.is_some() {
                    return Err("multiple paths specified".to_string());
                }
                let p = args.get(i + 1).ok_or("missing path after --")?;
                if i + 2 != args.len() {
                    return Err("unexpected extra arguments after path".to_string());
                }
                path = Some(p.clone());
                break;
            }
            other if !other.starts_with("--") => {
                if path.is_some() {
                    return Err("multiple paths specified".to_string());
                }
                path = Some(other.to_string());
                i += 1;
            }
            other => return Err(format!("unknown flag {}", other)),
        }
    }
    if !is_compact {
        return Err("missing --compact flag".to_string());
    }
    let p = path.ok_or("missing <path.ntkc>")?;
    Ok((p, allow_compressed, max_decoded_bytes))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args
        .iter()
        .take_while(|a| a.as_str() != "--")
        .any(|a| a == "--compact" || a == "--allow-compressed" || a == "--max-decoded-bytes")
    {
        return match parse_compact_cli(&args) {
            Ok((p, allow, max_b)) => run_verify_compact(&p, allow, max_b),
            Err(e) => {
                eprintln!("ERROR: {}", e);
                print_usage();
                ExitCode::FAILURE
            }
        };
    }
    match args.as_slice() {
        [path] if !path.starts_with("--") => run_verify_ntkf(path),
        [sep, path] if sep == "--" => run_verify_ntkf(path),
        [flag, path] if flag == "--pack" && path != "--" => run_verify_pack(path),
        [flag, sep, path] if flag == "--pack" && sep == "--" => run_verify_pack(path),
        [flag, path] if flag == "--conformance" && path != "--" => {
            match run_conformance(Path::new(path)) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("CONFORMANCE ERROR: {}", e);
                    ExitCode::FAILURE
                }
            }
        }
        [flag, sep, path] if flag == "--conformance" && sep == "--" => {
            match run_conformance(Path::new(path)) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("CONFORMANCE ERROR: {}", e);
                    ExitCode::FAILURE
                }
            }
        }
        _ => {
            print_usage();
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_path_rejects_rooted_and_prefixed() {
        let base = Path::new("conformance");
        assert!(resolve_manifest_path(base, "valid/pos_01.ntkf").is_ok());
        assert!(resolve_manifest_path(base, "../examples/a.ntkf").is_ok());
        assert!(resolve_manifest_path(base, "/etc/passwd").is_err());
        #[cfg(windows)]
        {
            assert!(resolve_manifest_path(base, "\\foo\\bar").is_err());
            assert!(resolve_manifest_path(base, "C:foo").is_err());
            assert!(resolve_manifest_path(base, "C:\\foo\\bar").is_err());
        }
    }

    #[test]
    fn manifest_fields_fail_closed_on_missing_or_wrong_types() {
        let sample = b"abc";
        let sha = to_hex(&sha256(sample));

        let ok_entry = parse_json(
            format!(r#"{{"bytes":3,"file_sha256":"{}","embed_boot":true}}"#, sha).as_bytes(),
        )
        .unwrap();
        assert!(verify_manifest_file_meta(&ok_entry, "valid_ntkf", "a.ntkf", sample).is_ok());
        assert_eq!(parse_expected_embed_boot(&ok_entry).unwrap(), true);

        // Missing or wrong-typed embed_boot must fail closed.
        let no_boot = parse_json(br#"{"bytes":3}"#).unwrap();
        assert!(parse_expected_embed_boot(&no_boot).is_err());
        let int_boot = parse_json(br#"{"embed_boot":1}"#).unwrap();
        assert!(parse_expected_embed_boot(&int_boot).is_err());

        // Missing or wrong-typed bytes / file_sha256 must fail closed.
        let str_bytes = parse_json(
            format!(r#"{{"bytes":"3","file_sha256":"{}"}}"#, sha).as_bytes(),
        )
        .unwrap();
        assert!(verify_manifest_file_meta(&str_bytes, "valid_ntkf", "a.ntkf", sample).is_err());

        let int_sha = parse_json(br#"{"bytes":3,"file_sha256":123}"#).unwrap();
        assert!(verify_manifest_file_meta(&int_sha, "valid_ntkf", "a.ntkf", sample).is_err());

        let missing_bytes =
            parse_json(format!(r#"{{"file_sha256":"{}"}}"#, sha).as_bytes()).unwrap();
        assert!(verify_manifest_file_meta(&missing_bytes, "invalid_ntkf", "b.ntkf", sample).is_err());

        // Non-string element in doc_merkles must fail closed (never silently dropped).
        let bad_merkles = parse_json(br#"{"doc_merkles":["aa",123]}"#).unwrap();
        assert!(parse_manifest_doc_merkles(&bad_merkles).is_err());
        let ok_merkles = parse_json(br#"{"doc_merkles":["aa","bb"]}"#).unwrap();
        assert_eq!(parse_manifest_doc_merkles(&ok_merkles).unwrap(), vec!["aa", "bb"]);
    }

    #[test]
    fn compact_cli_flags_parse_cleanly() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        let (p, allow, max_b) = parse_compact_cli(&s(&["--compact", "--", "a.ntkc"])).unwrap();
        assert_eq!((p.as_str(), allow, max_b), ("a.ntkc", false, MAX_FILE_BYTES));
        let (p2, allow2, max_b2) = parse_compact_cli(&s(&[
            "--allow-compressed",
            "--compact",
            "--max-decoded-bytes",
            "4096",
            "b.ntkc",
        ]))
        .unwrap();
        assert_eq!((p2.as_str(), allow2, max_b2), ("b.ntkc", true, 4096));
        assert!(parse_compact_cli(&s(&["--compact", "--max-decoded-bytes", "bad", "c.ntkc"])).is_err());
        assert!(parse_compact_cli(&s(&["--compact", "--allow-compressed", "a.ntkc", "--", "b.ntkc"])).is_err());
    }
}
