//! Complete Epistemic Proof Kernel for NAGI-TKF v1-rc1.
//! Strictly iterative (zero native recursion) AST validation, De Bruijn canonicalization,
//! capture-avoiding substitution, hole instantiation, shared-budget exact evaluation
//! (standard + DUAL_RING_Q_EPS2), sparse exact Q rank, all 13 STEP_RULE_LIST rules,
//! and exclusive conclusion binding.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::bigint::{BigInt, BigRat};
use crate::json::{sha256_canonical, JsonValue};
use crate::poly::{Poly, RatFunc};

pub const MAX_KOBJS: usize = 512;
pub const MAX_EXPR_AST_DEPTH: usize = 32;
pub const MAX_EXPR_AST_NODES: usize = 2048;
pub const MAX_PROOF_STEPS: usize = 256;
pub const MAX_OP_EXPAND_FUEL: usize = 64;
pub const MAX_EVAL_NODES: usize = 16_384;
pub const MAX_2JET_SITES: usize = 10;
pub const MAX_NAME_LEN: usize = 96;
pub const MAX_STENCIL_POINTS: usize = 16;
pub const MAX_TEXT_LEN: usize = 4096;
pub const MAX_CERT_PRIME: u64 = 10_000_000;
pub const MAX_CONJUNCTION_CLAUSES: usize = 16;
pub const MAX_LINEAR_DIM: usize = 8;
pub const MAX_DOMAIN_CONSTRAINTS: usize = 32;
pub const MAX_SOS_TERMS: usize = 64;
pub const MAX_WORLD_VARS: usize = 32;
pub const MAX_CATALOG_PROBES: usize = 64;
pub const MAX_KERNEL_TENSOR_ORDER: usize = 6;
pub const MAX_KERNEL_TENSOR_DIM: usize = 16;
pub const MAX_KERNEL_TENSOR_ELEMS: usize = 512;
pub const MAX_KERNEL_TENSOR_NNZ: usize = 256;
pub const MAX_KERNEL_BORDER_DEGREE: usize = 6;
pub const MAX_KERNEL_BORDER_RANK: usize = 32;
pub const MAX_KERNEL_KOSZUL_DIM: usize = 128;
pub const MAX_KERNEL_OMEGA_SUPPORT: usize = 512;
pub const MAX_BORDER_APOLARITY_ROWS: usize = 2048;
pub const MAX_HITTING_SET_UNIVERSE: usize = 64;
pub const MAX_HITTING_SET_CLAUSES: usize = 4096;
pub const MAX_REFUTATION_NODES: usize = 16384;

pub const RECORD_KIND_LIST: [&str; 9] = [
    "AXIOM",
    "DEFINITION",
    "OPERATOR_DEF",
    "LEMMA",
    "THEOREM",
    "SOLUTION",
    "MEASUREMENT_DESIGN",
    "IMPOSSIBILITY",
    "OBLIGATION",
];

pub const OP_KIND_LIST: [&str; 2] = ["MACRO_SCHEMA", "ALGEBRA_EXTENSION"];

pub const STEP_RULE_LIST: [&str; 13] = [
    "POLY_EQ",
    "LIMIT_EVAL",
    "AFFINE_LAW_PROOF",
    "INDUCTION_POWER_PROOF",
    "APPLY_LEMMA",
    "LOCAL_EXTREMUM_CERT",
    "GLOBAL_SOS_CERT",
    "TWO_WORLDS_SPLIT",
    "MEASUREMENT_OPTIMALITY_CERT",
    "INEXPRESSIBILITY_CERT",
    "DUAL_EXTENSION_SOUNDNESS",
    "TENSOR_NON_DEGEN_BRIDGE",
    "FINITE_HITTING_SET_CERT",
];

const ALLOWED_EXPR_OPS: [&str; 11] = [
    "const", "var", "add", "sub", "mul", "div", "pow", "subst", "lim", "call", "hole",
];

pub fn is_valid_ident(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() || b.len() > MAX_NAME_LEN {
        return false;
    }
    if !(b[0].is_ascii_alphabetic() || b[0] == b'_') {
        return false;
    }
    b[1..].iter().all(|&c| {
        c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b':' | b'-')
    })
}

pub fn is_valid_var(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() || b.len() > 48 {
        return false;
    }
    if !(b[0].is_ascii_alphabetic() || b[0] == b'_') {
        return false;
    }
    b[1..].iter().all(|&c| c.is_ascii_alphanumeric() || c == b'_')
}

pub fn is_allowed_expr_op(op: &str) -> bool {
    ALLOWED_EXPR_OPS.contains(&op)
}

pub fn is_expr_dict(val: &JsonValue) -> bool {
    val.as_object()
        .and_then(|m| m.get("op"))
        .and_then(|v| v.as_str())
        .map(is_allowed_expr_op)
        .unwrap_or(false)
}

pub fn parse_exact_rational(val: &JsonValue) -> Result<BigRat, String> {
    match val {
        JsonValue::Int(i) => BigRat::from_bigint(i.clone()),
        JsonValue::Str(s) => BigRat::parse_str(s),
        _ => Err("exact rational must be JSON integer or string (bool rejected)".to_string()),
    }
}

fn check_exact_keys(map: &BTreeMap<String, JsonValue>, expected: &[&str]) -> Result<(), String> {
    if map.len() != expected.len() {
        return Err(format!(
            "object key count mismatch: expected {}, got {}",
            expected.len(),
            map.len()
        ));
    }
    for &k in expected {
        if !map.contains_key(k) {
            return Err(format!("missing required key '{}'", k));
        }
    }
    Ok(())
}

fn check_req_opt_keys(
    map: &BTreeMap<String, JsonValue>,
    required: &[&str],
    optional: &[&str],
) -> Result<(), String> {
    for &k in required {
        if !map.contains_key(k) {
            return Err(format!("missing required key '{}'", k));
        }
    }
    for k in map.keys() {
        if !required.contains(&k.as_str()) && !optional.contains(&k.as_str()) {
            return Err(format!("unexpected key '{}'", k));
        }
    }
    Ok(())
}

/// Strictly iterative Expr AST validator (zero recursion).
/// Enforces MAX_EXPR_AST_DEPTH = 32 (root depth 1) and MAX_EXPR_AST_NODES = 2048.
/// Returns the validated AST node count on success.
pub fn validate_expr(expr: &JsonValue, allow_holes: bool) -> Result<usize, String> {
    let mut stack: Vec<(&JsonValue, usize)> = vec![(expr, 1)];
    let mut nodes: usize = 0;

    while let Some((cur, depth)) = stack.pop() {
        if depth > MAX_EXPR_AST_DEPTH {
            return Err(format!(
                "Expr AST depth exceeds MAX_EXPR_AST_DEPTH ({})",
                MAX_EXPR_AST_DEPTH
            ));
        }
        nodes += 1;
        if nodes > MAX_EXPR_AST_NODES {
            return Err(format!(
                "Expr AST node count exceeds MAX_EXPR_AST_NODES ({})",
                MAX_EXPR_AST_NODES
            ));
        }
        let map = cur
            .as_object()
            .ok_or_else(|| "Expr node must be a JSON object".to_string())?;
        let op = map
            .get("op")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Expr node missing string 'op'".to_string())?;
        match op {
            "const" => {
                check_exact_keys(map, &["op", "val"])?;
                let _ = parse_exact_rational(&map["val"])?;
            }
            "var" => {
                check_exact_keys(map, &["op", "name"])?;
                let name = map["name"]
                    .as_str()
                    .ok_or_else(|| "var.name must be string".to_string())?;
                if !is_valid_var(name) {
                    return Err(format!("invalid variable name '{}'", name));
                }
            }
            "add" | "sub" | "mul" | "div" => {
                check_exact_keys(map, &["op", "args"])?;
                let args = map["args"]
                    .as_array()
                    .ok_or_else(|| "binary op args must be array".to_string())?;
                if args.len() != 2 {
                    return Err(format!("op '{}' requires exactly 2 args", op));
                }
                stack.push((&args[1], depth + 1));
                stack.push((&args[0], depth + 1));
            }
            "pow" => {
                check_exact_keys(map, &["op", "base", "exp"])?;
                let exp = map["exp"]
                    .as_i64()
                    .ok_or_else(|| "pow.exp must be exact integer".to_string())?;
                if exp.unsigned_abs() > 32 {
                    return Err(format!("pow.exp {} exceeds MAX_POLY_DEGREE (32)", exp));
                }
                stack.push((&map["base"], depth + 1));
            }
            "subst" => {
                check_exact_keys(map, &["op", "body", "var", "repl"])?;
                let var = map["var"]
                    .as_str()
                    .ok_or_else(|| "subst.var must be string".to_string())?;
                if !is_valid_var(var) {
                    return Err(format!("invalid subst.var '{}'", var));
                }
                if !allow_holes && var.starts_with("__param_") {
                    return Err(format!("subst.var '{}' forbidden when allow_holes=false", var));
                }
                stack.push((&map["repl"], depth + 1));
                stack.push((&map["body"], depth + 1));
            }
            "lim" => {
                check_exact_keys(map, &["op", "var", "target", "body"])?;
                let var = map["var"]
                    .as_str()
                    .ok_or_else(|| "lim.var must be string".to_string())?;
                if !is_valid_var(var) {
                    return Err(format!("invalid lim.var '{}'", var));
                }
                stack.push((&map["body"], depth + 1));
                stack.push((&map["target"], depth + 1));
            }
            "call" => {
                check_exact_keys(map, &["op", "name", "args"])?;
                let name = map["name"]
                    .as_str()
                    .ok_or_else(|| "call.name must be string".to_string())?;
                if !is_valid_ident(name) {
                    return Err(format!("invalid call.name '{}'", name));
                }
                let args = map["args"]
                    .as_array()
                    .ok_or_else(|| "call.args must be array".to_string())?;
                if args.is_empty() || args.len() > 8 {
                    return Err("call.args must have length 1..8".to_string());
                }
                for arg in args.iter().rev() {
                    stack.push((arg, depth + 1));
                }
            }
            "hole" => {
                if !allow_holes {
                    return Err("hole node forbidden when allow_holes=false".to_string());
                }
                check_exact_keys(map, &["op", "idx"])?;
                let idx = map["idx"]
                    .as_i64()
                    .ok_or_else(|| "hole.idx must be exact integer".to_string())?;
                if !(0..=63).contains(&idx) {
                    return Err("hole.idx must be in 0..63".to_string());
                }
            }
            _ => return Err(format!("unknown Expr op '{}'", op)),
        }
    }

    Ok(nodes)
}

/// Strictly iterative `(node_count, max_depth)` stats for an Expr (root depth = 1).
fn expr_stats(expr: &JsonValue) -> Result<(usize, usize), String> {
    let mut stack: Vec<(&JsonValue, usize)> = vec![(expr, 1)];
    let mut count = 0usize;
    let mut max_depth = 0usize;
    while let Some((cur, depth)) = stack.pop() {
        count += 1;
        if count > MAX_EXPR_AST_NODES {
            return Err(format!(
                "Expr AST node count exceeds MAX_EXPR_AST_NODES ({})",
                MAX_EXPR_AST_NODES
            ));
        }
        if depth > MAX_EXPR_AST_DEPTH {
            return Err(format!(
                "Expr AST depth exceeds MAX_EXPR_AST_DEPTH ({})",
                MAX_EXPR_AST_DEPTH
            ));
        }
        if depth > max_depth {
            max_depth = depth;
        }
        let map = cur.as_object().ok_or("Expr node must be object")?;
        let op = map
            .get("op")
            .and_then(|v| v.as_str())
            .ok_or("Expr missing op")?;
        match op {
            "add" | "sub" | "mul" | "div" | "call" => {
                let args = map
                    .get("args")
                    .and_then(|v| v.as_array())
                    .ok_or("op missing args")?;
                for a in args {
                    stack.push((a, depth + 1));
                }
            }
            "pow" => {
                stack.push((map.get("base").ok_or("pow missing base")?, depth + 1));
            }
            "subst" => {
                stack.push((map.get("body").ok_or("subst missing body")?, depth + 1));
                stack.push((map.get("repl").ok_or("subst missing repl")?, depth + 1));
            }
            "lim" => {
                stack.push((map.get("target").ok_or("lim missing target")?, depth + 1));
                stack.push((map.get("body").ok_or("lim missing body")?, depth + 1));
            }
            _ => {}
        }
    }
    Ok((count, max_depth))
}

/// Strictly iterative AST node counter for an Expr.
pub fn expr_size(expr: &JsonValue) -> usize {
    let mut stack: Vec<&JsonValue> = vec![expr];
    let mut count = 0usize;
    while let Some(cur) = stack.pop() {
        count += 1;
        if let Some(map) = cur.as_object() {
            if let Some(op) = map.get("op").and_then(|v| v.as_str()) {
                match op {
                    "add" | "sub" | "mul" | "div" | "call" => {
                        if let Some(args) = map.get("args").and_then(|v| v.as_array()) {
                            for a in args {
                                stack.push(a);
                            }
                        }
                    }
                    "pow" => {
                        if let Some(b) = map.get("base") {
                            stack.push(b);
                        }
                    }
                    "subst" => {
                        if let Some(b) = map.get("body") {
                            stack.push(b);
                        }
                        if let Some(r) = map.get("repl") {
                            stack.push(r);
                        }
                    }
                    "lim" => {
                        if let Some(t) = map.get("target") {
                            stack.push(t);
                        }
                        if let Some(b) = map.get("body") {
                            stack.push(b);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    count
}

/// Strictly iterative AST node counter over arbitrary JSON values.
/// Validates every Expr-shaped dict with `validate_expr(cur, true)` per Spec Section 6.3.
pub fn count_expr_nodes(val: &JsonValue) -> Result<usize, String> {
    let mut stack: Vec<&JsonValue> = vec![val];
    let mut total = 0usize;
    while let Some(cur) = stack.pop() {
        if is_expr_dict(cur) {
            total += validate_expr(cur, true)?;
        } else {
            match cur {
                JsonValue::Object(m) => {
                    for v in m.values() {
                        stack.push(v);
                    }
                }
                JsonValue::Array(a) => {
                    for item in a {
                        stack.push(item);
                    }
                }
                _ => {}
            }
        }
    }
    Ok(total)
}

enum DbTask<'a> {
    Visit(&'a JsonValue),
    PushEnv(String),
    PopEnv,
    BuildBin(&'static str),
    BuildPow(JsonValue),
    BuildSubst,
    BuildLim,
    BuildCall(String, usize),
}

/// Strictly iterative De Bruijn canonical form of an Expr (zero native recursion).
pub fn debruijn_canonical(expr: &JsonValue) -> Result<JsonValue, String> {
    let mut work: Vec<DbTask<'_>> = vec![DbTask::Visit(expr)];
    let mut env: Vec<String> = Vec::new();
    let mut results: Vec<JsonValue> = Vec::new();

    while let Some(task) = work.pop() {
        match task {
            DbTask::PushEnv(v) => env.push(v),
            DbTask::PopEnv => {
                env.pop();
            }
            DbTask::BuildBin(op) => {
                let a1 = results.pop().ok_or("debruijn stack underflow")?;
                let a0 = results.pop().ok_or("debruijn stack underflow")?;
                let mut out = BTreeMap::new();
                out.insert("op".to_string(), JsonValue::Str(op.to_string()));
                out.insert("args".to_string(), JsonValue::Array(vec![a0, a1]));
                results.push(JsonValue::Object(out));
            }
            DbTask::BuildPow(exp) => {
                let base = results.pop().ok_or("debruijn stack underflow")?;
                let mut out = BTreeMap::new();
                out.insert("op".to_string(), JsonValue::Str("pow".to_string()));
                out.insert("base".to_string(), base);
                out.insert("exp".to_string(), exp);
                results.push(JsonValue::Object(out));
            }
            DbTask::BuildSubst => {
                let body = results.pop().ok_or("debruijn stack underflow")?;
                let repl = results.pop().ok_or("debruijn stack underflow")?;
                let mut out = BTreeMap::new();
                out.insert("op".to_string(), JsonValue::Str("subst".to_string()));
                out.insert("body".to_string(), body);
                out.insert("repl".to_string(), repl);
                results.push(JsonValue::Object(out));
            }
            DbTask::BuildLim => {
                let body = results.pop().ok_or("debruijn stack underflow")?;
                let target = results.pop().ok_or("debruijn stack underflow")?;
                let mut out = BTreeMap::new();
                out.insert("op".to_string(), JsonValue::Str("lim".to_string()));
                out.insert("body".to_string(), body);
                out.insert("target".to_string(), target);
                results.push(JsonValue::Object(out));
            }
            DbTask::BuildCall(name, arity) => {
                if results.len() < arity {
                    return Err("debruijn call stack underflow".to_string());
                }
                let start = results.len() - arity;
                let norm_args = results.split_off(start);
                let mut out = BTreeMap::new();
                out.insert("op".to_string(), JsonValue::Str("call".to_string()));
                out.insert("name".to_string(), JsonValue::Str(name));
                out.insert("args".to_string(), JsonValue::Array(norm_args));
                results.push(JsonValue::Object(out));
            }
            DbTask::Visit(node) => {
                let map = node
                    .as_object()
                    .ok_or_else(|| "Expr node must be object".to_string())?;
                let op = map
                    .get("op")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| "Expr missing op".to_string())?;
                match op {
                    "const" => {
                        let r = parse_exact_rational(map.get("val").ok_or("const missing val")?)?;
                        let mut out = BTreeMap::new();
                        out.insert("op".to_string(), JsonValue::Str("const".to_string()));
                        out.insert("val".to_string(), JsonValue::Str(r.format_exact()));
                        results.push(JsonValue::Object(out));
                    }
                    "hole" => {
                        let idx = map.get("idx").ok_or("hole missing idx")?.clone();
                        let mut out = BTreeMap::new();
                        out.insert("op".to_string(), JsonValue::Str("hole".to_string()));
                        out.insert("idx".to_string(), idx);
                        results.push(JsonValue::Object(out));
                    }
                    "var" => {
                        let name = map
                            .get("name")
                            .and_then(|v| v.as_str())
                            .ok_or("var missing name")?;
                        let mut out = BTreeMap::new();
                        if let Some(pos) = env.iter().rposition(|v| v == name) {
                            let db_idx = env.len() - 1 - pos;
                            out.insert("op".to_string(), JsonValue::Str("bvar".to_string()));
                            out.insert(
                                "idx".to_string(),
                                JsonValue::Int(BigInt::from_usize(db_idx)),
                            );
                        } else {
                            out.insert("op".to_string(), JsonValue::Str("var".to_string()));
                            out.insert("name".to_string(), JsonValue::Str(name.to_string()));
                        }
                        results.push(JsonValue::Object(out));
                    }
                    "add" | "sub" | "mul" | "div" => {
                        let op_static: &'static str = match op {
                            "add" => "add",
                            "sub" => "sub",
                            "mul" => "mul",
                            "div" => "div",
                            _ => unreachable!(),
                        };
                        let args = map
                            .get("args")
                            .and_then(|v| v.as_array())
                            .ok_or("binary op missing args")?;
                        if args.len() != 2 {
                            return Err("binary op requires 2 args".to_string());
                        }
                        work.push(DbTask::BuildBin(op_static));
                        work.push(DbTask::Visit(&args[1]));
                        work.push(DbTask::Visit(&args[0]));
                    }
                    "pow" => {
                        let base = map.get("base").ok_or("pow missing base")?;
                        let exp = map.get("exp").ok_or("pow missing exp")?.clone();
                        work.push(DbTask::BuildPow(exp));
                        work.push(DbTask::Visit(base));
                    }
                    "subst" => {
                        let var = map
                            .get("var")
                            .and_then(|v| v.as_str())
                            .ok_or("subst missing var")?;
                        let repl = map.get("repl").ok_or("subst missing repl")?;
                        let body = map.get("body").ok_or("subst missing body")?;
                        work.push(DbTask::BuildSubst);
                        work.push(DbTask::PopEnv);
                        work.push(DbTask::Visit(body));
                        work.push(DbTask::PushEnv(var.to_string()));
                        work.push(DbTask::Visit(repl));
                    }
                    "lim" => {
                        let var = map
                            .get("var")
                            .and_then(|v| v.as_str())
                            .ok_or("lim missing var")?;
                        let target = map.get("target").ok_or("lim missing target")?;
                        let body = map.get("body").ok_or("lim missing body")?;
                        work.push(DbTask::BuildLim);
                        work.push(DbTask::PopEnv);
                        work.push(DbTask::Visit(body));
                        work.push(DbTask::PushEnv(var.to_string()));
                        work.push(DbTask::Visit(target));
                    }
                    "call" => {
                        let name = map
                            .get("name")
                            .and_then(|v| v.as_str())
                            .ok_or("call missing name")?;
                        let args = map
                            .get("args")
                            .and_then(|v| v.as_array())
                            .ok_or("call missing args")?;
                        work.push(DbTask::BuildCall(name.to_string(), args.len()));
                        for a in args.iter().rev() {
                            work.push(DbTask::Visit(a));
                        }
                    }
                    _ => return Err(format!("invalid Expr op '{}'", op)),
                }
            }
        }
    }

    if results.len() != 1 {
        return Err("debruijn_canonical internal stack imbalance".to_string());
    }
    Ok(results.pop().unwrap())
}

enum NormTask<'a> {
    Visit(&'a JsonValue),
    BuildArray(usize),
    BuildObject(Vec<String>),
}

/// Strictly iterative `normalize_exprs` (zero native recursion).
pub fn normalize_exprs(val: &JsonValue) -> Result<JsonValue, String> {
    let mut work: Vec<NormTask<'_>> = vec![NormTask::Visit(val)];
    let mut results: Vec<JsonValue> = Vec::new();

    while let Some(task) = work.pop() {
        match task {
            NormTask::BuildArray(len) => {
                if results.len() < len {
                    return Err("normalize_exprs array stack underflow".to_string());
                }
                let start = results.len() - len;
                let items = results.split_off(start);
                results.push(JsonValue::Array(items));
            }
            NormTask::BuildObject(keys) => {
                let len = keys.len();
                if results.len() < len {
                    return Err("normalize_exprs object stack underflow".to_string());
                }
                let start = results.len() - len;
                let vals = results.split_off(start);
                let mut map = BTreeMap::new();
                for (k, v) in keys.into_iter().zip(vals.into_iter()) {
                    map.insert(k, v);
                }
                results.push(JsonValue::Object(map));
            }
            NormTask::Visit(cur) => {
                if is_expr_dict(cur) {
                    validate_expr(cur, true)?;
                    results.push(debruijn_canonical(cur)?);
                } else {
                    match cur {
                        JsonValue::Array(a) => {
                            work.push(NormTask::BuildArray(a.len()));
                            for item in a.iter().rev() {
                                work.push(NormTask::Visit(item));
                            }
                        }
                        JsonValue::Object(m) => {
                            let keys: Vec<String> = m.keys().cloned().collect();
                            let vals: Vec<&JsonValue> = m.values().collect();
                            work.push(NormTask::BuildObject(keys));
                            for v in vals.into_iter().rev() {
                                work.push(NormTask::Visit(v));
                            }
                        }
                        other => results.push(other.clone()),
                    }
                }
            }
        }
    }

    if results.len() != 1 {
        return Err("normalize_exprs internal stack imbalance".to_string());
    }
    Ok(results.pop().unwrap())
}

enum FreeTask<'a> {
    Visit(&'a JsonValue),
    PushBound(&'a str),
    PopBound,
}

/// Strictly iterative free-variable collector (zero native recursion).
pub fn free_vars(expr: &JsonValue) -> BTreeSet<String> {
    let mut stack: Vec<FreeTask<'_>> = vec![FreeTask::Visit(expr)];
    let mut bound: Vec<&str> = Vec::new();
    let mut out = BTreeSet::new();

    while let Some(task) = stack.pop() {
        match task {
            FreeTask::PushBound(v) => bound.push(v),
            FreeTask::PopBound => {
                bound.pop();
            }
            FreeTask::Visit(cur) => {
                let Some(map) = cur.as_object() else { continue };
                let Some(op) = map.get("op").and_then(|v| v.as_str()) else { continue };
                match op {
                    "var" => {
                        if let Some(name) = map.get("name").and_then(|v| v.as_str()) {
                            if !bound.contains(&name) {
                                out.insert(name.to_string());
                            }
                        }
                    }
                    "add" | "sub" | "mul" | "div" | "call" => {
                        if let Some(args) = map.get("args").and_then(|v| v.as_array()) {
                            for a in args.iter().rev() {
                                stack.push(FreeTask::Visit(a));
                            }
                        }
                    }
                    "pow" => {
                        if let Some(base) = map.get("base") {
                            stack.push(FreeTask::Visit(base));
                        }
                    }
                    "subst" => {
                        if let (Some(v), Some(body), Some(repl)) = (
                            map.get("var").and_then(|x| x.as_str()),
                            map.get("body"),
                            map.get("repl"),
                        ) {
                            stack.push(FreeTask::PopBound);
                            stack.push(FreeTask::Visit(body));
                            stack.push(FreeTask::PushBound(v));
                            stack.push(FreeTask::Visit(repl));
                        }
                    }
                    "lim" => {
                        if let (Some(v), Some(body), Some(target)) = (
                            map.get("var").and_then(|x| x.as_str()),
                            map.get("body"),
                            map.get("target"),
                        ) {
                            stack.push(FreeTask::PopBound);
                            stack.push(FreeTask::Visit(body));
                            stack.push(FreeTask::PushBound(v));
                            stack.push(FreeTask::Visit(target));
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    out
}

/// Strictly iterative collector of ALL variable names (free and bound) in an Expr.
fn all_vars(expr: &JsonValue) -> BTreeSet<String> {
    let mut stack: Vec<&JsonValue> = vec![expr];
    let mut out = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        let Some(map) = cur.as_object() else { continue };
        let Some(op) = map.get("op").and_then(|v| v.as_str()) else { continue };
        match op {
            "var" => {
                if let Some(name) = map.get("name").and_then(|v| v.as_str()) {
                    out.insert(name.to_string());
                }
            }
            "add" | "sub" | "mul" | "div" | "call" => {
                if let Some(args) = map.get("args").and_then(|v| v.as_array()) {
                    for a in args {
                        stack.push(a);
                    }
                }
            }
            "pow" => {
                if let Some(base) = map.get("base") {
                    stack.push(base);
                }
            }
            "subst" => {
                if let Some(v) = map.get("var").and_then(|x| x.as_str()) {
                    out.insert(v.to_string());
                }
                if let Some(body) = map.get("body") {
                    stack.push(body);
                }
                if let Some(repl) = map.get("repl") {
                    stack.push(repl);
                }
            }
            "lim" => {
                if let Some(v) = map.get("var").and_then(|x| x.as_str()) {
                    out.insert(v.to_string());
                }
                if let Some(target) = map.get("target") {
                    stack.push(target);
                }
                if let Some(body) = map.get("body") {
                    stack.push(body);
                }
            }
            _ => {}
        }
    }
    out
}

fn pick_fresh_var(avoid: &BTreeSet<String>) -> String {
    let mut i = 0usize;
    loop {
        let cand = format!("_v{}", i);
        if !avoid.contains(&cand) {
            return cand;
        }
        i += 1;
    }
}

fn expr_var(name: &str) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("op".to_string(), JsonValue::Str("var".to_string()));
    m.insert("name".to_string(), JsonValue::Str(name.to_string()));
    JsonValue::Object(m)
}

fn expr_bin(op: &str, a: JsonValue, b: JsonValue) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("op".to_string(), JsonValue::Str(op.to_string()));
    m.insert("args".to_string(), JsonValue::Array(vec![a, b]));
    JsonValue::Object(m)
}

fn expr_pow(base: JsonValue, exp: i64) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("op".to_string(), JsonValue::Str("pow".to_string()));
    m.insert("base".to_string(), base);
    m.insert("exp".to_string(), JsonValue::Int(BigInt::from_i64(exp)));
    JsonValue::Object(m)
}

fn expr_call(name: &str, args: Vec<JsonValue>) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("op".to_string(), JsonValue::Str("call".to_string()));
    m.insert("name".to_string(), JsonValue::Str(name.to_string()));
    m.insert("args".to_string(), JsonValue::Array(args));
    JsonValue::Object(m)
}

enum ExprRef<'a> {
    Borrowed(&'a JsonValue),
    Owned(JsonValue),
}

impl<'a> ExprRef<'a> {
    fn as_val(&self) -> &JsonValue {
        match self {
            ExprRef::Borrowed(v) => v,
            ExprRef::Owned(v) => v,
        }
    }
}

fn jget<'a>(val: &'a JsonValue, key: &str) -> Result<&'a JsonValue, String> {
    val.get(key)
        .ok_or_else(|| format!("missing key '{}'", key))
}

enum RenameTask<'a> {
    Visit(&'a JsonValue),
    BuildBin(&'static str),
    BuildPow(JsonValue),
    BuildCall(String, usize),
    BuildSubst(String),
    BuildSubstShadowed(String, JsonValue),
    BuildLim(String),
    BuildLimShadowed(String, JsonValue),
}

/// Single-pass strictly iterative capture-free rename of free occurrences of `old_var`
/// to `new_var` (assumes `new_var` does not occur anywhere in `expr`).
fn rename_free_var_iterative(
    expr: &JsonValue,
    old_var: &str,
    new_var: &str,
) -> Result<JsonValue, String> {
    let mut work: Vec<RenameTask<'_>> = vec![RenameTask::Visit(expr)];
    let mut results: Vec<JsonValue> = Vec::new();

    while let Some(task) = work.pop() {
        match task {
            RenameTask::BuildBin(op) => {
                let a1 = results.pop().ok_or("rename stack underflow")?;
                let a0 = results.pop().ok_or("rename stack underflow")?;
                results.push(expr_bin(op, a0, a1));
            }
            RenameTask::BuildPow(exp) => {
                let base = results.pop().ok_or("rename stack underflow")?;
                let mut m = BTreeMap::new();
                m.insert("op".to_string(), JsonValue::Str("pow".to_string()));
                m.insert("base".to_string(), base);
                m.insert("exp".to_string(), exp);
                results.push(JsonValue::Object(m));
            }
            RenameTask::BuildCall(name, arity) => {
                if results.len() < arity {
                    return Err("rename call stack underflow".to_string());
                }
                let start = results.len() - arity;
                let args = results.split_off(start);
                results.push(expr_call(&name, args));
            }
            RenameTask::BuildSubst(v) => {
                let body = results.pop().ok_or("rename stack underflow")?;
                let repl = results.pop().ok_or("rename stack underflow")?;
                let mut m = BTreeMap::new();
                m.insert("op".to_string(), JsonValue::Str("subst".to_string()));
                m.insert("var".to_string(), JsonValue::Str(v));
                m.insert("body".to_string(), body);
                m.insert("repl".to_string(), repl);
                results.push(JsonValue::Object(m));
            }
            RenameTask::BuildSubstShadowed(v, body) => {
                let repl = results.pop().ok_or("rename stack underflow")?;
                let mut m = BTreeMap::new();
                m.insert("op".to_string(), JsonValue::Str("subst".to_string()));
                m.insert("var".to_string(), JsonValue::Str(v));
                m.insert("body".to_string(), body);
                m.insert("repl".to_string(), repl);
                results.push(JsonValue::Object(m));
            }
            RenameTask::BuildLim(v) => {
                let body = results.pop().ok_or("rename stack underflow")?;
                let target = results.pop().ok_or("rename stack underflow")?;
                let mut m = BTreeMap::new();
                m.insert("op".to_string(), JsonValue::Str("lim".to_string()));
                m.insert("var".to_string(), JsonValue::Str(v));
                m.insert("target".to_string(), target);
                m.insert("body".to_string(), body);
                results.push(JsonValue::Object(m));
            }
            RenameTask::BuildLimShadowed(v, body) => {
                let target = results.pop().ok_or("rename stack underflow")?;
                let mut m = BTreeMap::new();
                m.insert("op".to_string(), JsonValue::Str("lim".to_string()));
                m.insert("var".to_string(), JsonValue::Str(v));
                m.insert("target".to_string(), target);
                m.insert("body".to_string(), body);
                results.push(JsonValue::Object(m));
            }
            RenameTask::Visit(node) => {
                let map = node.as_object().ok_or("Expr must be object")?;
                let op = map.get("op").and_then(|v| v.as_str()).ok_or("Expr missing op")?;
                match op {
                    "const" | "hole" => results.push(node.clone()),
                    "var" => {
                        let name = map["name"].as_str().ok_or("var missing name")?;
                        if name == old_var {
                            results.push(expr_var(new_var));
                        } else {
                            results.push(node.clone());
                        }
                    }
                    "add" | "sub" | "mul" | "div" => {
                        let op_static: &'static str = match op {
                            "add" => "add",
                            "sub" => "sub",
                            "mul" => "mul",
                            "div" => "div",
                            _ => unreachable!(),
                        };
                        let args = map["args"].as_array().ok_or("binary op missing args")?;
                        work.push(RenameTask::BuildBin(op_static));
                        work.push(RenameTask::Visit(&args[1]));
                        work.push(RenameTask::Visit(&args[0]));
                    }
                    "pow" => {
                        work.push(RenameTask::BuildPow(map["exp"].clone()));
                        work.push(RenameTask::Visit(&map["base"]));
                    }
                    "call" => {
                        let name = map["name"].as_str().ok_or("call missing name")?;
                        let args = map["args"].as_array().ok_or("call missing args")?;
                        work.push(RenameTask::BuildCall(name.to_string(), args.len()));
                        for a in args.iter().rev() {
                            work.push(RenameTask::Visit(a));
                        }
                    }
                    "subst" => {
                        let bvar = map["var"].as_str().ok_or("subst missing var")?;
                        if bvar == old_var {
                            work.push(RenameTask::BuildSubstShadowed(
                                bvar.to_string(),
                                map["body"].clone(),
                            ));
                            work.push(RenameTask::Visit(&map["repl"]));
                        } else {
                            work.push(RenameTask::BuildSubst(bvar.to_string()));
                            work.push(RenameTask::Visit(&map["body"]));
                            work.push(RenameTask::Visit(&map["repl"]));
                        }
                    }
                    "lim" => {
                        let bvar = map["var"].as_str().ok_or("lim missing var")?;
                        if bvar == old_var {
                            work.push(RenameTask::BuildLimShadowed(
                                bvar.to_string(),
                                map["body"].clone(),
                            ));
                            work.push(RenameTask::Visit(&map["target"]));
                        } else {
                            work.push(RenameTask::BuildLim(bvar.to_string()));
                            work.push(RenameTask::Visit(&map["body"]));
                            work.push(RenameTask::Visit(&map["target"]));
                        }
                    }
                    _ => return Err(format!("invalid Expr op '{}'", op)),
                }
            }
        }
    }

    if results.len() != 1 {
        return Err("rename_free_var internal stack imbalance".to_string());
    }
    Ok(results.pop().unwrap())
}

enum SubstTask<'a> {
    Visit(ExprRef<'a>, usize),
    BuildBin(&'static str),
    BuildPow(JsonValue),
    BuildCall(String, usize),
    BuildSubst(String),
    BuildSubstShadowed(String, JsonValue),
    BuildLim(String),
    BuildLimShadowed(String, JsonValue),
}

/// Strictly iterative capture-avoiding substitution `subst_expr(expr, var, repl)`.
/// Enforces MAX_EXPR_AST_NODES (2048) and MAX_EXPR_AST_DEPTH (32) incrementally BEFORE
/// cloning or allocating expanded nodes.
pub fn subst_expr(expr: &JsonValue, var: &str, repl: &JsonValue) -> Result<JsonValue, String> {
    let (repl_nodes, repl_depth) = expr_stats(repl)?;
    let repl_fv = free_vars(repl);

    let mut work: Vec<SubstTask<'_>> = vec![SubstTask::Visit(ExprRef::Borrowed(expr), 1)];
    let mut results: Vec<JsonValue> = Vec::new();
    let mut total_nodes: usize = 0;

    while let Some(task) = work.pop() {
        match task {
            SubstTask::BuildBin(op) => {
                let a1 = results.pop().ok_or("subst stack underflow")?;
                let a0 = results.pop().ok_or("subst stack underflow")?;
                results.push(expr_bin(op, a0, a1));
            }
            SubstTask::BuildPow(exp) => {
                let base = results.pop().ok_or("subst stack underflow")?;
                let mut m = BTreeMap::new();
                m.insert("op".to_string(), JsonValue::Str("pow".to_string()));
                m.insert("base".to_string(), base);
                m.insert("exp".to_string(), exp);
                results.push(JsonValue::Object(m));
            }
            SubstTask::BuildCall(name, arity) => {
                if results.len() < arity {
                    return Err("subst call stack underflow".to_string());
                }
                let start = results.len() - arity;
                let args = results.split_off(start);
                results.push(expr_call(&name, args));
            }
            SubstTask::BuildSubst(v) => {
                let body = results.pop().ok_or("subst stack underflow")?;
                let new_repl = results.pop().ok_or("subst stack underflow")?;
                let mut m = BTreeMap::new();
                m.insert("op".to_string(), JsonValue::Str("subst".to_string()));
                m.insert("var".to_string(), JsonValue::Str(v));
                m.insert("body".to_string(), body);
                m.insert("repl".to_string(), new_repl);
                results.push(JsonValue::Object(m));
            }
            SubstTask::BuildSubstShadowed(v, body) => {
                let new_repl = results.pop().ok_or("subst stack underflow")?;
                let mut m = BTreeMap::new();
                m.insert("op".to_string(), JsonValue::Str("subst".to_string()));
                m.insert("var".to_string(), JsonValue::Str(v));
                m.insert("body".to_string(), body);
                m.insert("repl".to_string(), new_repl);
                results.push(JsonValue::Object(m));
            }
            SubstTask::BuildLim(v) => {
                let body = results.pop().ok_or("subst stack underflow")?;
                let target = results.pop().ok_or("subst stack underflow")?;
                let mut m = BTreeMap::new();
                m.insert("op".to_string(), JsonValue::Str("lim".to_string()));
                m.insert("var".to_string(), JsonValue::Str(v));
                m.insert("target".to_string(), target);
                m.insert("body".to_string(), body);
                results.push(JsonValue::Object(m));
            }
            SubstTask::BuildLimShadowed(v, body) => {
                let target = results.pop().ok_or("subst stack underflow")?;
                let mut m = BTreeMap::new();
                m.insert("op".to_string(), JsonValue::Str("lim".to_string()));
                m.insert("var".to_string(), JsonValue::Str(v));
                m.insert("target".to_string(), target);
                m.insert("body".to_string(), body);
                results.push(JsonValue::Object(m));
            }
            SubstTask::Visit(eref, depth) => {
                if depth > MAX_EXPR_AST_DEPTH {
                    return Err(format!(
                        "subst_expr depth exceeds MAX_EXPR_AST_DEPTH ({})",
                        MAX_EXPR_AST_DEPTH
                    ));
                }
                let op = eref
                    .as_val()
                    .as_object()
                    .and_then(|m| m.get("op"))
                    .and_then(|v| v.as_str())
                    .ok_or("Expr missing op")?;
                match op {
                    "const" | "hole" => {
                        total_nodes += 1;
                        if total_nodes > MAX_EXPR_AST_NODES {
                            return Err("subst_expr exceeds MAX_EXPR_AST_NODES".to_string());
                        }
                        results.push(match eref {
                            ExprRef::Borrowed(v) => v.clone(),
                            ExprRef::Owned(v) => v,
                        });
                    }
                    "var" => {
                        let name = jget(eref.as_val(), "name")?.as_str().ok_or("var missing name")?;
                        if name == var {
                            if depth + repl_depth - 1 > MAX_EXPR_AST_DEPTH {
                                return Err(
                                    "subst_expr replacement exceeds MAX_EXPR_AST_DEPTH".to_string()
                                );
                            }
                            if total_nodes + repl_nodes > MAX_EXPR_AST_NODES {
                                return Err(
                                    "subst_expr replacement exceeds MAX_EXPR_AST_NODES".to_string()
                                );
                            }
                            total_nodes += repl_nodes;
                            results.push(repl.clone());
                        } else {
                            total_nodes += 1;
                            if total_nodes > MAX_EXPR_AST_NODES {
                                return Err("subst_expr exceeds MAX_EXPR_AST_NODES".to_string());
                            }
                            results.push(match eref {
                                ExprRef::Borrowed(v) => v.clone(),
                                ExprRef::Owned(v) => v,
                            });
                        }
                    }
                    "add" | "sub" | "mul" | "div" => {
                        total_nodes += 1;
                        if total_nodes > MAX_EXPR_AST_NODES {
                            return Err("subst_expr exceeds MAX_EXPR_AST_NODES".to_string());
                        }
                        let op_static: &'static str = match op {
                            "add" => "add",
                            "sub" => "sub",
                            "mul" => "mul",
                            "div" => "div",
                            _ => unreachable!(),
                        };
                        work.push(SubstTask::BuildBin(op_static));
                        match eref {
                            ExprRef::Borrowed(v) => {
                                let args = jget(v, "args")?.as_array().ok_or("binary op missing args")?;
                                work.push(SubstTask::Visit(ExprRef::Borrowed(&args[1]), depth + 1));
                                work.push(SubstTask::Visit(ExprRef::Borrowed(&args[0]), depth + 1));
                            }
                            ExprRef::Owned(JsonValue::Object(mut m)) => {
                                let Some(JsonValue::Array(mut args)) = m.remove("args") else {
                                    return Err("binary op missing args".to_string());
                                };
                                let a1 = args.pop().ok_or("binary op args len < 2")?;
                                let a0 = args.pop().ok_or("binary op args len < 2")?;
                                work.push(SubstTask::Visit(ExprRef::Owned(a1), depth + 1));
                                work.push(SubstTask::Visit(ExprRef::Owned(a0), depth + 1));
                            }
                            _ => return Err("Expr must be object".to_string()),
                        }
                    }
                    "pow" => {
                        total_nodes += 1;
                        if total_nodes > MAX_EXPR_AST_NODES {
                            return Err("subst_expr exceeds MAX_EXPR_AST_NODES".to_string());
                        }
                        match eref {
                            ExprRef::Borrowed(v) => {
                                work.push(SubstTask::BuildPow(jget(v, "exp")?.clone()));
                                work.push(SubstTask::Visit(ExprRef::Borrowed(jget(v, "base")?), depth + 1));
                            }
                            ExprRef::Owned(JsonValue::Object(mut m)) => {
                                let exp = m.remove("exp").ok_or("pow missing exp")?;
                                let base = m.remove("base").ok_or("pow missing base")?;
                                work.push(SubstTask::BuildPow(exp));
                                work.push(SubstTask::Visit(ExprRef::Owned(base), depth + 1));
                            }
                            _ => return Err("Expr must be object".to_string()),
                        }
                    }
                    "call" => {
                        total_nodes += 1;
                        if total_nodes > MAX_EXPR_AST_NODES {
                            return Err("subst_expr exceeds MAX_EXPR_AST_NODES".to_string());
                        }
                        match eref {
                            ExprRef::Borrowed(v) => {
                                let name = jget(v, "name")?.as_str().ok_or("call missing name")?.to_string();
                                let args = jget(v, "args")?.as_array().ok_or("call missing args")?;
                                work.push(SubstTask::BuildCall(name, args.len()));
                                for a in args.iter().rev() {
                                    work.push(SubstTask::Visit(ExprRef::Borrowed(a), depth + 1));
                                }
                            }
                            ExprRef::Owned(JsonValue::Object(mut m)) => {
                                let Some(JsonValue::Str(name)) = m.remove("name") else {
                                    return Err("call missing name".to_string());
                                };
                                let Some(JsonValue::Array(args)) = m.remove("args") else {
                                    return Err("call missing args".to_string());
                                };
                                work.push(SubstTask::BuildCall(name, args.len()));
                                for a in args.into_iter().rev() {
                                    work.push(SubstTask::Visit(ExprRef::Owned(a), depth + 1));
                                }
                            }
                            _ => return Err("Expr must be object".to_string()),
                        }
                    }
                    "subst" | "lim" => {
                        let is_subst = op == "subst";
                        let side_key = if is_subst { "repl" } else { "target" };
                        let bvar = jget(eref.as_val(), "var")?
                            .as_str()
                            .ok_or("binder missing var")?
                            .to_string();
                        if bvar == var {
                            let (bn, bd) = expr_stats(jget(eref.as_val(), "body")?)?;
                            if depth + bd > MAX_EXPR_AST_DEPTH {
                                return Err("subst_expr shadowed body exceeds MAX_EXPR_AST_DEPTH".to_string());
                            }
                            if total_nodes + 1 + bn > MAX_EXPR_AST_NODES {
                                return Err("subst_expr shadowed body exceeds MAX_EXPR_AST_NODES".to_string());
                            }
                            total_nodes += 1 + bn;
                            match eref {
                                ExprRef::Borrowed(v) => {
                                    let body_clone = jget(v, "body")?.clone();
                                    if is_subst {
                                        work.push(SubstTask::BuildSubstShadowed(bvar, body_clone));
                                    } else {
                                        work.push(SubstTask::BuildLimShadowed(bvar, body_clone));
                                    }
                                    work.push(SubstTask::Visit(
                                        ExprRef::Borrowed(jget(v, side_key)?),
                                        depth + 1,
                                    ));
                                }
                                ExprRef::Owned(JsonValue::Object(mut m)) => {
                                    let body = m.remove("body").ok_or("binder missing body")?;
                                    let side = m.remove(side_key).ok_or("binder missing side")?;
                                    if is_subst {
                                        work.push(SubstTask::BuildSubstShadowed(bvar, body));
                                    } else {
                                        work.push(SubstTask::BuildLimShadowed(bvar, body));
                                    }
                                    work.push(SubstTask::Visit(ExprRef::Owned(side), depth + 1));
                                }
                                _ => return Err("Expr must be object".to_string()),
                            }
                        } else {
                            total_nodes += 1;
                            if total_nodes > MAX_EXPR_AST_NODES {
                                return Err("subst_expr exceeds MAX_EXPR_AST_NODES".to_string());
                            }
                            if repl_fv.contains(&bvar) {
                                let body_ref = jget(eref.as_val(), "body")?;
                                let mut avoid = all_vars(body_ref);
                                avoid.extend(repl_fv.iter().cloned());
                                avoid.insert(var.to_string());
                                avoid.insert(bvar.clone());
                                let fresh = pick_fresh_var(&avoid);
                                let renamed_body =
                                    rename_free_var_iterative(body_ref, &bvar, &fresh)?;
                                if is_subst {
                                    work.push(SubstTask::BuildSubst(fresh));
                                } else {
                                    work.push(SubstTask::BuildLim(fresh));
                                }
                                work.push(SubstTask::Visit(
                                    ExprRef::Owned(renamed_body),
                                    depth + 1,
                                ));
                                match eref {
                                    ExprRef::Borrowed(v) => {
                                        work.push(SubstTask::Visit(
                                            ExprRef::Borrowed(jget(v, side_key)?),
                                            depth + 1,
                                        ));
                                    }
                                    ExprRef::Owned(JsonValue::Object(mut m)) => {
                                        let side = m.remove(side_key).ok_or("binder missing side")?;
                                        work.push(SubstTask::Visit(
                                            ExprRef::Owned(side),
                                            depth + 1,
                                        ));
                                    }
                                    _ => return Err("Expr must be object".to_string()),
                                }
                            } else {
                                if is_subst {
                                    work.push(SubstTask::BuildSubst(bvar));
                                } else {
                                    work.push(SubstTask::BuildLim(bvar));
                                }
                                match eref {
                                    ExprRef::Borrowed(v) => {
                                        work.push(SubstTask::Visit(
                                            ExprRef::Borrowed(jget(v, "body")?),
                                            depth + 1,
                                        ));
                                        work.push(SubstTask::Visit(
                                            ExprRef::Borrowed(jget(v, side_key)?),
                                            depth + 1,
                                        ));
                                    }
                                    ExprRef::Owned(JsonValue::Object(mut m)) => {
                                        let body = m.remove("body").ok_or("binder missing body")?;
                                        let side = m.remove(side_key).ok_or("binder missing side")?;
                                        work.push(SubstTask::Visit(
                                            ExprRef::Owned(body),
                                            depth + 1,
                                        ));
                                        work.push(SubstTask::Visit(
                                            ExprRef::Owned(side),
                                            depth + 1,
                                        ));
                                    }
                                    _ => return Err("Expr must be object".to_string()),
                                }
                            }
                        }
                    }
                    _ => return Err(format!("invalid Expr op '{}'", op)),
                }
            }
        }
    }

    if results.len() != 1 {
        return Err("subst_expr internal stack imbalance".to_string());
    }
    Ok(results.pop().unwrap())
}

enum InstTask<'a> {
    Visit(ExprRef<'a>, usize),
    BuildBin(&'static str),
    BuildPow(JsonValue),
    BuildCall(String, usize),
    BuildSubst(String),
    BuildLim(String),
}

/// Strictly iterative capture-avoiding macro hole instantiation.
/// Enforces strict `^__param_([0-9]+)$` and enforces MAX_EXPR_AST_NODES (2048) and
/// MAX_EXPR_AST_DEPTH (32) incrementally BEFORE cloning or allocating expanded nodes.
pub fn instantiate_holes(template: &JsonValue, bindings: &[JsonValue]) -> Result<JsonValue, String> {
    let mut binding_stats = Vec::with_capacity(bindings.len());
    let mut bindings_fv = BTreeSet::new();
    for b in bindings {
        binding_stats.push(expr_stats(b)?);
        bindings_fv.extend(free_vars(b));
    }

    let mut work: Vec<InstTask<'_>> = vec![InstTask::Visit(ExprRef::Borrowed(template), 1)];
    let mut results: Vec<JsonValue> = Vec::new();
    let mut total_nodes: usize = 0;

    while let Some(task) = work.pop() {
        match task {
            InstTask::BuildBin(op) => {
                let a1 = results.pop().ok_or("instantiate stack underflow")?;
                let a0 = results.pop().ok_or("instantiate stack underflow")?;
                results.push(expr_bin(op, a0, a1));
            }
            InstTask::BuildPow(exp) => {
                let base = results.pop().ok_or("instantiate stack underflow")?;
                let mut m = BTreeMap::new();
                m.insert("op".to_string(), JsonValue::Str("pow".to_string()));
                m.insert("base".to_string(), base);
                m.insert("exp".to_string(), exp);
                results.push(JsonValue::Object(m));
            }
            InstTask::BuildCall(name, arity) => {
                if results.len() < arity {
                    return Err("instantiate call stack underflow".to_string());
                }
                let start = results.len() - arity;
                let args = results.split_off(start);
                results.push(expr_call(&name, args));
            }
            InstTask::BuildSubst(v) => {
                let body = results.pop().ok_or("instantiate stack underflow")?;
                let repl = results.pop().ok_or("instantiate stack underflow")?;
                let mut m = BTreeMap::new();
                m.insert("op".to_string(), JsonValue::Str("subst".to_string()));
                m.insert("var".to_string(), JsonValue::Str(v));
                m.insert("body".to_string(), body);
                m.insert("repl".to_string(), repl);
                results.push(JsonValue::Object(m));
            }
            InstTask::BuildLim(v) => {
                let body = results.pop().ok_or("instantiate stack underflow")?;
                let target = results.pop().ok_or("instantiate stack underflow")?;
                let mut m = BTreeMap::new();
                m.insert("op".to_string(), JsonValue::Str("lim".to_string()));
                m.insert("var".to_string(), JsonValue::Str(v));
                m.insert("target".to_string(), target);
                m.insert("body".to_string(), body);
                results.push(JsonValue::Object(m));
            }
            InstTask::Visit(eref, depth) => {
                if depth > MAX_EXPR_AST_DEPTH {
                    return Err(format!(
                        "instantiate_holes depth exceeds MAX_EXPR_AST_DEPTH ({})",
                        MAX_EXPR_AST_DEPTH
                    ));
                }
                let op = eref
                    .as_val()
                    .as_object()
                    .and_then(|m| m.get("op"))
                    .and_then(|v| v.as_str())
                    .ok_or("Expr missing op")?;
                match op {
                    "const" | "var" => {
                        total_nodes += 1;
                        if total_nodes > MAX_EXPR_AST_NODES {
                            return Err("instantiate_holes exceeds MAX_EXPR_AST_NODES".to_string());
                        }
                        results.push(match eref {
                            ExprRef::Borrowed(v) => v.clone(),
                            ExprRef::Owned(v) => v,
                        });
                    }
                    "hole" => {
                        let idx = jget(eref.as_val(), "idx")?
                            .as_usize()
                            .ok_or("hole.idx must be non-negative integer")?;
                        if idx >= bindings.len() {
                            return Err(format!(
                                "hole index {} out of bounds for {} bindings",
                                idx,
                                bindings.len()
                            ));
                        }
                        let (bn, bd) = binding_stats[idx];
                        if depth + bd - 1 > MAX_EXPR_AST_DEPTH {
                            return Err(
                                "instantiate_holes binding exceeds MAX_EXPR_AST_DEPTH".to_string()
                            );
                        }
                        if total_nodes + bn > MAX_EXPR_AST_NODES {
                            return Err(
                                "instantiate_holes binding exceeds MAX_EXPR_AST_NODES".to_string()
                            );
                        }
                        total_nodes += bn;
                        results.push(bindings[idx].clone());
                    }
                    "add" | "sub" | "mul" | "div" => {
                        total_nodes += 1;
                        if total_nodes > MAX_EXPR_AST_NODES {
                            return Err("instantiate_holes exceeds MAX_EXPR_AST_NODES".to_string());
                        }
                        let op_static: &'static str = match op {
                            "add" => "add",
                            "sub" => "sub",
                            "mul" => "mul",
                            "div" => "div",
                            _ => unreachable!(),
                        };
                        work.push(InstTask::BuildBin(op_static));
                        match eref {
                            ExprRef::Borrowed(v) => {
                                let args = jget(v, "args")?.as_array().ok_or("binary op missing args")?;
                                work.push(InstTask::Visit(ExprRef::Borrowed(&args[1]), depth + 1));
                                work.push(InstTask::Visit(ExprRef::Borrowed(&args[0]), depth + 1));
                            }
                            ExprRef::Owned(JsonValue::Object(mut m)) => {
                                let Some(JsonValue::Array(mut args)) = m.remove("args") else {
                                    return Err("binary op missing args".to_string());
                                };
                                let a1 = args.pop().ok_or("binary op args len < 2")?;
                                let a0 = args.pop().ok_or("binary op args len < 2")?;
                                work.push(InstTask::Visit(ExprRef::Owned(a1), depth + 1));
                                work.push(InstTask::Visit(ExprRef::Owned(a0), depth + 1));
                            }
                            _ => return Err("Expr must be object".to_string()),
                        }
                    }
                    "pow" => {
                        total_nodes += 1;
                        if total_nodes > MAX_EXPR_AST_NODES {
                            return Err("instantiate_holes exceeds MAX_EXPR_AST_NODES".to_string());
                        }
                        match eref {
                            ExprRef::Borrowed(v) => {
                                work.push(InstTask::BuildPow(jget(v, "exp")?.clone()));
                                work.push(InstTask::Visit(ExprRef::Borrowed(jget(v, "base")?), depth + 1));
                            }
                            ExprRef::Owned(JsonValue::Object(mut m)) => {
                                let exp = m.remove("exp").ok_or("pow missing exp")?;
                                let base = m.remove("base").ok_or("pow missing base")?;
                                work.push(InstTask::BuildPow(exp));
                                work.push(InstTask::Visit(ExprRef::Owned(base), depth + 1));
                            }
                            _ => return Err("Expr must be object".to_string()),
                        }
                    }
                    "call" => {
                        total_nodes += 1;
                        if total_nodes > MAX_EXPR_AST_NODES {
                            return Err("instantiate_holes exceeds MAX_EXPR_AST_NODES".to_string());
                        }
                        match eref {
                            ExprRef::Borrowed(v) => {
                                let name = jget(v, "name")?.as_str().ok_or("call missing name")?.to_string();
                                let args = jget(v, "args")?.as_array().ok_or("call missing args")?;
                                work.push(InstTask::BuildCall(name, args.len()));
                                for a in args.iter().rev() {
                                    work.push(InstTask::Visit(ExprRef::Borrowed(a), depth + 1));
                                }
                            }
                            ExprRef::Owned(JsonValue::Object(mut m)) => {
                                let Some(JsonValue::Str(name)) = m.remove("name") else {
                                    return Err("call missing name".to_string());
                                };
                                let Some(JsonValue::Array(args)) = m.remove("args") else {
                                    return Err("call missing args".to_string());
                                };
                                work.push(InstTask::BuildCall(name, args.len()));
                                for a in args.into_iter().rev() {
                                    work.push(InstTask::Visit(ExprRef::Owned(a), depth + 1));
                                }
                            }
                            _ => return Err("Expr must be object".to_string()),
                        }
                    }
                    "subst" => {
                        total_nodes += 1;
                        if total_nodes > MAX_EXPR_AST_NODES {
                            return Err("instantiate_holes exceeds MAX_EXPR_AST_NODES".to_string());
                        }
                        let bvar = jget(eref.as_val(), "var")?
                            .as_str()
                            .ok_or("subst missing var")?
                            .to_string();
                        if let Some(rest) = bvar.strip_prefix("__param_") {
                            if rest.is_empty()
                                || !rest.as_bytes().iter().all(|b| b.is_ascii_digit())
                            {
                                return Err(format!(
                                    "subst __param_ var '{}' must strictly match ^__param_([0-9]+)$",
                                    bvar
                                ));
                            }
                            let k: usize = rest
                                .parse()
                                .map_err(|_| format!("invalid __param_ index in '{}'", bvar))?;
                            let bind = bindings
                                .get(k)
                                .ok_or_else(|| format!("__param_{} out of bounds", k))?;
                            let bind_map = bind
                                .as_object()
                                .ok_or("__param_k binding must be var Expr")?;
                            if bind_map.get("op").and_then(|v| v.as_str()) != Some("var") {
                                return Err(format!("__param_{} binding must be a var Expr", k));
                            }
                            let target_v = bind_map
                                .get("name")
                                .and_then(|v| v.as_str())
                                .ok_or("var binding missing name")?
                                .to_string();
                            work.push(InstTask::BuildSubst(target_v));
                            match eref {
                                ExprRef::Borrowed(v) => {
                                    work.push(InstTask::Visit(
                                        ExprRef::Borrowed(jget(v, "body")?),
                                        depth + 1,
                                    ));
                                    work.push(InstTask::Visit(
                                        ExprRef::Borrowed(jget(v, "repl")?),
                                        depth + 1,
                                    ));
                                }
                                ExprRef::Owned(JsonValue::Object(mut m)) => {
                                    let body = m.remove("body").ok_or("subst missing body")?;
                                    let repl = m.remove("repl").ok_or("subst missing repl")?;
                                    work.push(InstTask::Visit(ExprRef::Owned(body), depth + 1));
                                    work.push(InstTask::Visit(ExprRef::Owned(repl), depth + 1));
                                }
                                _ => return Err("Expr must be object".to_string()),
                            }
                        } else if bindings_fv.contains(&bvar) {
                            let body_ref = jget(eref.as_val(), "body")?;
                            let mut avoid = all_vars(body_ref);
                            avoid.extend(bindings_fv.iter().cloned());
                            avoid.insert(bvar.clone());
                            let fresh = pick_fresh_var(&avoid);
                            let renamed_body =
                                rename_free_var_iterative(body_ref, &bvar, &fresh)?;
                            work.push(InstTask::BuildSubst(fresh));
                            work.push(InstTask::Visit(ExprRef::Owned(renamed_body), depth + 1));
                            match eref {
                                ExprRef::Borrowed(v) => {
                                    work.push(InstTask::Visit(
                                        ExprRef::Borrowed(jget(v, "repl")?),
                                        depth + 1,
                                    ));
                                }
                                ExprRef::Owned(JsonValue::Object(mut m)) => {
                                    let repl = m.remove("repl").ok_or("subst missing repl")?;
                                    work.push(InstTask::Visit(ExprRef::Owned(repl), depth + 1));
                                }
                                _ => return Err("Expr must be object".to_string()),
                            }
                        } else {
                            work.push(InstTask::BuildSubst(bvar));
                            match eref {
                                ExprRef::Borrowed(v) => {
                                    work.push(InstTask::Visit(
                                        ExprRef::Borrowed(jget(v, "body")?),
                                        depth + 1,
                                    ));
                                    work.push(InstTask::Visit(
                                        ExprRef::Borrowed(jget(v, "repl")?),
                                        depth + 1,
                                    ));
                                }
                                ExprRef::Owned(JsonValue::Object(mut m)) => {
                                    let body = m.remove("body").ok_or("subst missing body")?;
                                    let repl = m.remove("repl").ok_or("subst missing repl")?;
                                    work.push(InstTask::Visit(ExprRef::Owned(body), depth + 1));
                                    work.push(InstTask::Visit(ExprRef::Owned(repl), depth + 1));
                                }
                                _ => return Err("Expr must be object".to_string()),
                            }
                        }
                    }
                    "lim" => {
                        total_nodes += 1;
                        if total_nodes > MAX_EXPR_AST_NODES {
                            return Err("instantiate_holes exceeds MAX_EXPR_AST_NODES".to_string());
                        }
                        let bvar = jget(eref.as_val(), "var")?
                            .as_str()
                            .ok_or("lim missing var")?
                            .to_string();
                        if bindings_fv.contains(&bvar) {
                            let body_ref = jget(eref.as_val(), "body")?;
                            let mut avoid = all_vars(body_ref);
                            avoid.extend(bindings_fv.iter().cloned());
                            avoid.insert(bvar.clone());
                            let fresh = pick_fresh_var(&avoid);
                            let renamed_body =
                                rename_free_var_iterative(body_ref, &bvar, &fresh)?;
                            work.push(InstTask::BuildLim(fresh));
                            work.push(InstTask::Visit(ExprRef::Owned(renamed_body), depth + 1));
                            match eref {
                                ExprRef::Borrowed(v) => {
                                    work.push(InstTask::Visit(
                                        ExprRef::Borrowed(jget(v, "target")?),
                                        depth + 1,
                                    ));
                                }
                                ExprRef::Owned(JsonValue::Object(mut m)) => {
                                    let target = m.remove("target").ok_or("lim missing target")?;
                                    work.push(InstTask::Visit(ExprRef::Owned(target), depth + 1));
                                }
                                _ => return Err("Expr must be object".to_string()),
                            }
                        } else {
                            work.push(InstTask::BuildLim(bvar));
                            match eref {
                                ExprRef::Borrowed(v) => {
                                    work.push(InstTask::Visit(
                                        ExprRef::Borrowed(jget(v, "body")?),
                                        depth + 1,
                                    ));
                                    work.push(InstTask::Visit(
                                        ExprRef::Borrowed(jget(v, "target")?),
                                        depth + 1,
                                    ));
                                }
                                ExprRef::Owned(JsonValue::Object(mut m)) => {
                                    let body = m.remove("body").ok_or("lim missing body")?;
                                    let target = m.remove("target").ok_or("lim missing target")?;
                                    work.push(InstTask::Visit(ExprRef::Owned(body), depth + 1));
                                    work.push(InstTask::Visit(ExprRef::Owned(target), depth + 1));
                                }
                                _ => return Err("Expr must be object".to_string()),
                            }
                        }
                    }
                    _ => return Err(format!("invalid Expr op '{}'", op)),
                }
            }
        }
    }

    if results.len() != 1 {
        return Err("instantiate_holes internal stack imbalance".to_string());
    }
    Ok(results.pop().unwrap())
}

#[derive(Clone, Debug)]
pub struct OperatorDef {
    pub op_id: String,
    pub kind: String,
    pub params: Vec<String>,
    pub body: Option<JsonValue>,
    pub extension_spec: Option<BTreeMap<String, JsonValue>>,
    pub raw_value: JsonValue,
}

impl OperatorDef {
    pub fn from_json(val: &JsonValue) -> Result<Self, String> {
        let map = val
            .as_object()
            .ok_or_else(|| "OperatorDef must be a JSON object".to_string())?;
        check_req_opt_keys(map, &["op_id", "kind", "params"], &["body", "extension_spec"])?;

        let op_id = map["op_id"]
            .as_str()
            .ok_or("OperatorDef.op_id must be string")?
            .to_string();
        if !is_valid_ident(&op_id) {
            return Err(format!("invalid OperatorDef.op_id '{}'", op_id));
        }

        let kind = map["kind"]
            .as_str()
            .ok_or("OperatorDef.kind must be string")?
            .to_string();
        if !OP_KIND_LIST.contains(&kind.as_str()) {
            return Err(format!("invalid OperatorDef.kind '{}'", kind));
        }

        let params_arr = map["params"]
            .as_array()
            .ok_or("OperatorDef.params must be array")?;
        if params_arr.is_empty() || params_arr.len() > 8 {
            return Err("OperatorDef.params must have length 1..8".to_string());
        }
        let mut params = Vec::with_capacity(params_arr.len());
        let mut seen = BTreeSet::new();
        for p in params_arr {
            let ps = p.as_str().ok_or("OperatorDef param must be string")?;
            if !is_valid_var(ps) {
                return Err(format!("invalid OperatorDef param '{}'", ps));
            }
            if !seen.insert(ps.to_string()) {
                return Err(format!("duplicate OperatorDef param '{}'", ps));
            }
            params.push(ps.to_string());
        }

        let (body, extension_spec) = if kind == "MACRO_SCHEMA" {
            if map.contains_key("extension_spec") {
                return Err("MACRO_SCHEMA forbids extension_spec".to_string());
            }
            let b = map.get("body").ok_or("MACRO_SCHEMA requires body")?;
            validate_expr(b, true)?;
            let fv = free_vars(b);
            if !fv.is_empty() {
                return Err(format!(
                    "MACRO_SCHEMA '{}' body must be closed (found free vars: {:?})",
                    op_id, fv
                ));
            }
            (Some(b.clone()), None)
        } else {
            if map.contains_key("body") {
                return Err("ALGEBRA_EXTENSION forbids body".to_string());
            }
            let es = map
                .get("extension_spec")
                .and_then(|v| v.as_object())
                .ok_or("ALGEBRA_EXTENSION requires object extension_spec")?;
            let ext_kind = es
                .get("extension_kind")
                .and_then(|v| v.as_str())
                .ok_or("extension_spec missing string extension_kind")?;
            if ext_kind != "DUAL_RING_Q_EPS2" && ext_kind != "TENSOR_BORDER_APOLARITY" {
                return Err(format!("unsupported extension_kind '{}'", ext_kind));
            }
            if ext_kind == "DUAL_RING_Q_EPS2" && params.len() != 2 {
                return Err("DUAL_RING_Q_EPS2 operator requires params.len() == 2".to_string());
            }
            (None, Some(es.clone()))
        };

        Ok(Self {
            op_id,
            kind,
            params,
            body,
            extension_spec,
            raw_value: val.clone(),
        })
    }

    pub fn kind_id(&self) -> u8 {
        if self.kind == "MACRO_SCHEMA" { 0 } else { 1 }
    }

    pub fn extension_kind(&self) -> Option<&str> {
        self.extension_spec
            .as_ref()
            .and_then(|m| m.get("extension_kind"))
            .and_then(|v| v.as_str())
    }

    pub fn structural_sha256(&self) -> Result<String, String> {
        let mut payload = BTreeMap::new();
        payload.insert(
            "arity".to_string(),
            JsonValue::Int(BigInt::from_usize(self.params.len())),
        );
        payload.insert("kind".to_string(), JsonValue::Str(self.kind.clone()));
        if let Some(ref b) = self.body {
            payload.insert("body_db".to_string(), debruijn_canonical(b)?);
        } else if let Some(ref es) = self.extension_spec {
            payload.insert("extension_spec".to_string(), JsonValue::Object(es.clone()));
        }
        Ok(sha256_canonical(&JsonValue::Object(payload)))
    }

    pub fn mdl_cost(&self) -> usize {
        if let Some(ref b) = self.body {
            2 + self.params.len() + expr_size(b)
        } else if let Some(ref es) = self.extension_spec {
            4 + self.params.len() + es.len()
        } else {
            0
        }
    }
}

#[derive(Clone, Debug)]
pub struct KnowledgeRecord {
    pub record_id: String,
    pub kind: String,
    pub title: String,
    pub assumptions: Vec<String>,
    pub uses: Vec<String>,
    pub statement: BTreeMap<String, JsonValue>,
    pub steps: Vec<BTreeMap<String, JsonValue>>,
    pub metadata: BTreeMap<String, JsonValue>,
    pub operator_def: Option<OperatorDef>,
}

impl KnowledgeRecord {
    pub fn from_wire_parts(
        kobj_blob: &JsonValue,
        operator_def: Option<OperatorDef>,
        steps_raw: Vec<JsonValue>,
    ) -> Result<Self, String> {
        let map = kobj_blob
            .as_object()
            .ok_or("KOBJ blob must be a JSON object")?;
        check_exact_keys(
            map,
            &[
                "record_id",
                "kind",
                "title",
                "assumptions",
                "uses",
                "statement",
                "metadata",
            ],
        )?;

        let record_id = map["record_id"]
            .as_str()
            .ok_or("record_id must be string")?
            .to_string();
        if !is_valid_ident(&record_id) {
            return Err(format!("invalid record_id '{}'", record_id));
        }

        let kind = map["kind"]
            .as_str()
            .ok_or("kind must be string")?
            .to_string();
        if !RECORD_KIND_LIST.contains(&kind.as_str()) {
            return Err(format!("invalid record kind '{}'", kind));
        }

        let title = map["title"]
            .as_str()
            .ok_or("title must be string")?
            .to_string();
        let title_len = title.chars().count();
        if title_len == 0 || title_len > 256 {
            return Err("title length must be in 1..256".to_string());
        }

        let assumptions_arr = map["assumptions"]
            .as_array()
            .ok_or("assumptions must be array")?;
        let mut assumptions = Vec::with_capacity(assumptions_arr.len());
        for a in assumptions_arr {
            let s = a.as_str().ok_or("assumption must be string")?;
            if s.chars().count() > MAX_TEXT_LEN {
                return Err("assumption exceeds MAX_TEXT_LEN".to_string());
            }
            assumptions.push(s.to_string());
        }

        let uses_arr = map["uses"].as_array().ok_or("uses must be array")?;
        let mut uses = Vec::with_capacity(uses_arr.len());
        let mut seen_uses = BTreeSet::new();
        for u in uses_arr {
            let us = u.as_str().ok_or("use entry must be string")?;
            if !is_valid_ident(us) {
                return Err(format!("invalid use ident '{}'", us));
            }
            if us == record_id {
                return Err(format!("record '{}' cannot use itself", record_id));
            }
            if !seen_uses.insert(us.to_string()) {
                return Err(format!("duplicate use '{}' in record '{}'", us, record_id));
            }
            uses.push(us.to_string());
        }

        let statement = map["statement"]
            .as_object()
            .ok_or("statement must be JSON object")?
            .clone();
        let metadata = map["metadata"]
            .as_object()
            .ok_or("metadata must be JSON object")?
            .clone();

        if steps_raw.len() > MAX_PROOF_STEPS {
            return Err(format!(
                "step count exceeds MAX_PROOF_STEPS ({})",
                MAX_PROOF_STEPS
            ));
        }
        let mut steps = Vec::with_capacity(steps_raw.len());
        for st in steps_raw {
            let sm = st
                .as_object()
                .ok_or("proof step must be JSON object")?
                .clone();
            steps.push(sm);
        }

        if kind == "OPERATOR_DEF" && operator_def.is_none() {
            return Err("OPERATOR_DEF record missing operator_def".to_string());
        }
        if kind != "OPERATOR_DEF" && operator_def.is_some() {
            return Err("non-OPERATOR_DEF record must not have operator_def".to_string());
        }

        Ok(Self {
            record_id,
            kind,
            title,
            assumptions,
            uses,
            statement,
            steps,
            metadata,
            operator_def,
        })
    }

    pub fn kind_id(&self) -> u8 {
        RECORD_KIND_LIST
            .iter()
            .position(|&k| k == self.kind)
            .unwrap_or(255) as u8
    }

    pub fn to_dict(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("record_id".to_string(), JsonValue::Str(self.record_id.clone()));
        m.insert("kind".to_string(), JsonValue::Str(self.kind.clone()));
        m.insert("title".to_string(), JsonValue::Str(self.title.clone()));
        m.insert(
            "assumptions".to_string(),
            JsonValue::Array(
                self.assumptions
                    .iter()
                    .map(|s| JsonValue::Str(s.clone()))
                    .collect(),
            ),
        );
        m.insert(
            "uses".to_string(),
            JsonValue::Array(self.uses.iter().map(|s| JsonValue::Str(s.clone())).collect()),
        );
        m.insert(
            "statement".to_string(),
            JsonValue::Object(self.statement.clone()),
        );
        m.insert(
            "steps".to_string(),
            JsonValue::Array(
                self.steps
                    .iter()
                    .map(|st| JsonValue::Object(st.clone()))
                    .collect(),
            ),
        );
        m.insert(
            "metadata".to_string(),
            JsonValue::Object(self.metadata.clone()),
        );
        if let Some(ref od) = self.operator_def {
            m.insert("operator_def".to_string(), od.raw_value.clone());
        }
        JsonValue::Object(m)
    }

    pub fn record_sha256(&self) -> String {
        sha256_canonical(&self.to_dict())
    }

    pub fn structural_sha256(&self) -> Result<String, String> {
        let mut payload = BTreeMap::new();
        payload.insert(
            "assumptions".to_string(),
            JsonValue::Array(
                self.assumptions
                    .iter()
                    .map(|s| JsonValue::Str(s.clone()))
                    .collect(),
            ),
        );
        payload.insert("kind".to_string(), JsonValue::Str(self.kind.clone()));
        payload.insert(
            "statement".to_string(),
            normalize_exprs(&JsonValue::Object(self.statement.clone()))?,
        );
        if let Some(ref od) = self.operator_def {
            payload.insert(
                "operator_def_sha256".to_string(),
                JsonValue::Str(od.structural_sha256()?),
            );
        }
        Ok(sha256_canonical(&JsonValue::Object(payload)))
    }

    pub fn mdl_cost(&self) -> Result<usize, String> {
        let op_mdl = self.operator_def.as_ref().map(|o| o.mdl_cost()).unwrap_or(0);
        let stmt_nodes = count_expr_nodes(&JsonValue::Object(self.statement.clone()))?;
        let mut steps_nodes: usize = 0;
        for st in &self.steps {
            steps_nodes += count_expr_nodes(&JsonValue::Object(st.clone()))?;
        }
        Ok(2 + self.assumptions.len()
            + self.uses.len()
            + self.steps.len()
            + op_mdl
            + stmt_nodes
            + steps_nodes)
    }
}

struct EvalBudget {
    rem_expansions: usize,
    rem_nodes: usize,
}

impl EvalBudget {
    fn new() -> Self {
        Self {
            rem_expansions: MAX_OP_EXPAND_FUEL,
            rem_nodes: MAX_EVAL_NODES,
        }
    }

    fn charge_node(&mut self) -> Result<(), String> {
        if self.rem_nodes == 0 {
            return Err(format!(
                "evaluation node budget exhausted (MAX_EVAL_NODES = {})",
                MAX_EVAL_NODES
            ));
        }
        self.rem_nodes -= 1;
        Ok(())
    }

    fn charge_expansion(&mut self) -> Result<(), String> {
        if self.rem_expansions == 0 {
            return Err(format!(
                "evaluation expansion budget exhausted (MAX_OP_EXPAND_FUEL = {})",
                MAX_OP_EXPAND_FUEL
            ));
        }
        self.rem_expansions -= 1;
        Ok(())
    }
}

enum EvalVal {
    Rat(RatFunc),
    Dual(RatFunc, RatFunc),
}

enum EvalTask<'a> {
    EvalStd(ExprRef<'a>),
    EvalDual(ExprRef<'a>, String),
    StdBin(&'static str),
    StdPow(i32),
    StdLim(String),
    ExtractDval,
    DualBin(&'static str),
    DualPow(i32),
}

/// Strictly iterative exact evaluation of an Expr to a RatFunc (zero native recursion).
/// Enforces a shared mutable `(rem_expansions, rem_nodes)` budget across all branches
/// and both standard and dual-ring evaluation.
pub fn eval_expr_exact(
    expr: &JsonValue,
    op_defs: &BTreeMap<String, OperatorDef>,
) -> Result<RatFunc, String> {
    validate_expr(expr, false)?;
    let mut budget = EvalBudget::new();
    eval_expr_with_budget(expr, op_defs, &mut budget)
}

fn eval_expr_with_budget(
    expr: &JsonValue,
    op_defs: &BTreeMap<String, OperatorDef>,
    budget: &mut EvalBudget,
) -> Result<RatFunc, String> {
    let mut tasks: Vec<EvalTask<'_>> = vec![EvalTask::EvalStd(ExprRef::Borrowed(expr))];
    let mut vals: Vec<EvalVal> = Vec::new();

    while let Some(task) = tasks.pop() {
        match task {
            EvalTask::StdBin(op) => {
                let EvalVal::Rat(b) = vals.pop().ok_or("eval stack underflow")? else {
                    return Err("eval type mismatch".to_string());
                };
                let EvalVal::Rat(a) = vals.pop().ok_or("eval stack underflow")? else {
                    return Err("eval type mismatch".to_string());
                };
                let res = match op {
                    "add" => a.add(&b)?,
                    "sub" => a.sub(&b)?,
                    "mul" => a.mul(&b)?,
                    "div" => a.div(&b)?,
                    _ => unreachable!(),
                };
                vals.push(EvalVal::Rat(res));
            }
            EvalTask::StdPow(exp) => {
                let EvalVal::Rat(base) = vals.pop().ok_or("eval stack underflow")? else {
                    return Err("eval type mismatch".to_string());
                };
                vals.push(EvalVal::Rat(base.pow_i32(exp)?));
            }
            EvalTask::StdLim(var) => {
                let EvalVal::Rat(body) = vals.pop().ok_or("eval stack underflow")? else {
                    return Err("eval type mismatch".to_string());
                };
                let EvalVal::Rat(target) = vals.pop().ok_or("eval stack underflow")? else {
                    return Err("eval type mismatch".to_string());
                };
                vals.push(EvalVal::Rat(body.eval_limit(&var, &target)?));
            }
            EvalTask::ExtractDval => {
                let EvalVal::Dual(_v, dval) = vals.pop().ok_or("eval stack underflow")? else {
                    return Err("eval dual type mismatch".to_string());
                };
                vals.push(EvalVal::Rat(dval));
            }
            EvalTask::DualBin(op) => {
                let EvalVal::Dual(v2, d2) = vals.pop().ok_or("eval stack underflow")? else {
                    return Err("eval dual type mismatch".to_string());
                };
                let EvalVal::Dual(v1, d1) = vals.pop().ok_or("eval stack underflow")? else {
                    return Err("eval dual type mismatch".to_string());
                };
                let (v, d) = match op {
                    "add" => (v1.add(&v2)?, d1.add(&d2)?),
                    "sub" => (v1.sub(&v2)?, d1.sub(&d2)?),
                    "mul" => {
                        let val = v1.mul(&v2)?;
                        let dval = d1.mul(&v2)?.add(&v1.mul(&d2)?)?;
                        (val, dval)
                    }
                    "div" => {
                        let val = v1.div(&v2)?;
                        let num = d1.mul(&v2)?.sub(&v1.mul(&d2)?)?;
                        let den = v2.mul(&v2)?;
                        (val, num.div(&den)?)
                    }
                    _ => unreachable!(),
                };
                vals.push(EvalVal::Dual(v, d));
            }
            EvalTask::DualPow(k) => {
                let EvalVal::Dual(vb, db) = vals.pop().ok_or("eval stack underflow")? else {
                    return Err("eval dual type mismatch".to_string());
                };
                if k == 0 {
                    vals.push(EvalVal::Dual(RatFunc::one(), RatFunc::zero()));
                } else {
                    let val = vb.pow_i32(k)?;
                    let k_rf = RatFunc::from_rat(BigRat::from_i64(k as i64));
                    let vb_km1 = vb.pow_i32(k - 1)?;
                    let dval = k_rf.mul(&vb_km1)?.mul(&db)?;
                    vals.push(EvalVal::Dual(val, dval));
                }
            }
            EvalTask::EvalStd(eref) => {
                budget.charge_node()?;
                let op = eref
                    .as_val()
                    .as_object()
                    .and_then(|m| m.get("op"))
                    .and_then(|v| v.as_str())
                    .ok_or("Expr missing op")?;
                match op {
                    "const" => {
                        let r = parse_exact_rational(jget(eref.as_val(), "val")?)?;
                        vals.push(EvalVal::Rat(RatFunc::from_rat(r)));
                    }
                    "var" => {
                        let name = jget(eref.as_val(), "name")?.as_str().ok_or("var missing name")?;
                        vals.push(EvalVal::Rat(RatFunc::var(name)));
                    }
                    "add" | "sub" | "mul" | "div" => {
                        let op_static: &'static str = match op {
                            "add" => "add",
                            "sub" => "sub",
                            "mul" => "mul",
                            "div" => "div",
                            _ => unreachable!(),
                        };
                        tasks.push(EvalTask::StdBin(op_static));
                        match eref {
                            ExprRef::Borrowed(v) => {
                                let args = jget(v, "args")?.as_array().ok_or("binary op missing args")?;
                                tasks.push(EvalTask::EvalStd(ExprRef::Borrowed(&args[1])));
                                tasks.push(EvalTask::EvalStd(ExprRef::Borrowed(&args[0])));
                            }
                            ExprRef::Owned(JsonValue::Object(mut m)) => {
                                let Some(JsonValue::Array(mut args)) = m.remove("args") else {
                                    return Err("binary op missing args".to_string());
                                };
                                let a1 = args.pop().ok_or("binary op args len < 2")?;
                                let a0 = args.pop().ok_or("binary op args len < 2")?;
                                tasks.push(EvalTask::EvalStd(ExprRef::Owned(a1)));
                                tasks.push(EvalTask::EvalStd(ExprRef::Owned(a0)));
                            }
                            _ => return Err("Expr must be object".to_string()),
                        }
                    }
                    "pow" => {
                        let exp = jget(eref.as_val(), "exp")?
                            .as_i64()
                            .ok_or("pow.exp must be int")? as i32;
                        tasks.push(EvalTask::StdPow(exp));
                        match eref {
                            ExprRef::Borrowed(v) => {
                                tasks.push(EvalTask::EvalStd(ExprRef::Borrowed(jget(v, "base")?)));
                            }
                            ExprRef::Owned(JsonValue::Object(mut m)) => {
                                let base = m.remove("base").ok_or("pow missing base")?;
                                tasks.push(EvalTask::EvalStd(ExprRef::Owned(base)));
                            }
                            _ => return Err("Expr must be object".to_string()),
                        }
                    }
                    "lim" => {
                        let var = jget(eref.as_val(), "var")?
                            .as_str()
                            .ok_or("lim missing var")?
                            .to_string();
                        tasks.push(EvalTask::StdLim(var));
                        match eref {
                            ExprRef::Borrowed(v) => {
                                tasks.push(EvalTask::EvalStd(ExprRef::Borrowed(jget(v, "body")?)));
                                tasks.push(EvalTask::EvalStd(ExprRef::Borrowed(jget(v, "target")?)));
                            }
                            ExprRef::Owned(JsonValue::Object(mut m)) => {
                                let body = m.remove("body").ok_or("lim missing body")?;
                                let target = m.remove("target").ok_or("lim missing target")?;
                                tasks.push(EvalTask::EvalStd(ExprRef::Owned(body)));
                                tasks.push(EvalTask::EvalStd(ExprRef::Owned(target)));
                            }
                            _ => return Err("Expr must be object".to_string()),
                        }
                    }
                    "subst" => {
                        budget.charge_expansion()?;
                        let v = eref.as_val();
                        let var = jget(v, "var")?.as_str().ok_or("subst missing var")?;
                        let expanded = subst_expr(jget(v, "body")?, var, jget(v, "repl")?)?;
                        validate_expr(&expanded, false)?;
                        tasks.push(EvalTask::EvalStd(ExprRef::Owned(expanded)));
                    }
                    "call" => {
                        budget.charge_expansion()?;
                        let v = eref.as_val();
                        let name = jget(v, "name")?.as_str().ok_or("call missing name")?;
                        let args = jget(v, "args")?.as_array().ok_or("call missing args")?;
                        let op_def = op_defs
                            .get(name)
                            .ok_or_else(|| format!("undeclared operator '{}'", name))?;
                        if op_def.kind == "MACRO_SCHEMA" {
                            if args.len() != op_def.params.len() {
                                return Err(format!(
                                    "operator '{}' expects {} args, got {}",
                                    name,
                                    op_def.params.len(),
                                    args.len()
                                ));
                            }
                            let body = op_def.body.as_ref().ok_or("MACRO_SCHEMA missing body")?;
                            let expanded = instantiate_holes(body, args)?;
                            validate_expr(&expanded, false)?;
                            tasks.push(EvalTask::EvalStd(ExprRef::Owned(expanded)));
                        } else if op_def.extension_kind() == Some("DUAL_RING_Q_EPS2") {
                            if args.len() != 2 {
                                return Err("DUAL_RING_Q_EPS2 call requires exactly 2 args".to_string());
                            }
                            let w_map = args[1]
                                .as_object()
                                .ok_or("DUAL_RING_Q_EPS2 arg[1] must be var Expr")?;
                            if w_map.get("op").and_then(|x| x.as_str()) != Some("var") {
                                return Err("DUAL_RING_Q_EPS2 arg[1] must be var Expr".to_string());
                            }
                            let w = w_map
                                .get("name")
                                .and_then(|x| x.as_str())
                                .ok_or("DUAL_RING_Q_EPS2 var missing name")?
                                .to_string();
                            tasks.push(EvalTask::ExtractDval);
                            match eref {
                                ExprRef::Borrowed(bv) => {
                                    let bargs = jget(bv, "args")?.as_array().ok_or("call missing args")?;
                                    tasks.push(EvalTask::EvalDual(ExprRef::Borrowed(&bargs[0]), w));
                                }
                                ExprRef::Owned(JsonValue::Object(mut m)) => {
                                    let Some(JsonValue::Array(mut oargs)) = m.remove("args") else {
                                        return Err("call missing args".to_string());
                                    };
                                    let arg0 = oargs.remove(0);
                                    tasks.push(EvalTask::EvalDual(ExprRef::Owned(arg0), w));
                                }
                                _ => return Err("Expr must be object".to_string()),
                            }
                        } else {
                            return Err(format!(
                                "operator '{}' with extension_kind {:?} cannot be evaluated as an Expr call",
                                name,
                                op_def.extension_kind()
                            ));
                        }
                    }
                    _ => return Err(format!("invalid Expr op '{}'", op)),
                }
            }
            EvalTask::EvalDual(eref, w) => {
                budget.charge_node()?;
                let op = eref
                    .as_val()
                    .as_object()
                    .and_then(|m| m.get("op"))
                    .and_then(|v| v.as_str())
                    .ok_or("Expr missing op")?;
                match op {
                    "const" => {
                        let r = parse_exact_rational(jget(eref.as_val(), "val")?)?;
                        vals.push(EvalVal::Dual(RatFunc::from_rat(r), RatFunc::zero()));
                    }
                    "var" => {
                        let name = jget(eref.as_val(), "name")?.as_str().ok_or("var missing name")?;
                        let dv = if name == w {
                            RatFunc::one()
                        } else {
                            RatFunc::zero()
                        };
                        vals.push(EvalVal::Dual(RatFunc::var(name), dv));
                    }
                    "add" | "sub" | "mul" | "div" => {
                        let op_static: &'static str = match op {
                            "add" => "add",
                            "sub" => "sub",
                            "mul" => "mul",
                            "div" => "div",
                            _ => unreachable!(),
                        };
                        tasks.push(EvalTask::DualBin(op_static));
                        match eref {
                            ExprRef::Borrowed(v) => {
                                let args = jget(v, "args")?.as_array().ok_or("binary op missing args")?;
                                tasks.push(EvalTask::EvalDual(
                                    ExprRef::Borrowed(&args[1]),
                                    w.clone(),
                                ));
                                tasks.push(EvalTask::EvalDual(ExprRef::Borrowed(&args[0]), w));
                            }
                            ExprRef::Owned(JsonValue::Object(mut m)) => {
                                let Some(JsonValue::Array(mut args)) = m.remove("args") else {
                                    return Err("binary op missing args".to_string());
                                };
                                let a1 = args.pop().ok_or("binary op args len < 2")?;
                                let a0 = args.pop().ok_or("binary op args len < 2")?;
                                tasks.push(EvalTask::EvalDual(ExprRef::Owned(a1), w.clone()));
                                tasks.push(EvalTask::EvalDual(ExprRef::Owned(a0), w));
                            }
                            _ => return Err("Expr must be object".to_string()),
                        }
                    }
                    "pow" => {
                        let k = jget(eref.as_val(), "exp")?
                            .as_i64()
                            .ok_or("pow.exp must be int")? as i32;
                        tasks.push(EvalTask::DualPow(k));
                        match eref {
                            ExprRef::Borrowed(v) => {
                                tasks.push(EvalTask::EvalDual(ExprRef::Borrowed(jget(v, "base")?), w));
                            }
                            ExprRef::Owned(JsonValue::Object(mut m)) => {
                                let base = m.remove("base").ok_or("pow missing base")?;
                                tasks.push(EvalTask::EvalDual(ExprRef::Owned(base), w));
                            }
                            _ => return Err("Expr must be object".to_string()),
                        }
                    }
                    "subst" => {
                        budget.charge_expansion()?;
                        let v = eref.as_val();
                        let var = jget(v, "var")?.as_str().ok_or("subst missing var")?;
                        let expanded = subst_expr(jget(v, "body")?, var, jget(v, "repl")?)?;
                        validate_expr(&expanded, false)?;
                        tasks.push(EvalTask::EvalDual(ExprRef::Owned(expanded), w));
                    }
                    "call" => {
                        budget.charge_expansion()?;
                        let v = eref.as_val();
                        let name = jget(v, "name")?.as_str().ok_or("call missing name")?;
                        let args = jget(v, "args")?.as_array().ok_or("call missing args")?;
                        let op_def = op_defs
                            .get(name)
                            .ok_or_else(|| format!("undeclared operator '{}'", name))?;
                        if op_def.kind != "MACRO_SCHEMA" {
                            return Err("dual ring call only supports MACRO_SCHEMA".to_string());
                        }
                        if args.len() != op_def.params.len() {
                            return Err("operator arity mismatch in dual ring".to_string());
                        }
                        let body = op_def.body.as_ref().ok_or("MACRO_SCHEMA missing body")?;
                        let expanded = instantiate_holes(body, args)?;
                        validate_expr(&expanded, false)?;
                        tasks.push(EvalTask::EvalDual(ExprRef::Owned(expanded), w));
                    }
                    _ => return Err(format!("op '{}' not supported inside DUAL_RING_Q_EPS2", op)),
                }
            }
        }
    }

    if vals.len() != 1 {
        return Err("eval_expr internal stack imbalance".to_string());
    }
    match vals.pop().unwrap() {
        EvalVal::Rat(rf) => Ok(rf),
        EvalVal::Dual(_, _) => Err("eval_expr unexpected dual result".to_string()),
    }
}

/// Strictly iterative collector for operator names referenced by `call` Expr nodes.
fn collect_called_ops_in_value(val: &JsonValue, out: &mut BTreeSet<String>) {
    let mut stack: Vec<&JsonValue> = vec![val];
    while let Some(cur) = stack.pop() {
        match cur {
            JsonValue::Object(m) => {
                if m.get("op").and_then(|v| v.as_str()) == Some("call") {
                    if let Some(name) = m.get("name").and_then(|v| v.as_str()) {
                        out.insert(name.to_string());
                    }
                }
                for v in m.values() {
                    stack.push(v);
                }
            }
            JsonValue::Array(a) => {
                for item in a {
                    stack.push(item);
                }
            }
            _ => {}
        }
    }
}

#[derive(Debug, Clone)]
pub struct KbVerificationResult {
    pub kb_sha256: String,
    pub total_mdl_cost: usize,
}

/// Complete Knowledge-Base verification per Spec Section 6.4, 6.5, and 6.6.
pub fn verify_knowledge_base(records: &[KnowledgeRecord]) -> Result<KbVerificationResult, String> {
    if records.len() > MAX_KOBJS {
        return Err(format!("record count exceeds MAX_KOBJS ({})", MAX_KOBJS));
    }

    let mut id_to_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut seen_op_ids: BTreeSet<String> = BTreeSet::new();
    for (idx, rec) in records.iter().enumerate() {
        if id_to_idx.insert(rec.record_id.clone(), idx).is_some() {
            return Err(format!("duplicate record_id '{}'", rec.record_id));
        }
        if let Some(ref od) = rec.operator_def {
            if !seen_op_ids.insert(od.op_id.clone()) {
                return Err(format!("duplicate op_id '{}'", od.op_id));
            }
        }
    }

    // Kahn FIFO topological sort on `uses` preserving input order.
    let n = records.len();
    let mut in_deg = vec![0usize; n];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, rec) in records.iter().enumerate() {
        in_deg[idx] = rec.uses.len();
        for u in &rec.uses {
            let u_idx = *id_to_idx
                .get(u)
                .ok_or_else(|| format!("record '{}' uses missing record '{}'", rec.record_id, u))?;
            dependents[u_idx].push(idx);
        }
    }

    let mut queue = VecDeque::new();
    for i in 0..n {
        if in_deg[i] == 0 {
            queue.push_back(i);
        }
    }
    let mut topo_order = Vec::with_capacity(n);
    while let Some(u) = queue.pop_front() {
        topo_order.push(u);
        for &child in &dependents[u] {
            in_deg[child] -= 1;
            if in_deg[child] == 0 {
                queue.push_back(child);
            }
        }
    }
    if topo_order.len() != n {
        return Err("cycle detected in KnowledgeRecord uses DAG".to_string());
    }

    let mut transitive_uses: Vec<BTreeSet<String>> = vec![BTreeSet::new(); n];
    let mut op_defs: BTreeMap<String, OperatorDef> = BTreeMap::new();
    let mut op_owner: BTreeMap<String, String> = BTreeMap::new();

    for &idx in &topo_order {
        let rec = &records[idx];
        let mut t_uses = BTreeSet::new();
        for u in &rec.uses {
            let u_idx = id_to_idx[u];
            t_uses.insert(u.clone());
            t_uses.extend(transitive_uses[u_idx].iter().cloned());
        }
        transitive_uses[idx] = t_uses;

        if rec.kind == "OPERATOR_DEF" {
            let od = rec
                .operator_def
                .as_ref()
                .ok_or("OPERATOR_DEF missing operator_def")?;
            // Check MACRO_SCHEMA closedness & strict non-self-recursive provenance BEFORE registering `od`.
            if let Some(ref b) = od.body {
                if !free_vars(b).is_empty() {
                    return Err(format!(
                        "MACRO_SCHEMA '{}' body must be closed (zero free variables)",
                        od.op_id
                    ));
                }
                let mut body_ops = BTreeSet::new();
                collect_called_ops_in_value(b, &mut body_ops);
                for op in &body_ops {
                    if op == &od.op_id {
                        return Err(format!(
                            "direct self-recursion forbidden in MACRO_SCHEMA '{}' body",
                            od.op_id
                        ));
                    }
                    let owner = op_owner.get(op).ok_or_else(|| {
                        format!(
                            "MACRO_SCHEMA '{}' body calls undeclared operator '{}'",
                            od.op_id, op
                        )
                    })?;
                    if !transitive_uses[idx].contains(owner) {
                        return Err(format!(
                            "MACRO_SCHEMA '{}' body calls operator '{}' owned by '{}' without transitive uses provenance",
                            od.op_id, op, owner
                        ));
                    }
                }
            }

            op_defs.insert(od.op_id.clone(), od.clone());
            op_owner.insert(od.op_id.clone(), rec.record_id.clone());

            if od.extension_kind() == Some("DUAL_RING_Q_EPS2") {
                let has_soundness = rec.steps.iter().any(|st| {
                    st.get("rule").and_then(|v| v.as_str()) == Some("DUAL_EXTENSION_SOUNDNESS")
                        && st.get("extension_op_id").and_then(|v| v.as_str())
                            == Some(od.op_id.as_str())
                });
                if !has_soundness {
                    return Err(format!(
                        "DUAL_RING_Q_EPS2 operator '{}' missing DUAL_EXTENSION_SOUNDNESS step",
                        od.op_id
                    ));
                }
            }
        } else if rec.operator_def.is_some() {
            return Err(format!(
                "non-OPERATOR_DEF record '{}' has operator_def",
                rec.record_id
            ));
        }

        // Strict transitive operator provenance for statement and steps.
        let mut referenced_ops = BTreeSet::new();
        collect_called_ops_in_value(&JsonValue::Object(rec.statement.clone()), &mut referenced_ops);
        for st in &rec.steps {
            collect_called_ops_in_value(&JsonValue::Object(st.clone()), &mut referenced_ops);
            for key in ["op_id", "extension_op_id", "reference_macro_op_id"] {
                if let Some(s) = st.get(key).and_then(|v| v.as_str()) {
                    referenced_ops.insert(s.to_string());
                }
            }
        }
        for op in &referenced_ops {
            let owner = op_owner.get(op).ok_or_else(|| {
                format!(
                    "record '{}' references undeclared operator '{}'",
                    rec.record_id, op
                )
            })?;
            if owner != &rec.record_id && !transitive_uses[idx].contains(owner) {
                return Err(format!(
                    "record '{}' uses operator '{}' owned by '{}' without transitive uses provenance",
                    rec.record_id, op, owner
                ));
            }
        }

        if matches!(
            rec.kind.as_str(),
            "LEMMA" | "THEOREM" | "SOLUTION" | "MEASUREMENT_DESIGN" | "IMPOSSIBILITY"
        ) && rec.steps.is_empty()
        {
            return Err(format!(
                "record '{}' of kind {} requires at least 1 proof step",
                rec.record_id, rec.kind
            ));
        }

        let mut direct_uses: BTreeMap<String, &KnowledgeRecord> = BTreeMap::new();
        for u in &rec.uses {
            direct_uses.insert(u.clone(), &records[id_to_idx[u]]);
        }

        for (step_i, st) in rec.steps.iter().enumerate() {
            verify_step(st, &op_defs, &direct_uses).map_err(|e| {
                format!(
                    "record '{}' step {} failed: {}",
                    rec.record_id, step_i, e
                )
            })?;
        }

        verify_record_conclusion_binding(rec, &op_defs)
            .map_err(|e| format!("record '{}' conclusion binding failed: {}", rec.record_id, e))?;
    }

    let ordered_dicts: Vec<JsonValue> = topo_order
        .iter()
        .map(|&i| records[i].to_dict())
        .collect();
    let kb_sha256 = sha256_canonical(&JsonValue::Array(ordered_dicts));
    let mut total_mdl_cost: usize = 0;
    for r in records {
        total_mdl_cost += r.mdl_cost()?;
    }

    Ok(KbVerificationResult {
        kb_sha256,
        total_mdl_cost,
    })
}

fn build_poly_test_exprs() -> (JsonValue, JsonValue, JsonValue) {
    let dx = expr_bin("sub", expr_var("x"), expr_var("x0"));
    let dx2 = expr_pow(dx.clone(), 2);
    let a = expr_bin(
        "add",
        expr_bin("add", expr_var("A0"), expr_bin("mul", expr_var("LA"), dx.clone())),
        expr_bin("mul", expr_var("RA"), dx2.clone()),
    );
    let b = expr_bin(
        "add",
        expr_bin("add", expr_var("B0"), expr_bin("mul", expr_var("LB"), dx)),
        expr_bin("mul", expr_var("RB"), dx2),
    );
    (a, b, expr_var("C0"))
}

struct Formal2JetSyms {
    x_sym: String,
    f_sym: String,
    v_x0: String,
    v_f0: String,
    v_lf: String,
    v_rf: String,
    rem_prefix: String,
    lim_prefix: String,
}

impl Formal2JetSyms {
    fn choose(body: &JsonValue, op_defs: &BTreeMap<String, OperatorDef>) -> Self {
        let mut used_vars = all_vars(body);
        let mut used_calls = BTreeSet::new();
        collect_called_ops_in_value(body, &mut used_calls);
        for (op_name, od) in op_defs {
            used_calls.insert(op_name.clone());
            if od.kind == "MACRO_SCHEMA" {
                if let Some(ref ob) = od.body {
                    used_vars.extend(all_vars(ob));
                    collect_called_ops_in_value(ob, &mut used_calls);
                }
            }
        }
        let mut k = 0usize;
        let pfx = loop {
            let cand = format!("__j{}_", k);
            let f_cand = format!("{}F", cand);
            if !used_calls.contains(&f_cand) && used_vars.iter().all(|v| !v.starts_with(&cand)) {
                break cand;
            }
            k += 1;
        };
        Self {
            x_sym: format!("{}x", pfx),
            f_sym: format!("{}F", pfx),
            v_x0: format!("{}x0", pfx),
            v_f0: format!("{}F0", pfx),
            v_lf: format!("{}LF", pfx),
            v_rf: format!("{}RF", pfx),
            rem_prefix: format!("{}rem_", pfx),
            lim_prefix: format!("{}lim_", pfx),
        }
    }

    fn is_jet_var(&self, v: &str) -> bool {
        v == self.v_f0
            || v == self.v_lf
            || v == self.v_rf
            || v.starts_with(&self.rem_prefix)
    }

    fn poly_has_jet_var(&self, p: &Poly) -> bool {
        p.terms
            .keys()
            .any(|m| m.iter().any(|(v, _)| self.is_jet_var(v)))
    }

    fn rf_has_jet_var(&self, rf: &RatFunc) -> bool {
        self.poly_has_jet_var(&rf.num) || self.poly_has_jet_var(&rf.den)
    }
}

struct Formal2JetResult {
    phi: RatFunc,
    v_x0: String,
    v_f0: String,
    v_lf: String,
    v_rf: String,
}

fn pick_fresh_lim_var(lim_prefix: &str, used: &BTreeSet<String>) -> String {
    let mut i = 0usize;
    loop {
        let cand = format!("{}u{}", lim_prefix, i);
        if !used.contains(&cand) {
            return cand;
        }
        i += 1;
    }
}

fn limit_lead_poly_2jet(
    g: &Poly,
    v: &str,
    target: &RatFunc,
    lim_prefix: &str,
) -> Result<Poly, String> {
    if g.is_zero() {
        return Err("zero polynomial in 2-jet limit guard".to_string());
    }
    if !g.contains_var(v) {
        return Ok(g.clone());
    }
    if target.vars().contains(v) {
        return Err(format!("2-jet limit target depends on bound variable '{}'", v));
    }
    let mut used = g.vars();
    used.extend(target.vars());
    used.insert(v.to_string());
    let u = pick_fresh_lim_var(lim_prefix, &used);
    let shift_target = target.add(&RatFunc::var(&u))?;
    let shifted = RatFunc::from_poly(g.clone()).subst_var(v, &shift_target)?;
    if shifted.num.is_zero() {
        return Err("2-jet limit guard numerator vanished identically".to_string());
    }
    let k = shifted.num.val_var(&u);
    let g_lead = shifted.num.div_by_var_pow(&u, k).eval_single_var_zero(&u);
    if g_lead.is_zero() {
        return Err("2-jet limit guard leading polynomial vanished".to_string());
    }
    Ok(g_lead)
}

fn eval_limit_2jet(
    rf: &RatFunc,
    v: &str,
    target: &RatFunc,
    syms: &Formal2JetSyms,
) -> Result<RatFunc, String> {
    if target.vars().contains(v) {
        return Err(format!("2-jet limit target depends on bound variable '{}'", v));
    }
    if syms.rf_has_jet_var(target) {
        return Err("2-jet limit target must be jet-free".to_string());
    }
    let den_lead = limit_lead_poly_2jet(&rf.den, v, target, &syms.lim_prefix)?;
    if syms.poly_has_jet_var(&den_lead) {
        return Err("2-jet limit denominator leading term depends on function jet".to_string());
    }

    let mut used = rf.vars();
    used.extend(target.vars());
    used.insert(v.to_string());
    let u = pick_fresh_lim_var(&syms.lim_prefix, &used);

    let shift_target = target.add(&RatFunc::var(&u))?;
    let shifted = rf.subst_var(v, &shift_target)?;
    if shifted.num.is_zero() {
        return Ok(RatFunc::zero());
    }
    let a = shifted.num.val_var(&u);
    let b = shifted.den.val_var(&u);
    if a < b {
        return Err("2-jet limit diverges (pole)".to_string());
    }
    let d0 = shifted.den.div_by_var_pow(&u, b).eval_single_var_zero(&u);
    if d0.is_zero() {
        return Err("2-jet limit denominator vanishes after cancellation".to_string());
    }
    if syms.poly_has_jet_var(&d0) {
        return Err("2-jet limit denominator depends on function jet".to_string());
    }
    if a > b {
        return Ok(RatFunc::zero());
    }
    let n0 = shifted.num.div_by_var_pow(&u, a).eval_single_var_zero(&u);
    RatFunc::new(n0, d0)
}

enum JetTask<'a> {
    Eval(ExprRef<'a>),
    Bin(&'static str),
    Pow(i32),
    FinishFormalF,
    AfterLimTarget(String),
    FinishLim(String),
}

/// Strictly iterative Formal 2-Jet Evaluator certifying universal 2-jet locality
/// of a 2-param `MACRO_SCHEMA` over all regular rational functions (Spec Section 6.5.2).
fn eval_formal_2jet_operator(
    op_def: &OperatorDef,
    op_defs: &BTreeMap<String, OperatorDef>,
) -> Result<Formal2JetResult, String> {
    if op_def.kind != "MACRO_SCHEMA" || op_def.params.len() != 2 {
        return Err("formal 2-jet evaluator requires a 2-param MACRO_SCHEMA".to_string());
    }
    let body = op_def
        .body
        .as_ref()
        .ok_or("MACRO_SCHEMA missing body")?;

    let syms = Formal2JetSyms::choose(body, op_defs);
    let formal_bindings = [
        expr_call(&syms.f_sym, vec![expr_var(&syms.x_sym)]),
        expr_var(&syms.x_sym),
    ];
    let root_expr = instantiate_holes(body, &formal_bindings)?;
    validate_expr(&root_expr, false)?;

    let mut budget = EvalBudget::new();
    let mut delta_scopes: Vec<Vec<RatFunc>> = vec![Vec::new()];
    let mut denom_guards: Vec<Vec<Poly>> = vec![Vec::new()];
    let mut forbid_formal_f: usize = 0;
    let mut rem_counter: usize = 0;

    let mut tasks: Vec<JetTask<'_>> = vec![JetTask::Eval(ExprRef::Borrowed(&root_expr))];
    let mut vals: Vec<RatFunc> = Vec::new();

    while let Some(task) = tasks.pop() {
        match task {
            JetTask::Bin(op) => {
                let rhs = vals.pop().ok_or("2-jet stack underflow")?;
                let lhs = vals.pop().ok_or("2-jet stack underflow")?;
                let res = match op {
                    "add" => lhs.add(&rhs)?,
                    "sub" => lhs.sub(&rhs)?,
                    "mul" => lhs.mul(&rhs)?,
                    "div" => {
                        if rhs.num.is_zero() {
                            return Err("division by zero in formal 2-jet evaluator".to_string());
                        }
                        if !rhs.num.is_const() {
                            denom_guards
                                .last_mut()
                                .ok_or("2-jet denom_guards scope underflow")?
                                .push(rhs.num.clone());
                        }
                        lhs.div(&rhs)?
                    }
                    _ => unreachable!(),
                };
                vals.push(res);
            }
            JetTask::Pow(exp) => {
                let base = vals.pop().ok_or("2-jet stack underflow")?;
                if exp < 0 {
                    if base.num.is_zero() {
                        return Err("zero raised to negative power in formal 2-jet evaluator".to_string());
                    }
                    if !base.num.is_const() {
                        denom_guards
                            .last_mut()
                            .ok_or("2-jet denom_guards scope underflow")?
                            .push(base.num.clone());
                    }
                }
                vals.push(base.pow_i32(exp)?);
            }
            JetTask::FinishFormalF => {
                if forbid_formal_f == 0 {
                    return Err("2-jet forbid_formal_f underflow".to_string());
                }
                forbid_formal_f -= 1;
                let arg_rf = vals.pop().ok_or("2-jet stack underflow")?;
                if syms.rf_has_jet_var(&arg_rf) {
                    return Err("formal function argument must be jet-free".to_string());
                }
                let delta = arg_rf.sub(&RatFunc::var(&syms.v_x0))?;
                delta_scopes
                    .last_mut()
                    .ok_or("2-jet delta_scopes underflow")?
                    .push(delta.clone());
                if delta.is_zero() {
                    vals.push(RatFunc::var(&syms.v_f0));
                } else {
                    if rem_counter >= MAX_2JET_SITES {
                        return Err(format!(
                            "formal 2-jet evaluation sites exceed MAX_2JET_SITES ({})",
                            MAX_2JET_SITES
                        ));
                    }
                    let rem_var = format!("{}{}", syms.rem_prefix, rem_counter);
                    rem_counter += 1;
                    let d2 = delta.mul(&delta)?;
                    let d3 = d2.mul(&delta)?;
                    let jet_val = RatFunc::var(&syms.v_f0)
                        .add(&RatFunc::var(&syms.v_lf).mul(&delta)?)?
                        .add(&RatFunc::var(&syms.v_rf).mul(&d2)?)?
                        .add(&RatFunc::var(&rem_var).mul(&d3)?)?;
                    vals.push(jet_val);
                }
            }
            JetTask::AfterLimTarget(v) => {
                if forbid_formal_f == 0 {
                    return Err("2-jet forbid_formal_f underflow".to_string());
                }
                forbid_formal_f -= 1;
                let target_rf = vals.last().ok_or("2-jet stack underflow")?;
                if syms.rf_has_jet_var(target_rf) {
                    return Err("2-jet limit target must be jet-free".to_string());
                }
                if target_rf.vars().contains(&v) {
                    return Err(format!("2-jet limit target depends on bound variable '{}'", v));
                }
                delta_scopes.push(Vec::new());
                denom_guards.push(Vec::new());
            }
            JetTask::FinishLim(v) => {
                let body_rf = vals.pop().ok_or("2-jet stack underflow")?;
                let target_rf = vals.pop().ok_or("2-jet stack underflow")?;
                let inner_deltas = delta_scopes
                    .pop()
                    .ok_or("2-jet delta_scopes underflow")?;
                let inner_guards = denom_guards
                    .pop()
                    .ok_or("2-jet denom_guards underflow")?;

                let lim_rf = eval_limit_2jet(&body_rf, &v, &target_rf, &syms)?;

                let parent_deltas = delta_scopes
                    .last_mut()
                    .ok_or("2-jet parent delta_scopes missing")?;
                for d in inner_deltas {
                    let mapped_d = eval_limit_2jet(&d, &v, &target_rf, &syms)?;
                    parent_deltas.push(mapped_d);
                }

                let parent_guards = denom_guards
                    .last_mut()
                    .ok_or("2-jet parent denom_guards missing")?;
                for g in inner_guards {
                    let mapped_g = limit_lead_poly_2jet(&g, &v, &target_rf, &syms.lim_prefix)?;
                    if !mapped_g.is_const() {
                        parent_guards.push(mapped_g);
                    }
                }

                vals.push(lim_rf);
            }
            JetTask::Eval(eref) => {
                budget.charge_node()?;
                let op = eref
                    .as_val()
                    .as_object()
                    .and_then(|m| m.get("op"))
                    .and_then(|v| v.as_str())
                    .ok_or("Expr missing op")?;
                match op {
                    "const" => {
                        let r = parse_exact_rational(jget(eref.as_val(), "val")?)?;
                        vals.push(RatFunc::from_rat(r));
                    }
                    "var" => {
                        let name = jget(eref.as_val(), "name")?.as_str().ok_or("var missing name")?;
                        if name == syms.x_sym {
                            vals.push(RatFunc::var(&syms.v_x0));
                        } else {
                            vals.push(RatFunc::var(name));
                        }
                    }
                    "add" | "sub" | "mul" | "div" => {
                        let op_static: &'static str = match op {
                            "add" => "add",
                            "sub" => "sub",
                            "mul" => "mul",
                            "div" => "div",
                            _ => unreachable!(),
                        };
                        tasks.push(JetTask::Bin(op_static));
                        match eref {
                            ExprRef::Borrowed(v) => {
                                let args = jget(v, "args")?.as_array().ok_or("binary op missing args")?;
                                tasks.push(JetTask::Eval(ExprRef::Borrowed(&args[1])));
                                tasks.push(JetTask::Eval(ExprRef::Borrowed(&args[0])));
                            }
                            ExprRef::Owned(JsonValue::Object(mut m)) => {
                                let Some(JsonValue::Array(mut args)) = m.remove("args") else {
                                    return Err("binary op missing args".to_string());
                                };
                                let a1 = args.pop().ok_or("binary op args len < 2")?;
                                let a0 = args.pop().ok_or("binary op args len < 2")?;
                                tasks.push(JetTask::Eval(ExprRef::Owned(a1)));
                                tasks.push(JetTask::Eval(ExprRef::Owned(a0)));
                            }
                            _ => return Err("Expr must be object".to_string()),
                        }
                    }
                    "pow" => {
                        let exp = jget(eref.as_val(), "exp")?
                            .as_i64()
                            .ok_or("pow.exp must be int")? as i32;
                        tasks.push(JetTask::Pow(exp));
                        match eref {
                            ExprRef::Borrowed(v) => {
                                tasks.push(JetTask::Eval(ExprRef::Borrowed(jget(v, "base")?)));
                            }
                            ExprRef::Owned(JsonValue::Object(mut m)) => {
                                let base = m.remove("base").ok_or("pow missing base")?;
                                tasks.push(JetTask::Eval(ExprRef::Owned(base)));
                            }
                            _ => return Err("Expr must be object".to_string()),
                        }
                    }
                    "subst" => {
                        budget.charge_expansion()?;
                        let v = eref.as_val();
                        let var = jget(v, "var")?.as_str().ok_or("subst missing var")?;
                        let expanded = subst_expr(jget(v, "body")?, var, jget(v, "repl")?)?;
                        validate_expr(&expanded, false)?;
                        tasks.push(JetTask::Eval(ExprRef::Owned(expanded)));
                    }
                    "lim" => {
                        let var = jget(eref.as_val(), "var")?
                            .as_str()
                            .ok_or("lim missing var")?
                            .to_string();
                        tasks.push(JetTask::FinishLim(var.clone()));
                        match eref {
                            ExprRef::Borrowed(v) => {
                                tasks.push(JetTask::Eval(ExprRef::Borrowed(jget(v, "body")?)));
                                tasks.push(JetTask::AfterLimTarget(var));
                                tasks.push(JetTask::Eval(ExprRef::Borrowed(jget(v, "target")?)));
                            }
                            ExprRef::Owned(JsonValue::Object(mut m)) => {
                                let body = m.remove("body").ok_or("lim missing body")?;
                                let target = m.remove("target").ok_or("lim missing target")?;
                                tasks.push(JetTask::Eval(ExprRef::Owned(body)));
                                tasks.push(JetTask::AfterLimTarget(var));
                                tasks.push(JetTask::Eval(ExprRef::Owned(target)));
                            }
                            _ => return Err("Expr must be object".to_string()),
                        }
                        forbid_formal_f += 1;
                    }
                    "call" => {
                        let name = jget(eref.as_val(), "name")?
                            .as_str()
                            .ok_or("call missing name")?;
                        if name == syms.f_sym {
                            if forbid_formal_f != 0 {
                                return Err(
                                    "nested formal function call or formal function inside limit target is forbidden"
                                        .to_string(),
                                );
                            }
                            let args_len = jget(eref.as_val(), "args")?
                                .as_array()
                                .ok_or("call missing args")?
                                .len();
                            if args_len != 1 {
                                return Err("formal function call requires exactly 1 argument".to_string());
                            }
                            tasks.push(JetTask::FinishFormalF);
                            match eref {
                                ExprRef::Borrowed(v) => {
                                    let args = jget(v, "args")?.as_array().ok_or("call missing args")?;
                                    tasks.push(JetTask::Eval(ExprRef::Borrowed(&args[0])));
                                }
                                ExprRef::Owned(JsonValue::Object(mut m)) => {
                                    let Some(JsonValue::Array(mut args)) = m.remove("args") else {
                                        return Err("call missing args".to_string());
                                    };
                                    let arg0 = args.remove(0);
                                    tasks.push(JetTask::Eval(ExprRef::Owned(arg0)));
                                }
                                _ => return Err("Expr must be object".to_string()),
                            }
                            forbid_formal_f += 1;
                        } else {
                            budget.charge_expansion()?;
                            let args = jget(eref.as_val(), "args")?
                                .as_array()
                                .ok_or("call missing args")?;
                            let od = op_defs
                                .get(name)
                                .ok_or_else(|| format!("undeclared operator '{}'", name))?;
                            if od.kind != "MACRO_SCHEMA" {
                                return Err(format!(
                                    "formal 2-jet evaluator forbids ALGEBRA_EXTENSION call '{}'",
                                    name
                                ));
                            }
                            if args.len() != od.params.len() {
                                return Err(format!(
                                    "operator '{}' expects {} args, got {}",
                                    name,
                                    od.params.len(),
                                    args.len()
                                ));
                            }
                            let ob = od.body.as_ref().ok_or("MACRO_SCHEMA missing body")?;
                            let expanded = instantiate_holes(ob, args)?;
                            validate_expr(&expanded, false)?;
                            tasks.push(JetTask::Eval(ExprRef::Owned(expanded)));
                        }
                    }
                    _ => return Err(format!("invalid Expr op '{}'", op)),
                }
            }
        }
    }

    if vals.len() != 1
        || delta_scopes.len() != 1
        || denom_guards.len() != 1
        || forbid_formal_f != 0
    {
        return Err("formal 2-jet evaluator internal stack imbalance".to_string());
    }

    // Top-level finality checks (Spec Section 6.5.2):
    // 1. Infinitesimal locality: every top-level shift delta MUST equal 0.
    for d in &delta_scopes[0] {
        if !d.is_zero() {
            return Err(
                "formal 2-jet operator evaluates function at non-local offset (delta != 0)"
                    .to_string(),
            );
        }
    }
    // 2. Every top-level denominator guard MUST be jet-free.
    for g in &denom_guards[0] {
        if syms.poly_has_jet_var(g) {
            return Err(
                "formal 2-jet operator denominator guard depends on function jet".to_string(),
            );
        }
    }
    // 3. Resulting phi MUST have zero remainder vars, vars subset of {v_x0, v_f0, v_lf, v_rf},
    //    and jet-free denominator.
    let phi = vals
        .pop()
        .ok_or("formal 2-jet evaluator internal stack imbalance")?;
    for v in phi.vars() {
        if v.starts_with(&syms.rem_prefix) {
            return Err(format!(
                "formal 2-jet result depends on cubic remainder variable '{}'",
                v
            ));
        }
        if v != syms.v_x0 && v != syms.v_f0 && v != syms.v_lf && v != syms.v_rf {
            return Err(format!(
                "formal 2-jet result contains unexpected free variable '{}'",
                v
            ));
        }
    }
    if syms.poly_has_jet_var(&phi.den) {
        return Err("formal 2-jet result denominator depends on function jet".to_string());
    }

    Ok(Formal2JetResult {
        phi,
        v_x0: syms.v_x0,
        v_f0: syms.v_f0,
        v_lf: syms.v_lf,
        v_rf: syms.v_rf,
    })
}

fn subst_2jet(
    jet: &Formal2JetResult,
    f0_rf: RatFunc,
    lf_rf: RatFunc,
    rf_rf: RatFunc,
) -> Result<RatFunc, String> {
    let mut subs = BTreeMap::new();
    subs.insert(jet.v_x0.clone(), RatFunc::var("x0"));
    subs.insert(jet.v_f0.clone(), f0_rf);
    subs.insert(jet.v_lf.clone(), lf_rf);
    subs.insert(jet.v_rf.clone(), rf_rf);
    jet.phi.subst_multi(&subs)
}

fn verify_step(
    step: &BTreeMap<String, JsonValue>,
    op_defs: &BTreeMap<String, OperatorDef>,
    direct_uses: &BTreeMap<String, &KnowledgeRecord>,
) -> Result<(), String> {
    let rule = step
        .get("rule")
        .and_then(|v| v.as_str())
        .ok_or("step missing string 'rule'")?;
    match rule {
        "POLY_EQ" | "LIMIT_EVAL" => {
            check_exact_keys(step, &["rule", "lhs", "rhs"])?;
            let lhs = eval_expr_exact(&step["lhs"], op_defs)?;
            let rhs = eval_expr_exact(&step["rhs"], op_defs)?;
            if !lhs.eq_exact(&rhs)? {
                return Err(format!("{} identity mismatch", rule));
            }
            Ok(())
        }
        "AFFINE_LAW_PROOF" => verify_affine_law_proof(step, op_defs),
        "INDUCTION_POWER_PROOF" => verify_induction_power_proof(step, op_defs, direct_uses),
        "APPLY_LEMMA" => verify_apply_lemma(step, op_defs, direct_uses),
        "LOCAL_EXTREMUM_CERT" => verify_local_extremum_cert(step),
        "GLOBAL_SOS_CERT" => verify_global_sos_cert(step),
        "TWO_WORLDS_SPLIT" => verify_two_worlds_split(step, op_defs),
        "MEASUREMENT_OPTIMALITY_CERT" => verify_measurement_optimality_cert(step),
        "INEXPRESSIBILITY_CERT" => verify_inexpressibility_cert(step),
        "DUAL_EXTENSION_SOUNDNESS" => verify_dual_extension_soundness(step, op_defs),
        "TENSOR_NON_DEGEN_BRIDGE" => verify_tensor_non_degen_bridge(step),
        "FINITE_HITTING_SET_CERT" => verify_finite_hitting_set_cert(step),
        _ => Err(format!("unknown step rule '{}'", rule)),
    }
}

fn verify_affine_law_proof(
    step: &BTreeMap<String, JsonValue>,
    op_defs: &BTreeMap<String, OperatorDef>,
) -> Result<(), String> {
    check_exact_keys(step, &["rule", "op_id", "law_kind", "claimed_rhs"])?;
    let op_id = step["op_id"].as_str().ok_or("op_id must be string")?;
    let law_kind = step["law_kind"].as_str().ok_or("law_kind must be string")?;
    let op_def = op_defs
        .get(op_id)
        .ok_or_else(|| format!("unknown op_id '{}'", op_id))?;
    if op_def.kind != "MACRO_SCHEMA" || op_def.params.len() != 2 {
        return Err("AFFINE_LAW_PROOF requires a 2-param MACRO_SCHEMA".to_string());
    }

    let rf_x0 = match law_kind {
        "const" => {
            let target_call = expr_call(op_id, vec![expr_var("C0"), expr_var("x")]);
            eval_expr_exact(&target_call, op_defs)?.subst_var("x", &RatFunc::var("x0"))?
        }
        "id" => {
            let target_call = expr_call(op_id, vec![expr_var("x"), expr_var("x")]);
            eval_expr_exact(&target_call, op_defs)?.subst_var("x", &RatFunc::var("x0"))?
        }
        "local_linear_approx" | "add" | "sub" | "scale" | "mul" | "div" | "chain" => {
            let jet = eval_formal_2jet_operator(op_def, op_defs)?;
            let a0 = RatFunc::var("A0");
            let la = RatFunc::var("LA");
            let ra = RatFunc::var("RA");
            let b0 = RatFunc::var("B0");
            let lb = RatFunc::var("LB");
            let rb = RatFunc::var("RB");
            let (f0_rf, lf_rf, rf_rf) = match law_kind {
                "local_linear_approx" => (a0, la, ra),
                "add" => (a0.add(&b0)?, la.add(&lb)?, ra.add(&rb)?),
                "sub" => (a0.sub(&b0)?, la.sub(&lb)?, ra.sub(&rb)?),
                "scale" => {
                    let c0 = RatFunc::var("C0");
                    (c0.mul(&a0)?, c0.mul(&la)?, c0.mul(&ra)?)
                }
                "mul" => {
                    let f0 = a0.mul(&b0)?;
                    let lf = la.mul(&b0)?.add(&a0.mul(&lb)?)?;
                    let rf = ra
                        .mul(&b0)?
                        .add(&la.mul(&lb)?)?
                        .add(&a0.mul(&rb)?)?;
                    (f0, lf, rf)
                }
                "div" => {
                    let b0_2 = b0.pow_i32(2)?;
                    let b0_3 = b0.pow_i32(3)?;
                    let lb_2 = lb.pow_i32(2)?;
                    let f0 = a0.div(&b0)?;
                    let lf = la.mul(&b0)?.sub(&a0.mul(&lb)?)?.div(&b0_2)?;
                    let rf = ra
                        .mul(&b0_2)?
                        .sub(&la.mul(&lb)?.mul(&b0)?)?
                        .sub(&a0.mul(&rb)?.mul(&b0)?)?
                        .add(&a0.mul(&lb_2)?)?
                        .div(&b0_3)?;
                    (f0, lf, rf)
                }
                "chain" => {
                    let f0 = RatFunc::var("F0");
                    let lf_var = RatFunc::var("LF");
                    let rf_var = RatFunc::var("RF");
                    let lg = RatFunc::var("LG");
                    let rg = RatFunc::var("RG");
                    let lf = lf_var.mul(&lg)?;
                    let rf = lf_var
                        .mul(&rg)?
                        .add(&rf_var.mul(&lg.pow_i32(2)?)?)?;
                    (f0, lf, rf)
                }
                _ => unreachable!(),
            };
            subst_2jet(&jet, f0_rf, lf_rf, rf_rf)?
        }
        _ => return Err(format!("unknown law_kind '{}'", law_kind)),
    };

    let claimed = eval_expr_exact(&step["claimed_rhs"], op_defs)?;
    if !rf_x0.eq_exact(&claimed)? {
        return Err("AFFINE_LAW_PROOF claimed_rhs mismatch".to_string());
    }
    Ok(())
}

fn verify_induction_power_proof(
    step: &BTreeMap<String, JsonValue>,
    op_defs: &BTreeMap<String, OperatorDef>,
    direct_uses: &BTreeMap<String, &KnowledgeRecord>,
) -> Result<(), String> {
    check_exact_keys(
        step,
        &[
            "rule",
            "op_id",
            "product_lemma_id",
            "base_rhs",
            "step_lhs",
            "step_rhs",
        ],
    )?;
    let op_id = step["op_id"].as_str().ok_or("op_id must be string")?;
    let prod_id = step["product_lemma_id"]
        .as_str()
        .ok_or("product_lemma_id must be string")?;
    let prod_rec = direct_uses
        .get(prod_id)
        .ok_or_else(|| format!("product_lemma_id '{}' not in direct uses", prod_id))?;
    if !matches!(prod_rec.kind.as_str(), "LEMMA" | "THEOREM") {
        return Err(format!(
            "product_lemma_id '{}' must have kind LEMMA or THEOREM, got {}",
            prod_id, prod_rec.kind
        ));
    }
    if prod_rec.statement.get("law_kind").and_then(|v| v.as_str()) != Some("mul") {
        return Err("product lemma must have statement.law_kind == 'mul'".to_string());
    }
    if prod_rec.statement.get("op_id").and_then(|v| v.as_str()) != Some(op_id) {
        return Err("product lemma statement.op_id mismatch".to_string());
    }
    let prod_rhs = prod_rec
        .statement
        .get("rhs")
        .ok_or("product lemma missing statement.rhs")?;
    let prod_rf = eval_expr_exact(prod_rhs, op_defs)?;
    let expected_prod = RatFunc::var("LA")
        .mul(&RatFunc::var("B0"))?
        .add(&RatFunc::var("A0").mul(&RatFunc::var("LB"))?)?;
    if !prod_rf.eq_exact(&expected_prod)? {
        return Err("product lemma rhs does not equal LA*B0 + A0*LB".to_string());
    }

    let mut has_verified_mul_step = false;
    for pst in &prod_rec.steps {
        if pst.get("rule").and_then(|v| v.as_str()) == Some("AFFINE_LAW_PROOF")
            && pst.get("op_id").and_then(|v| v.as_str()) == Some(op_id)
            && pst.get("law_kind").and_then(|v| v.as_str()) == Some("mul")
        {
            if let Some(crhs) = pst.get("claimed_rhs") {
                if eval_expr_exact(crhs, op_defs)?.eq_exact(&expected_prod)? {
                    has_verified_mul_step = true;
                    break;
                }
            }
        }
    }
    if !has_verified_mul_step {
        return Err(
            "product lemma must contain verified AFFINE_LAW_PROOF(mul) step matching LA*B0 + A0*LB"
                .to_string(),
        );
    }

    let op_def = op_defs
        .get(op_id)
        .ok_or_else(|| format!("unknown op_id '{}'", op_id))?;
    let jet = eval_formal_2jet_operator(op_def, op_defs)?;
    let base_val = subst_2jet(
        &jet,
        RatFunc::var("A0"),
        RatFunc::var("LA"),
        RatFunc::var("RA"),
    )?;
    let base_rhs = eval_expr_exact(&step["base_rhs"], op_defs)?;
    let la = RatFunc::var("LA");
    if !base_val.eq_exact(&base_rhs)? || !base_rhs.eq_exact(&la)? {
        return Err("INDUCTION_POWER_PROOF base case mismatch".to_string());
    }

    let step_lhs = eval_expr_exact(&step["step_lhs"], op_defs)?;
    let step_rhs = eval_expr_exact(&step["step_rhs"], op_defs)?;
    let expected_step_lhs = RatFunc::var("LA")
        .mul(&RatFunc::var("Ak"))?
        .add(
            &RatFunc::var("A0")
                .mul(&RatFunc::var("k"))?
                .mul(&RatFunc::var("Akm1"))?
                .mul(&RatFunc::var("LA"))?,
        )?;
    let expected_step_rhs = RatFunc::var("k")
        .add(&RatFunc::one())?
        .mul(&RatFunc::var("Ak"))?
        .mul(&RatFunc::var("LA"))?;
    if !step_lhs.eq_exact(&expected_step_lhs)? {
        return Err("INDUCTION_POWER_PROOF step_lhs mismatch".to_string());
    }
    if !step_rhs.eq_exact(&expected_step_rhs)? {
        return Err("INDUCTION_POWER_PROOF step_rhs mismatch".to_string());
    }
    let ak_repl = RatFunc::var("A0").mul(&RatFunc::var("Akm1"))?;
    let lhs_sub = step_lhs.subst_var("Ak", &ak_repl)?;
    let rhs_sub = step_rhs.subst_var("Ak", &ak_repl)?;
    if !lhs_sub.eq_exact(&rhs_sub)? {
        return Err("INDUCTION_POWER_PROOF step_lhs != step_rhs after Ak := A0*Akm1".to_string());
    }
    Ok(())
}

fn verify_apply_lemma(
    step: &BTreeMap<String, JsonValue>,
    op_defs: &BTreeMap<String, OperatorDef>,
    direct_uses: &BTreeMap<String, &KnowledgeRecord>,
) -> Result<(), String> {
    check_exact_keys(
        step,
        &["rule", "lemma_id", "substitutions", "derived_lhs", "derived_rhs"],
    )?;
    let lemma_id = step["lemma_id"].as_str().ok_or("lemma_id must be string")?;
    let lemma = direct_uses
        .get(lemma_id)
        .ok_or_else(|| format!("lemma_id '{}' not in direct uses", lemma_id))?;
    if !matches!(lemma.kind.as_str(), "AXIOM" | "LEMMA" | "THEOREM") {
        return Err("APPLY_LEMMA target must be AXIOM, LEMMA, or THEOREM".to_string());
    }
    let mut sub_lhs = lemma
        .statement
        .get("lhs")
        .ok_or("lemma missing statement.lhs")?
        .clone();
    let mut sub_rhs = lemma
        .statement
        .get("rhs")
        .ok_or("lemma missing statement.rhs")?
        .clone();
    validate_expr(&sub_lhs, false)?;
    validate_expr(&sub_rhs, false)?;

    let subs = step["substitutions"]
        .as_object()
        .ok_or("substitutions must be JSON object")?;
    // BTreeMap iterates in strict sorted Unicode code point order (canonical JSON order).
    for (k, v) in subs {
        if !is_valid_var(k) {
            return Err(format!("invalid substitution variable '{}'", k));
        }
        validate_expr(v, false)?;
        sub_lhs = subst_expr(&sub_lhs, k, v)?;
        sub_rhs = subst_expr(&sub_rhs, k, v)?;
        validate_expr(&sub_lhs, false)?;
        validate_expr(&sub_rhs, false)?;
    }

    let lhs_rf = eval_expr_exact(&sub_lhs, op_defs)?;
    let rhs_rf = eval_expr_exact(&sub_rhs, op_defs)?;
    let der_lhs = eval_expr_exact(&step["derived_lhs"], op_defs)?;
    let der_rhs = eval_expr_exact(&step["derived_rhs"], op_defs)?;
    if !lhs_rf.eq_exact(&der_lhs)? || !rhs_rf.eq_exact(&der_rhs)? {
        return Err("APPLY_LEMMA derived_lhs/derived_rhs mismatch".to_string());
    }
    Ok(())
}

fn check_rel_rat(lhs: &BigRat, rel: &str, rhs: &BigRat) -> Result<bool, String> {
    match rel {
        "eq" => Ok(lhs == rhs),
        "ne" => Ok(lhs != rhs),
        "gt" => Ok(lhs > rhs),
        "ge" => Ok(lhs >= rhs),
        "lt" => Ok(lhs < rhs),
        "le" => Ok(lhs <= rhs),
        _ => Err(format!("invalid relation '{}'", rel)),
    }
}

fn negate_rel(rel: &str) -> Result<&'static str, String> {
    match rel {
        "eq" => Ok("ne"),
        "ne" => Ok("eq"),
        "gt" => Ok("le"),
        "le" => Ok("gt"),
        "ge" => Ok("lt"),
        "lt" => Ok("ge"),
        _ => Err(format!("invalid relation '{}'", rel)),
    }
}

fn parse_domain_constraints(val: &JsonValue) -> Result<Vec<(String, BigRat)>, String> {
    let arr = val
        .as_array()
        .ok_or("domain_constraints must be array")?;
    if arr.len() > MAX_DOMAIN_CONSTRAINTS {
        return Err(format!(
            "domain_constraints exceeds cap ({})",
            MAX_DOMAIN_CONSTRAINTS
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let cm = item
            .as_object()
            .ok_or("domain constraint must be object")?;
        check_exact_keys(cm, &["rel", "bound"])?;
        let rel = cm["rel"].as_str().ok_or("rel must be string")?;
        if !matches!(rel, "gt" | "ge" | "lt" | "le" | "ne") {
            return Err(format!("invalid domain constraint rel '{}'", rel));
        }
        let bound = parse_exact_rational(&cm["bound"])?;
        out.push((rel.to_string(), bound));
    }
    Ok(out)
}

fn verify_local_extremum_cert(step: &BTreeMap<String, JsonValue>) -> Result<(), String> {
    check_req_opt_keys(
        step,
        &[
            "rule",
            "objective",
            "var",
            "x_star",
            "opt_kind",
            "opt_value",
            "even_order_k",
            "q_witness",
        ],
        &["domain_constraints"],
    )?;
    let var = step["var"].as_str().ok_or("var must be string")?;
    if !is_valid_var(var) {
        return Err("invalid var".to_string());
    }
    let opt_kind = step["opt_kind"].as_str().ok_or("opt_kind must be string")?;
    let sign = match opt_kind {
        "min" => BigRat::one(),
        "max" => BigRat::from_i64(-1),
        _ => return Err("opt_kind must be 'min' or 'max'".to_string()),
    };
    let even_order_k = step["even_order_k"]
        .as_i64()
        .ok_or("even_order_k must be int")?;
    if !(1..=8).contains(&even_order_k) {
        return Err("even_order_k must be in 1..8".to_string());
    }
    let x_star = parse_exact_rational(&step["x_star"])?;
    let opt_value = parse_exact_rational(&step["opt_value"])?;

    if let Some(dc_val) = step.get("domain_constraints") {
        let constraints = parse_domain_constraints(dc_val)?;
        for (rel, bound) in &constraints {
            if !check_rel_rat(&x_star, rel, bound)? {
                return Err("x_star violates domain constraint".to_string());
            }
        }
    }

    let empty_ops = BTreeMap::new();
    let obj_rf = eval_expr_exact(&step["objective"], &empty_ops)?;
    for v in obj_rf.vars() {
        if v != var {
            return Err(format!("objective not univariate in '{}', found '{}'", var, v));
        }
    }
    let mut pt = BTreeMap::new();
    pt.insert(var.to_string(), x_star.clone());
    let val_at_star = obj_rf.eval_point(&pt)?;
    if val_at_star != opt_value {
        return Err("objective(x_star) != opt_value".to_string());
    }

    let h_var = if var == "__ext_h" { "__ext_h2" } else { "__ext_h" };
    let shift = RatFunc::from_rat(x_star).add(&RatFunc::var(h_var))?;
    let diff = obj_rf
        .subst_var(var, &shift)?
        .sub(&RatFunc::from_rat(opt_value))?;

    // Evaluate q_witness with op_defs={} and check vars <= {"h"} BEFORE renaming "h" -> h_var.
    validate_expr(&step["q_witness"], false)?;
    let q_orig = eval_expr_exact(&step["q_witness"], &empty_ops)?;
    for v in q_orig.vars() {
        if v != "h" {
            return Err(format!("q_witness not univariate in 'h', found '{}'", v));
        }
    }
    let q_rf = q_orig.subst_var("h", &RatFunc::var(h_var))?;
    let mut zero_pt = BTreeMap::new();
    zero_pt.insert(h_var.to_string(), BigRat::zero());
    let q0 = q_rf.eval_point(&zero_pt)?;
    if !q0.is_positive() {
        return Err("q_witness(0) must be strictly positive".to_string());
    }

    let rhs = RatFunc::from_rat(sign)
        .mul(&RatFunc::var(h_var).pow_i32((2 * even_order_k) as i32)?)?
        .mul(&q_rf)?;
    if !diff.eq_exact(&rhs)? {
        return Err("LOCAL_EXTREMUM_CERT factorization mismatch".to_string());
    }
    Ok(())
}

fn verify_global_sos_cert(step: &BTreeMap<String, JsonValue>) -> Result<(), String> {
    check_exact_keys(
        step,
        &[
            "rule",
            "objective",
            "var",
            "x_star",
            "opt_kind",
            "opt_value",
            "sos_terms",
        ],
    )?;
    let var = step["var"].as_str().ok_or("var must be string")?;
    if !is_valid_var(var) {
        return Err("invalid var".to_string());
    }
    let opt_kind = step["opt_kind"].as_str().ok_or("opt_kind must be string")?;
    let sign = match opt_kind {
        "min" => BigRat::one(),
        "max" => BigRat::from_i64(-1),
        _ => return Err("opt_kind must be 'min' or 'max'".to_string()),
    };
    let x_star = parse_exact_rational(&step["x_star"])?;
    let opt_value = parse_exact_rational(&step["opt_value"])?;

    let empty_ops = BTreeMap::new();
    let obj_rf = eval_expr_exact(&step["objective"], &empty_ops)?;
    for v in obj_rf.vars() {
        if v != var {
            return Err(format!("objective not univariate in '{}'", var));
        }
    }
    let mut pt = BTreeMap::new();
    pt.insert(var.to_string(), x_star);
    if obj_rf.eval_point(&pt)? != opt_value {
        return Err("objective(x_star) != opt_value".to_string());
    }

    let sos_arr = step["sos_terms"]
        .as_array()
        .ok_or("sos_terms must be array")?;
    if sos_arr.is_empty() || sos_arr.len() > MAX_SOS_TERMS {
        return Err(format!("sos_terms length must be in 1..{}", MAX_SOS_TERMS));
    }
    let mut sos_sum = RatFunc::zero();
    for term in sos_arr {
        let tm = term.as_object().ok_or("sos term must be object")?;
        check_exact_keys(tm, &["coeff", "poly"])?;
        let coeff = parse_exact_rational(&tm["coeff"])?;
        if !coeff.is_positive() {
            return Err("sos term coeff must be > 0".to_string());
        }
        let p_rf = eval_expr_exact(&tm["poly"], &empty_ops)?;
        for v in p_rf.vars() {
            if v != var {
                return Err(format!("sos poly not univariate in '{}'", var));
            }
        }
        let sq = p_rf.mul(&p_rf)?;
        sos_sum = sos_sum.add(&RatFunc::from_rat(coeff).mul(&sq)?)?;
    }

    let lhs = RatFunc::from_rat(sign).mul(&obj_rf.sub(&RatFunc::from_rat(opt_value))?)?;
    if !lhs.eq_exact(&sos_sum)? {
        return Err("GLOBAL_SOS_CERT sum-of-squares identity mismatch".to_string());
    }
    Ok(())
}

fn parse_world(val: &JsonValue) -> Result<BTreeMap<String, BigRat>, String> {
    let map = val.as_object().ok_or("world must be JSON object")?;
    if map.is_empty() || map.len() > MAX_WORLD_VARS {
        return Err(format!("world variable count must be in 1..{}", MAX_WORLD_VARS));
    }
    let mut out = BTreeMap::new();
    for (k, v) in map {
        if !is_valid_var(k) {
            return Err(format!("invalid world variable '{}'", k));
        }
        out.insert(k.clone(), parse_exact_rational(v)?);
    }
    Ok(out)
}

struct ConjunctionClause {
    lhs: RatFunc,
    rel: String,
    rhs: RatFunc,
}

fn parse_conjunction(
    val: &JsonValue,
    allowed_vars: &BTreeSet<String>,
    op_defs: &BTreeMap<String, OperatorDef>,
) -> Result<Vec<ConjunctionClause>, String> {
    let map = val.as_object().ok_or("predicate must be JSON object")?;
    check_exact_keys(map, &["predicate", "clauses"])?;
    if map["predicate"].as_str() != Some("CONJUNCTION") {
        return Err("predicate must be 'CONJUNCTION'".to_string());
    }
    let clauses_arr = map["clauses"]
        .as_array()
        .ok_or("clauses must be array")?;
    if clauses_arr.is_empty() || clauses_arr.len() > MAX_CONJUNCTION_CLAUSES {
        return Err("CONJUNCTION clauses count must be in 1..16".to_string());
    }
    let mut out = Vec::with_capacity(clauses_arr.len());
    for c in clauses_arr {
        let cm = c.as_object().ok_or("clause must be object")?;
        check_exact_keys(cm, &["lhs", "rel", "rhs"])?;
        let rel = cm["rel"].as_str().ok_or("clause.rel must be string")?;
        if !matches!(rel, "eq" | "ne" | "gt" | "ge" | "lt" | "le") {
            return Err(format!("invalid clause rel '{}'", rel));
        }
        let lhs = eval_expr_exact(&cm["lhs"], op_defs)?;
        let rhs = eval_expr_exact(&cm["rhs"], op_defs)?;
        for v in lhs.vars().union(&rhs.vars()) {
            if !allowed_vars.contains(v) {
                return Err(format!("clause variable '{}' not in allowed set", v));
            }
        }
        out.push(ConjunctionClause {
            lhs,
            rel: rel.to_string(),
            rhs,
        });
    }
    Ok(out)
}

fn verify_two_worlds_split(
    step: &BTreeMap<String, JsonValue>,
    op_defs: &BTreeMap<String, OperatorDef>,
) -> Result<(), String> {
    check_exact_keys(
        step,
        &[
            "rule",
            "world_1",
            "world_2",
            "catalog_probes",
            "target_probe",
            "expected_w1",
            "expected_w2",
        ],
    )?;
    let w1 = parse_world(&step["world_1"])?;
    let w2 = parse_world(&step["world_2"])?;
    let keys1: BTreeSet<String> = w1.keys().cloned().collect();
    let keys2: BTreeSet<String> = w2.keys().cloned().collect();
    if keys1 != keys2 {
        return Err("world_1 and world_2 must have identical variable keys".to_string());
    }

    let probes = step["catalog_probes"]
        .as_array()
        .ok_or("catalog_probes must be array")?;
    if probes.is_empty() || probes.len() > MAX_CATALOG_PROBES {
        return Err(format!(
            "catalog_probes count must be in 1..{}",
            MAX_CATALOG_PROBES
        ));
    }
    for p in probes {
        let rf = eval_expr_exact(p, op_defs)?;
        let v1 = rf.eval_point(&w1)?;
        let v2 = rf.eval_point(&w2)?;
        if v1 != v2 {
            return Err("catalog probe disagrees between world_1 and world_2".to_string());
        }
    }

    let target = step["target_probe"]
        .as_object()
        .ok_or("target_probe must be object")?;
    if target.contains_key("predicate") {
        let clauses = parse_conjunction(&step["target_probe"], &keys1, op_defs)?;
        let mut b1 = true;
        let mut b2 = true;
        // Evaluate ALL clauses on BOTH worlds (no short-circuiting).
        for cl in &clauses {
            let l1 = cl.lhs.eval_point(&w1)?;
            let r1 = cl.rhs.eval_point(&w1)?;
            if !check_rel_rat(&l1, &cl.rel, &r1)? {
                b1 = false;
            }
            let l2 = cl.lhs.eval_point(&w2)?;
            let r2 = cl.rhs.eval_point(&w2)?;
            if !check_rel_rat(&l2, &cl.rel, &r2)? {
                b2 = false;
            }
        }
        let exp1 = step["expected_w1"]
            .as_bool()
            .ok_or("expected_w1 must be bool for predicate target")?;
        let exp2 = step["expected_w2"]
            .as_bool()
            .ok_or("expected_w2 must be bool for predicate target")?;
        if exp1 == exp2 || b1 != exp1 || b2 != exp2 {
            return Err("TWO_WORLDS_SPLIT predicate target mismatch".to_string());
        }
    } else {
        let rf = eval_expr_exact(&step["target_probe"], op_defs)?;
        let v1 = rf.eval_point(&w1)?;
        let v2 = rf.eval_point(&w2)?;
        let exp1 = parse_exact_rational(&step["expected_w1"])?;
        let exp2 = parse_exact_rational(&step["expected_w2"])?;
        if exp1 == exp2 || v1 != exp1 || v2 != exp2 {
            return Err("TWO_WORLDS_SPLIT scalar target mismatch".to_string());
        }
    }
    Ok(())
}

fn check_branch_clause_identically(
    diff: &RatFunc,
    rel: &str,
    nonzero_vars: &BTreeSet<String>,
) -> Result<bool, String> {
    if !diff.den.is_single_monomial_in(nonzero_vars) {
        return Ok(false);
    }
    match rel {
        "eq" => Ok(diff.is_zero()),
        "ne" => Ok(!diff.is_zero() && diff.num.is_single_monomial_in(nonzero_vars)),
        "gt" | "ge" | "lt" | "le" => {
            if let Some(c) = diff.as_constant()? {
                check_rel_rat(&c, rel, &BigRat::zero())
            } else {
                Ok(false)
            }
        }
        _ => Err(format!("invalid rel '{}'", rel)),
    }
}

fn is_odd_prime(n: u64) -> bool {
    if n < 3 || n % 2 == 0 {
        return false;
    }
    let mut d = 3u64;
    while d * d <= n {
        if n % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

fn verify_measurement_optimality_cert(step: &BTreeMap<String, JsonValue>) -> Result<(), String> {
    let mode = step
        .get("mode")
        .and_then(|v| v.as_str())
        .ok_or("MEASUREMENT_OPTIMALITY_CERT missing mode")?;
    match mode {
        "LINEAR_ADVERSARY_LB" => verify_linear_adversary_lb(step),
        "SYMMETRIC_MULTISET_LB" => verify_symmetric_multiset_lb(step),
        _ => Err(format!("unknown MEASUREMENT_OPTIMALITY_CERT mode '{}'", mode)),
    }
}

fn verify_linear_adversary_lb(step: &BTreeMap<String, JsonValue>) -> Result<(), String> {
    check_exact_keys(
        step,
        &[
            "rule",
            "mode",
            "catalog_ids",
            "proposed_id",
            "proposed_cost",
            "param_vars",
            "kernel_vars",
            "target_predicate",
            "probe_matrix",
            "probe_matrix_inv",
            "adversary_branches",
        ],
    )?;
    let catalog_arr = step["catalog_ids"]
        .as_array()
        .ok_or("catalog_ids must be array")?;
    let mut catalog = BTreeSet::new();
    for c in catalog_arr {
        let cs = c.as_str().ok_or("catalog_id must be string")?;
        if !is_valid_ident(cs) {
            return Err("invalid catalog_id".to_string());
        }
        catalog.insert(cs.to_string());
    }
    let proposed_id = step["proposed_id"]
        .as_str()
        .ok_or("proposed_id must be string")?;
    if !is_valid_ident(proposed_id) || catalog.contains(proposed_id) {
        return Err("proposed_id must be valid ident not in catalog_ids".to_string());
    }

    let d = step["proposed_cost"]
        .as_usize()
        .ok_or("proposed_cost must be int")?;
    if !(2..=MAX_LINEAR_DIM).contains(&d) {
        return Err(format!("proposed_cost must be in 2..{}", MAX_LINEAR_DIM));
    }

    let parse_var_list = |v: &JsonValue| -> Result<Vec<String>, String> {
        let arr = v.as_array().ok_or("var list must be array")?;
        if arr.len() != d {
            return Err("var list length must equal proposed_cost".to_string());
        }
        let mut out = Vec::with_capacity(d);
        let mut seen = BTreeSet::new();
        for item in arr {
            let s = item.as_str().ok_or("var name must be string")?;
            if !is_valid_var(s) || !seen.insert(s.to_string()) {
                return Err(format!("invalid or duplicate var '{}'", s));
            }
            out.push(s.to_string());
        }
        Ok(out)
    };

    let param_vars = parse_var_list(&step["param_vars"])?;
    let kernel_vars = parse_var_list(&step["kernel_vars"])?;
    let param_set: BTreeSet<String> = param_vars.iter().cloned().collect();
    let kernel_set: BTreeSet<String> = kernel_vars.iter().cloned().collect();
    if !param_set.is_disjoint(&kernel_set) {
        return Err("param_vars and kernel_vars must be disjoint".to_string());
    }

    let empty_ops = BTreeMap::new();
    let clauses = parse_conjunction(&step["target_predicate"], &param_set, &empty_ops)?;

    // Check d x d shapes BEFORE parsing any rational entries.
    let parse_mat = |v: &JsonValue| -> Result<Vec<Vec<BigRat>>, String> {
        let rows = v.as_array().ok_or("matrix must be array")?;
        if rows.len() != d {
            return Err("matrix row count mismatch".to_string());
        }
        for row in rows {
            let cols = row.as_array().ok_or("matrix row must be array")?;
            if cols.len() != d {
                return Err("matrix col count mismatch".to_string());
            }
        }
        let mut m = Vec::with_capacity(d);
        for row in rows {
            let cols = row.as_array().unwrap();
            let mut rvec = Vec::with_capacity(d);
            for cell in cols {
                rvec.push(parse_exact_rational(cell)?);
            }
            m.push(rvec);
        }
        Ok(m)
    };
    let mat = parse_mat(&step["probe_matrix"])?;
    let inv = parse_mat(&step["probe_matrix_inv"])?;
    for i in 0..d {
        for j in 0..d {
            let mut acc = BigRat::zero();
            for k in 0..d {
                acc = acc.add(&mat[i][k].mul(&inv[k][j])?)?;
            }
            let expected = if i == j { BigRat::one() } else { BigRat::zero() };
            if acc != expected {
                return Err("probe_matrix * probe_matrix_inv != I_d".to_string());
            }
        }
    }

    let branches = step["adversary_branches"]
        .as_array()
        .ok_or("adversary_branches must be array")?;
    let max_branches = 1usize << d;
    if branches.is_empty() || branches.len() > max_branches {
        return Err("adversary_branches count out of bounds".to_string());
    }
    let mut covered = vec![false; max_branches];

    for branch in branches {
        let bm = branch.as_object().ok_or("branch must be object")?;
        check_exact_keys(
            bm,
            &[
                "zero_vars",
                "nonzero_vars",
                "w1",
                "w2",
                "violated_clause_index",
            ],
        )?;

        let mut z_set = BTreeSet::new();
        let mut z_mask = 0usize;
        for zv in bm["zero_vars"]
            .as_array()
            .ok_or("zero_vars must be array")?
        {
            let s = zv.as_str().ok_or("zero_var must be string")?;
            let pos = kernel_vars
                .iter()
                .position(|c| c == s)
                .ok_or("zero_var not in kernel_vars")?;
            if !z_set.insert(s.to_string()) {
                return Err("duplicate zero_var".to_string());
            }
            z_mask |= 1usize << pos;
        }

        let mut nz_set = BTreeSet::new();
        let mut nz_mask = 0usize;
        for nzv in bm["nonzero_vars"]
            .as_array()
            .ok_or("nonzero_vars must be array")?
        {
            let s = nzv.as_str().ok_or("nonzero_var must be string")?;
            let pos = kernel_vars
                .iter()
                .position(|c| c == s)
                .ok_or("nonzero_var not in kernel_vars")?;
            if !nz_set.insert(s.to_string()) {
                return Err("duplicate nonzero_var".to_string());
            }
            nz_mask |= 1usize << pos;
        }
        if nz_set.is_empty() || !z_set.is_disjoint(&nz_set) {
            return Err("invalid zero_vars / nonzero_vars partition".to_string());
        }

        let allowed_branch_vars: BTreeSet<String> =
            kernel_set.difference(&z_set).cloned().collect();
        let mut zero_subs: BTreeMap<String, RatFunc> = BTreeMap::new();
        for zv in &z_set {
            zero_subs.insert(zv.clone(), RatFunc::zero());
        }

        let parse_symbolic_world =
            |wv: &JsonValue| -> Result<BTreeMap<String, RatFunc>, String> {
                let wm = wv.as_object().ok_or("branch world must be object")?;
                if wm.len() != param_vars.len() {
                    return Err("branch world keys must equal param_vars".to_string());
                }
                let mut out = BTreeMap::new();
                for pv in &param_vars {
                    let expr = wm.get(pv).ok_or("branch world missing param_var")?;
                    let rf = eval_expr_exact(expr, &empty_ops)?;
                    let sub = rf.subst_multi(&zero_subs)?;
                    for v in sub.vars() {
                        if !allowed_branch_vars.contains(&v) {
                            return Err(format!(
                                "branch world uses forbidden variable '{}'",
                                v
                            ));
                        }
                    }
                    if !sub.den.is_single_monomial_in(&nz_set) {
                        return Err(
                            "branch world denominator must be constant or single monomial in nonzero_vars"
                                .to_string(),
                        );
                    }
                    out.insert(pv.clone(), sub);
                }
                Ok(out)
            };

        let w1 = parse_symbolic_world(&bm["w1"])?;
        let w2 = parse_symbolic_world(&bm["w2"])?;

        for cl in &clauses {
            let l1 = cl.lhs.subst_multi(&w1)?;
            let r1 = cl.rhs.subst_multi(&w1)?;
            // Pre-subtraction denominator pole check prevents uncontrolled poles canceling in l1 - r1.
            if !l1.den.is_single_monomial_in(&nz_set) || !r1.den.is_single_monomial_in(&nz_set) {
                return Err(
                    "branch w1 clause lhs/rhs denominator not controlled by nonzero_vars"
                        .to_string(),
                );
            }
            let diff1 = l1.sub(&r1)?;
            if !check_branch_clause_identically(&diff1, &cl.rel, &nz_set)? {
                return Err("branch w1 fails target predicate clause".to_string());
            }
        }

        let v_idx = bm["violated_clause_index"]
            .as_usize()
            .ok_or("violated_clause_index must be int")?;
        if v_idx >= clauses.len() {
            return Err("violated_clause_index out of range".to_string());
        }
        let v_cl = &clauses[v_idx];
        let l2 = v_cl.lhs.subst_multi(&w2)?;
        let r2 = v_cl.rhs.subst_multi(&w2)?;
        if !l2.den.is_single_monomial_in(&nz_set) || !r2.den.is_single_monomial_in(&nz_set) {
            return Err(
                "branch w2 violated clause lhs/rhs denominator not controlled by nonzero_vars"
                    .to_string(),
            );
        }
        let diff2 = l2.sub(&r2)?;
        let neg_rel = negate_rel(&v_cl.rel)?;
        if !check_branch_clause_identically(&diff2, neg_rel, &nz_set)? {
            return Err("branch w2 does not violate violated_clause_index identically".to_string());
        }

        // Exact kernel-direction proportionality: (w1[i] - w2[i]) * u_j == (w1[j] - w2[j]) * u_i.
        let mut deltas = Vec::with_capacity(d);
        let mut u_vec = Vec::with_capacity(d);
        for i in 0..d {
            deltas.push(w1[&param_vars[i]].sub(&w2[&param_vars[i]])?);
            if z_set.contains(&kernel_vars[i]) {
                u_vec.push(RatFunc::zero());
            } else {
                u_vec.push(RatFunc::var(&kernel_vars[i]));
            }
        }
        for i in 0..d {
            for j in (i + 1)..d {
                let lhs = deltas[i].mul(&u_vec[j])?;
                let rhs = deltas[j].mul(&u_vec[i])?;
                if !lhs.eq_exact(&rhs)? {
                    return Err(format!(
                        "branch (w1 - w2) not proportional to kernel vector u at pair ({}, {})",
                        i, j
                    ));
                }
            }
        }

        for m in 1..max_branches {
            if (m & nz_mask) == nz_mask && (m & z_mask) == 0 {
                covered[m] = true;
            }
        }
    }

    for m in 1..max_branches {
        if !covered[m] {
            return Err(format!("adversary branches missing nonzero mask 0x{:x}", m));
        }
    }
    Ok(())
}

fn verify_symmetric_multiset_lb(step: &BTreeMap<String, JsonValue>) -> Result<(), String> {
    check_exact_keys(
        step,
        &[
            "rule",
            "mode",
            "catalog_ids",
            "proposed_id",
            "proposed_cost",
            "points_a",
            "points_b",
            "distinguishing_pair_index",
            "distinguishing_prime",
        ],
    )?;
    let catalog_arr = step["catalog_ids"]
        .as_array()
        .ok_or("catalog_ids must be array")?;
    let mut catalog = BTreeSet::new();
    for c in catalog_arr {
        let cs = c.as_str().ok_or("catalog_id must be string")?;
        if !is_valid_ident(cs) {
            return Err("invalid catalog_id".to_string());
        }
        catalog.insert(cs.to_string());
    }
    let proposed_id = step["proposed_id"]
        .as_str()
        .ok_or("proposed_id must be string")?;
    if !is_valid_ident(proposed_id) || catalog.contains(proposed_id) {
        return Err("proposed_id invalid or already in catalog_ids".to_string());
    }
    if step["proposed_cost"].as_i64() != Some(1) {
        return Err("SYMMETRIC_MULTISET_LB requires proposed_cost == 1".to_string());
    }
    let pa_arr = step["points_a"].as_array().ok_or("points_a must be array")?;
    let pb_arr = step["points_b"].as_array().ok_or("points_b must be array")?;
    let n = pa_arr.len();
    if n != pb_arr.len() || !(4..=32).contains(&n) {
        return Err("points_a and points_b must have equal length in 4..32".to_string());
    }
    let mut pa = Vec::with_capacity(n);
    let mut pb = Vec::with_capacity(n);
    for v in pa_arr {
        pa.push(parse_exact_rational(v)?);
    }
    for v in pb_arr {
        pb.push(parse_exact_rational(v)?);
    }

    let mut da = Vec::with_capacity(n * (n - 1) / 2);
    let mut db = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        for j in (i + 1)..n {
            da.push(pa[i].sub(&pa[j])?.abs());
            db.push(pb[i].sub(&pb[j])?.abs());
        }
    }
    let pair_idx = step["distinguishing_pair_index"]
        .as_usize()
        .ok_or("distinguishing_pair_index must be int")?;
    if pair_idx >= da.len() {
        return Err("distinguishing_pair_index out of range".to_string());
    }
    if da[pair_idx] == db[pair_idx] {
        return Err("pair distances do not differ at distinguishing_pair_index".to_string());
    }
    let mut sa = da.clone();
    let mut sb = db.clone();
    sa.sort();
    sb.sort();
    if sa != sb {
        return Err("pairwise distance multisets are not equal".to_string());
    }
    let prime = step["distinguishing_prime"]
        .as_u64()
        .ok_or("distinguishing_prime must be integer")?;
    if prime < 3 || prime > MAX_CERT_PRIME || !is_odd_prime(prime) {
        return Err("distinguishing_prime must be odd prime in 3..10,000,000".to_string());
    }
    Ok(())
}

struct SparseTensor {
    shape: Vec<usize>,
    entries: Vec<(Vec<usize>, BigRat)>,
}

fn parse_sparse_tensor(val: &JsonValue) -> Result<SparseTensor, String> {
    let map = val.as_object().ok_or("tensor must be object")?;
    check_exact_keys(map, &["shape", "entries"])?;
    let shape_arr = map["shape"].as_array().ok_or("tensor.shape must be array")?;
    let order = shape_arr.len();
    if !(2..=MAX_KERNEL_TENSOR_ORDER).contains(&order) {
        return Err("tensor order must be in 2..6".to_string());
    }
    let mut shape = Vec::with_capacity(order);
    let mut total_elems: usize = 1;
    for s in shape_arr {
        let d = s.as_usize().ok_or("tensor dim must be positive int")?;
        if d == 0 || d > MAX_KERNEL_TENSOR_DIM {
            return Err("tensor dim out of bounds 1..16".to_string());
        }
        total_elems = total_elems
            .checked_mul(d)
            .ok_or("tensor elem count overflow")?;
        if total_elems > MAX_KERNEL_TENSOR_ELEMS {
            return Err("tensor product of dims exceeds 512".to_string());
        }
        shape.push(d);
    }

    let entries_arr = map["entries"]
        .as_array()
        .ok_or("tensor.entries must be array")?;
    if entries_arr.len() > MAX_KERNEL_TENSOR_NNZ {
        return Err("tensor entries exceed MAX_KERNEL_TENSOR_NNZ (256)".to_string());
    }
    let mut entries: Vec<(Vec<usize>, BigRat)> = Vec::with_capacity(entries_arr.len());
    let mut prev_coords: Option<Vec<usize>> = None;
    for entry in entries_arr {
        let pair = entry.as_array().ok_or("tensor entry must be [coords, val]")?;
        if pair.len() != 2 {
            return Err("tensor entry must have length 2".to_string());
        }
        let coords_arr = pair[0].as_array().ok_or("tensor coords must be array")?;
        if coords_arr.len() != order {
            return Err("tensor coords length != order".to_string());
        }
        let mut coords = Vec::with_capacity(order);
        for (a, c) in coords_arr.iter().enumerate() {
            let ci = c.as_usize().ok_or("tensor coord must be non-negative int")?;
            if ci >= shape[a] {
                return Err("tensor coord out of bounds".to_string());
            }
            coords.push(ci);
        }
        if let Some(ref prev) = prev_coords {
            if &coords <= prev {
                return Err("tensor entry coords must be strictly ascending".to_string());
            }
        }
        let r = parse_exact_rational(&pair[1])?;
        if r.is_zero() {
            return Err("sparse tensor entry value must be nonzero".to_string());
        }
        prev_coords = Some(coords.clone());
        entries.push((coords, r));
    }
    Ok(SparseTensor { shape, entries })
}

fn flat_index(coords: &[usize], shape: &[usize]) -> usize {
    let mut idx = 0usize;
    for (&c, &d) in coords.iter().zip(shape.iter()) {
        idx = idx * d + c;
    }
    idx
}

fn parse_trunc_poly(val: &JsonValue, max_len: usize) -> Result<Vec<BigRat>, String> {
    let arr = val.as_array().ok_or("truncated poly must be array")?;
    if arr.is_empty() || arr.len() > max_len {
        return Err(format!("truncated poly length must be in 1..{}", max_len));
    }
    let mut out = vec![BigRat::zero(); max_len];
    for (i, c) in arr.iter().enumerate() {
        out[i] = parse_exact_rational(c)?;
    }
    Ok(out)
}

fn mul_trunc_poly(a: &[BigRat], b: &[BigRat]) -> Result<Vec<BigRat>, String> {
    let n = a.len();
    let mut out = vec![BigRat::zero(); n];
    for i in 0..n {
        if a[i].is_zero() {
            continue;
        }
        for j in 0..(n - i) {
            if b[j].is_zero() {
                continue;
            }
            let p = a[i].mul(&b[j])?;
            out[i + j] = out[i + j].add(&p)?;
        }
    }
    Ok(out)
}

fn verify_border_cp(tensor: &SparseTensor, witness: &JsonValue) -> Result<usize, String> {
    let wm = witness.as_object().ok_or("border_cp witness must be object")?;
    check_exact_keys(wm, &["error_degree", "terms"])?;
    let e = wm["error_degree"]
        .as_usize()
        .ok_or("error_degree must be int")?;
    if e > MAX_KERNEL_BORDER_DEGREE {
        return Err("error_degree exceeds MAX_KERNEL_BORDER_DEGREE (6)".to_string());
    }
    let terms = wm["terms"].as_array().ok_or("terms must be array")?;
    if terms.is_empty() || terms.len() > MAX_KERNEL_BORDER_RANK {
        return Err("border_cp terms count must be in 1..32".to_string());
    }

    let order = tensor.shape.len();
    let total_elems: usize = tensor.shape.iter().product();
    let plen = e + 1;
    let mut acc: Vec<Vec<BigRat>> = vec![vec![BigRat::zero(); plen]; total_elems];

    for term in terms {
        let tm = term.as_object().ok_or("border_cp term must be object")?;
        check_exact_keys(tm, &["scale_poly", "factors"])?;
        let scale_poly = parse_trunc_poly(&tm["scale_poly"], plen)?;
        let factors_arr = tm["factors"].as_array().ok_or("factors must be array")?;
        if factors_arr.len() != order {
            return Err("border_cp factors count != tensor order".to_string());
        }
        let mut factors: Vec<Vec<Vec<BigRat>>> = Vec::with_capacity(order);
        for (mode, f_val) in factors_arr.iter().enumerate() {
            let f_arr = f_val.as_array().ok_or("factor mode must be array")?;
            if f_arr.len() != tensor.shape[mode] {
                return Err("border_cp factor length != tensor shape dim".to_string());
            }
            let mut mode_vec = Vec::with_capacity(f_arr.len());
            for entry in f_arr {
                mode_vec.push(parse_trunc_poly(entry, plen)?);
            }
            factors.push(mode_vec);
        }

        let mut cur: Vec<(usize, Vec<BigRat>)> = if scale_poly.iter().all(|c| c.is_zero()) {
            Vec::new()
        } else {
            vec![(0usize, scale_poly)]
        };
        for mode in 0..order {
            let dim = tensor.shape[mode];
            let mut next = Vec::new();
            for (flat, poly) in &cur {
                for i_a in 0..dim {
                    if factors[mode][i_a].iter().all(|c| c.is_zero()) {
                        continue;
                    }
                    let prod = mul_trunc_poly(poly, &factors[mode][i_a])?;
                    if prod.iter().any(|c| !c.is_zero()) {
                        next.push((flat * dim + i_a, prod));
                    }
                }
            }
            cur = next;
        }
        for (flat, poly) in cur {
            for deg in 0..plen {
                if !poly[deg].is_zero() {
                    acc[flat][deg] = acc[flat][deg].add(&poly[deg])?;
                }
            }
        }
    }

    let mut expected = vec![BigRat::zero(); total_elems];
    for (coords, val) in &tensor.entries {
        expected[flat_index(coords, &tensor.shape)] = val.clone();
    }
    for flat in 0..total_elems {
        for deg in 0..e {
            if !acc[flat][deg].is_zero() {
                return Err("border_cp contraction has nonzero lower-degree error term".to_string());
            }
        }
        if acc[flat][e] != expected[flat] {
            return Err("border_cp contraction disagrees with target tensor".to_string());
        }
    }
    Ok(terms.len())
}

/// Sparse incremental pivot-indexed row-echelon rank basis over Q (no dense matrix,
/// no backward elimination).
struct SparseRankBasis {
    pivots: BTreeMap<usize, BTreeMap<usize, BigRat>>,
}

impl SparseRankBasis {
    fn new() -> Self {
        Self {
            pivots: BTreeMap::new(),
        }
    }

    fn rank(&self) -> usize {
        self.pivots.len()
    }

    fn insert_row(&mut self, mut row: BTreeMap<usize, BigRat>) -> Result<bool, String> {
        while let Some((&col, _)) = row.iter().next() {
            if let Some(piv_row) = self.pivots.get(&col) {
                let factor = row.remove(&col).unwrap();
                for (&c, pv) in piv_row.iter() {
                    if c == col {
                        continue;
                    }
                    let delta = factor.mul(pv)?;
                    if let Some(existing) = row.get_mut(&c) {
                        let next = existing.sub(&delta)?;
                        if next.is_zero() {
                            row.remove(&c);
                        } else {
                            *existing = next;
                        }
                    } else {
                        row.insert(c, delta.neg());
                    }
                }
            } else {
                let piv = row[&col].clone();
                if !piv.is_one() {
                    let inv = BigRat::one().div(&piv)?;
                    for val in row.values_mut() {
                        *val = val.mul(&inv)?;
                    }
                }
                self.pivots.insert(col, row);
                return Ok(true);
            }
        }
        Ok(false)
    }
}

/// Exact Q RREF for small mode-flattening matrices (D <= 16) needing right nullspace vectors.
fn rref_q(
    mut mat: Vec<Vec<BigRat>>,
    ncols: usize,
) -> Result<(usize, Vec<usize>, Vec<Vec<BigRat>>), String> {
    let nrows = mat.len();
    let mut pivot_cols = Vec::new();
    let mut row = 0usize;
    for col in 0..ncols {
        if row >= nrows {
            break;
        }
        let mut pivot_row = None;
        for r in row..nrows {
            if !mat[r][col].is_zero() {
                pivot_row = Some(r);
                break;
            }
        }
        let Some(pr) = pivot_row else { continue };
        if pr != row {
            mat.swap(row, pr);
        }
        let piv = mat[row][col].clone();
        if !piv.is_one() {
            for c in col..ncols {
                if !mat[row][c].is_zero() {
                    mat[row][c] = mat[row][c].div(&piv)?;
                }
            }
        }
        for r in 0..nrows {
            if r == row || mat[r][col].is_zero() {
                continue;
            }
            let factor = mat[r][col].clone();
            mat[r][col] = BigRat::zero();
            for c in (col + 1)..ncols {
                if !mat[row][c].is_zero() {
                    let delta = factor.mul(&mat[row][c])?;
                    mat[r][c] = mat[r][c].sub(&delta)?;
                }
            }
        }
        pivot_cols.push(col);
        row += 1;
    }
    let rank = pivot_cols.len();
    Ok((rank, pivot_cols, mat))
}

fn right_nullspace_q(mat: Vec<Vec<BigRat>>, ncols: usize) -> Result<(usize, Vec<Vec<BigRat>>), String> {
    let (rank, pivot_cols, rref) = rref_q(mat, ncols)?;
    let mut is_pivot = vec![false; ncols];
    for &p in &pivot_cols {
        is_pivot[p] = true;
    }
    let mut basis = Vec::with_capacity(ncols - rank);
    for f in 0..ncols {
        if is_pivot[f] {
            continue;
        }
        let mut v = vec![BigRat::zero(); ncols];
        v[f] = BigRat::one();
        for (r, &p) in pivot_cols.iter().enumerate() {
            if !rref[r][f].is_zero() {
                v[p] = rref[r][f].neg();
            }
        }
        basis.push(v);
    }
    Ok((rank, basis))
}

fn comb(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut num = 1usize;
    let mut den = 1usize;
    for i in 0..k {
        num *= n - i;
        den *= i + 1;
    }
    num / den
}

fn gen_combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut res = Vec::new();
    if k == 0 {
        res.push(Vec::new());
        return res;
    }
    if k > n {
        return res;
    }
    let mut cur: Vec<usize> = (0..k).collect();
    loop {
        res.push(cur.clone());
        let mut i = k;
        while i > 0 {
            i -= 1;
            if cur[i] != i + n - k {
                cur[i] += 1;
                for j in (i + 1)..k {
                    cur[j] = cur[j - 1] + 1;
                }
                break;
            }
            if i == 0 {
                return res;
            }
        }
    }
}

fn compute_koszul_lb_3d(dst: &SparseTensor) -> Result<usize, String> {
    if dst.shape.len() != 3 {
        return Err("Koszul flattening requires order-3 tensor".to_string());
    }
    let d = dst.shape[0];
    if d < 2 || dst.shape[1] != d || dst.shape[2] != d {
        return Err("Koszul flattening requires equidimensional [D, D, D] tensor with D >= 2".to_string());
    }
    let mut best_lb = 0usize;
    for p in [1usize, 2usize] {
        if p >= d {
            continue;
        }
        let n_p = comb(d, p);
        let n_p1 = comb(d, p + 1);
        let nrows = n_p1 * d;
        let ncols = n_p * d;
        if nrows > MAX_KERNEL_KOSZUL_DIM || ncols > MAX_KERNEL_KOSZUL_DIM {
            return Err(format!(
                "Koszul flattening dim {}x{} exceeds MAX_KERNEL_KOSZUL_DIM ({})",
                nrows, ncols, MAX_KERNEL_KOSZUL_DIM
            ));
        }
        let combs_p = gen_combinations(d, p);
        let combs_p1 = gen_combinations(d, p + 1);
        let mut p1_map: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
        for (idx, c) in combs_p1.into_iter().enumerate() {
            p1_map.insert(c, idx);
        }
        let denom = comb(d - 1, p);
        for mw in 0..3 {
            for md in 0..3 {
                if mw == md {
                    continue;
                }
                let mc = 3 - mw - md;
                let mut rows_sparse: Vec<BTreeMap<usize, BigRat>> = vec![BTreeMap::new(); nrows];
                for (coords, val) in &dst.entries {
                    let a = coords[mw];
                    let j = coords[md];
                    let k = coords[mc];
                    for (ci, cp) in combs_p.iter().enumerate() {
                        if cp.contains(&a) {
                            continue;
                        }
                        let lt = cp.iter().filter(|&&x| x < a).count();
                        let mut cp1 = Vec::with_capacity(p + 1);
                        let mut inserted = false;
                        for &x in cp {
                            if !inserted && a < x {
                                cp1.push(a);
                                inserted = true;
                            }
                            cp1.push(x);
                        }
                        if !inserted {
                            cp1.push(a);
                        }
                        let ri = p1_map[&cp1];
                        let row = ri * d + k;
                        let col = ci * d + j;
                        let signed = if lt % 2 == 0 { val.clone() } else { val.neg() };
                        let rmap = &mut rows_sparse[row];
                        if let Some(existing) = rmap.get_mut(&col) {
                            let next = existing.add(&signed)?;
                            if next.is_zero() {
                                rmap.remove(&col);
                            } else {
                                *existing = next;
                            }
                        } else {
                            rmap.insert(col, signed);
                        }
                    }
                }
                let mut basis = SparseRankBasis::new();
                for rmap in rows_sparse {
                    if !rmap.is_empty() {
                        basis.insert_row(rmap)?;
                    }
                }
                let rank = basis.rank();
                let lb = (rank + denom - 1) / denom;
                if lb > best_lb {
                    best_lb = lb;
                }
            }
        }
    }
    Ok(best_lb)
}

/// (1,...,1)-border apolarity certification on an equidimensional [D, ..., D] tensor (order >= 3, D >= 2).
/// Deterministically counts all nonzero constraint rows against MAX_BORDER_APOLARITY_ROWS (2048),
/// uses sparse incremental row-echelon rank basis, and skips rational reduction once `dim_W < D`.
fn verify_border_apolarity_min_plus_one(dst: &SparseTensor) -> Result<usize, String> {
    let order = dst.shape.len();
    if order < 3 {
        return Err("border apolarity requires order >= 3".to_string());
    }
    let d = dst.shape[0];
    if d < 2 || dst.shape.iter().any(|&x| x != d) {
        return Err("border apolarity requires equidimensional [D, ..., D] with D >= 2".to_string());
    }

    let mut supp_sets: Vec<BTreeSet<Vec<usize>>> = Vec::with_capacity(order);
    let mut supp_lists: Vec<Vec<Vec<usize>>> = Vec::with_capacity(order);
    let mut nullspaces: Vec<Vec<Vec<BigRat>>> = Vec::with_capacity(order);

    for r in 0..order {
        let mut col_map: BTreeMap<Vec<usize>, Vec<(usize, BigRat)>> = BTreeMap::new();
        for (coords, val) in &dst.entries {
            let mut rest = Vec::with_capacity(order - 1);
            for (m, &c) in coords.iter().enumerate() {
                if m != r {
                    rest.push(c);
                }
            }
            col_map.entry(rest).or_default().push((coords[r], val.clone()));
        }
        let supp_vec: Vec<Vec<usize>> = col_map.keys().cloned().collect();
        let supp_set: BTreeSet<Vec<usize>> = supp_vec.iter().cloned().collect();
        let ncols = supp_vec.len();
        let mut mat = vec![vec![BigRat::zero(); ncols]; d];
        for (col_idx, tup) in supp_vec.iter().enumerate() {
            for (row_idx, val) in &col_map[tup] {
                mat[*row_idx][col_idx] = mat[*row_idx][col_idx].add(val)?;
            }
        }
        let (rank, null_basis) = right_nullspace_q(mat, ncols)?;
        if rank != d {
            return Err(format!(
                "dst_tensor is not concise on mode {}: rank {} != {}",
                r, rank, d
            ));
        }
        supp_sets.push(supp_set);
        supp_lists.push(supp_vec);
        nullspaces.push(null_basis);
    }

    let total_elems: usize = dst.shape.iter().product();
    let mut omega: Vec<Vec<usize>> = Vec::new();
    let mut omega_map: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
    for flat in 0..total_elems {
        let mut coord = vec![0usize; order];
        let mut rem = flat;
        for m in (0..order).rev() {
            coord[m] = rem % d;
            rem /= d;
        }
        let mut ok = true;
        let mut proj = Vec::with_capacity(order - 1);
        for r in 0..order {
            proj.clear();
            for (m, &c) in coord.iter().enumerate() {
                if m != r {
                    proj.push(c);
                }
            }
            if !supp_sets[r].contains(&proj) {
                ok = false;
                break;
            }
        }
        if ok {
            let idx = omega.len();
            if idx >= MAX_KERNEL_OMEGA_SUPPORT {
                return Err(
                    "border apolarity |Omega| exceeds MAX_KERNEL_OMEGA_SUPPORT (512)".to_string(),
                );
            }
            omega_map.insert(coord.clone(), idx);
            omega.push(coord);
        }
    }

    let omega_len = omega.len();
    let mut total_rows: usize = 0;
    let mut basis = SparseRankBasis::new();

    for r in 0..order {
        let null_r = &nullspaces[r];
        if null_r.is_empty() {
            continue;
        }
        let supp_r = &supp_lists[r];
        for s in 0..d {
            let mut col_pairs: Vec<(usize, usize)> = Vec::new();
            for (j_idx, j_tup) in supp_r.iter().enumerate() {
                let mut full = Vec::with_capacity(order);
                full.extend_from_slice(&j_tup[..r]);
                full.push(s);
                full.extend_from_slice(&j_tup[r..]);
                if let Some(&o_col) = omega_map.get(&full) {
                    col_pairs.push((j_idx, o_col));
                }
            }
            if col_pairs.is_empty() {
                continue;
            }
            for nv in null_r {
                let any_nz = col_pairs.iter().any(|&(j_idx, _)| !nv[j_idx].is_zero());
                if !any_nz {
                    continue;
                }
                total_rows += 1;
                if total_rows > MAX_BORDER_APOLARITY_ROWS {
                    return Err(format!(
                        "border apolarity constraint rows exceed MAX_BORDER_APOLARITY_ROWS ({})",
                        MAX_BORDER_APOLARITY_ROWS
                    ));
                }
                if omega_len - basis.rank() >= d {
                    let mut row = BTreeMap::new();
                    for &(j_idx, o_col) in &col_pairs {
                        if !nv[j_idx].is_zero() {
                            row.insert(o_col, nv[j_idx].clone());
                        }
                    }
                    basis.insert_row(row)?;
                }
            }
        }
    }

    let dim_w = omega_len - basis.rank();
    if dim_w >= d {
        return Err(format!(
            "(1,...,1)-border apolarity failed: dim_W = {} >= D = {}",
            dim_w, d
        ));
    }
    Ok(d + 1)
}

fn validate_opt_ident(step: &BTreeMap<String, JsonValue>, key: &str) -> Result<(), String> {
    if let Some(v) = step.get(key) {
        let s = v
            .as_str()
            .ok_or_else(|| format!("{} must be string", key))?;
        if !is_valid_ident(s) {
            return Err(format!("{} '{}' is not a valid identifier", key, s));
        }
    }
    Ok(())
}

fn verify_inexpressibility_cert(step: &BTreeMap<String, JsonValue>) -> Result<(), String> {
    let mode = step
        .get("mode")
        .and_then(|v| v.as_str())
        .ok_or("INEXPRESSIBILITY_CERT missing mode")?;
    match mode {
        "FINITE_STENCIL_INVARIANCE" => {
            check_exact_keys(
                step,
                &[
                    "rule",
                    "mode",
                    "base_generators",
                    "x0",
                    "stencil_offsets",
                    "witness_f1",
                    "witness_f2",
                    "var",
                ],
            )?;
            let allowed_gens = [
                "const",
                "var_x0",
                "eval_stencil",
                "add",
                "sub",
                "mul",
                "div",
                "pow_int",
            ];
            let gens = step["base_generators"]
                .as_array()
                .ok_or("base_generators must be array")?;
            if gens.is_empty() {
                return Err("base_generators must be non-empty".to_string());
            }
            for g in gens {
                let gs = g.as_str().ok_or("generator must be string")?;
                if !allowed_gens.contains(&gs) {
                    return Err(format!("invalid base_generator '{}'", gs));
                }
            }
            let var = step["var"].as_str().ok_or("var must be string")?;
            if !is_valid_var(var) {
                return Err("invalid var".to_string());
            }
            let x0 = parse_exact_rational(&step["x0"])?;
            let off_arr = step["stencil_offsets"]
                .as_array()
                .ok_or("stencil_offsets must be array")?;
            if off_arr.len() > MAX_STENCIL_POINTS {
                return Err("stencil_offsets exceeds MAX_STENCIL_POINTS (16)".to_string());
            }
            let mut stencil = Vec::with_capacity(off_arr.len() + 1);
            let mut seen_pts = BTreeSet::new();
            stencil.push(x0.clone());
            seen_pts.insert(x0.clone());
            for o in off_arr {
                let h = parse_exact_rational(o)?;
                if h.is_zero() {
                    return Err("stencil_offsets must not contain zero".to_string());
                }
                let pt = x0.add(&h)?;
                if !seen_pts.insert(pt.clone()) {
                    return Err("stencil_offsets must produce pairwise-distinct stencil points".to_string());
                }
                stencil.push(pt);
            }

            let empty_ops = BTreeMap::new();
            let f1 = eval_expr_exact(&step["witness_f1"], &empty_ops)?;
            let f2 = eval_expr_exact(&step["witness_f2"], &empty_ops)?;
            for v in f1.vars().union(&f2.vars()) {
                if v != var {
                    return Err("witness function not univariate in var".to_string());
                }
            }
            for s in &stencil {
                let mut pt = BTreeMap::new();
                pt.insert(var.to_string(), s.clone());
                let v1 = f1.eval_point(&pt)?;
                let v2 = f2.eval_point(&pt)?;
                if v1 != v2 {
                    return Err("witness_f1 and witness_f2 disagree on stencil".to_string());
                }
            }

            let h_var = if var == "__slope_h" {
                "__slope_h2"
            } else {
                "__slope_h"
            };
            let shift = RatFunc::from_rat(x0.clone()).add(&RatFunc::var(h_var))?;
            let mut pt0 = BTreeMap::new();
            pt0.insert(var.to_string(), x0);
            let f1_x0 = RatFunc::from_rat(f1.eval_point(&pt0)?);
            let f2_x0 = RatFunc::from_rat(f2.eval_point(&pt0)?);
            let s1_rf = f1
                .subst_var(var, &shift)?
                .sub(&f1_x0)?
                .div(&RatFunc::var(h_var))?
                .eval_limit(h_var, &RatFunc::zero())?;
            let s2_rf = f2
                .subst_var(var, &shift)?
                .sub(&f2_x0)?
                .div(&RatFunc::var(h_var))?
                .eval_limit(h_var, &RatFunc::zero())?;
            let s1 = s1_rf
                .as_constant()?
                .ok_or("slope1 did not reduce to constant")?;
            let s2 = s2_rf
                .as_constant()?
                .ok_or("slope2 did not reduce to constant")?;
            if s1 == s2 {
                return Err("witness_f1 and witness_f2 have identical slopes at x0".to_string());
            }
            Ok(())
        }
        "KOSZUL_RANK_INVARIANCE" => {
            check_req_opt_keys(
                step,
                &[
                    "rule",
                    "mode",
                    "src_tensor",
                    "src_border_cp",
                    "dst_tensor",
                    "koszul_lb_b",
                    "ub_a",
                    "extended_lb_b",
                ],
                &["src_name", "dst_name"],
            )?;
            validate_opt_ident(step, "src_name")?;
            validate_opt_ident(step, "dst_name")?;
            let src = parse_sparse_tensor(&step["src_tensor"])?;
            let dst = parse_sparse_tensor(&step["dst_tensor"])?;
            if src.shape.len() != 3 || dst.shape.len() != 3 {
                return Err("KOSZUL_RANK_INVARIANCE requires order-3 tensors".to_string());
            }
            let actual_ub_a = verify_border_cp(&src, &step["src_border_cp"])?;
            let actual_k_lb = compute_koszul_lb_3d(&dst)?;
            let actual_ext_lb = verify_border_apolarity_min_plus_one(&dst)?;

            let claimed_k = step["koszul_lb_b"]
                .as_usize()
                .ok_or("koszul_lb_b must be int")?;
            let claimed_ub = step["ub_a"].as_usize().ok_or("ub_a must be int")?;
            let claimed_ext = step["extended_lb_b"]
                .as_usize()
                .ok_or("extended_lb_b must be int")?;

            if actual_k_lb != claimed_k
                || actual_ub_a != claimed_ub
                || actual_ext_lb != claimed_ext
            {
                return Err(format!(
                    "KOSZUL_RANK_INVARIANCE bound mismatch: actual ({}, {}, {}) vs claimed ({}, {}, {})",
                    actual_k_lb, actual_ub_a, actual_ext_lb, claimed_k, claimed_ub, claimed_ext
                ));
            }
            if !(claimed_k <= claimed_ub && claimed_ub < claimed_ext) {
                return Err(
                    "KOSZUL_RANK_INVARIANCE requires koszul_lb_b <= ub_a < extended_lb_b"
                        .to_string(),
                );
            }
            Ok(())
        }
        _ => Err(format!("unknown INEXPRESSIBILITY_CERT mode '{}'", mode)),
    }
}

fn verify_dual_extension_soundness(
    step: &BTreeMap<String, JsonValue>,
    op_defs: &BTreeMap<String, OperatorDef>,
) -> Result<(), String> {
    check_exact_keys(
        step,
        &[
            "rule",
            "extension_op_id",
            "reference_macro_op_id",
            "generators",
        ],
    )?;
    let ext_id = step["extension_op_id"]
        .as_str()
        .ok_or("extension_op_id must be string")?;
    let ref_id = step["reference_macro_op_id"]
        .as_str()
        .ok_or("reference_macro_op_id must be string")?;
    let ext_def = op_defs
        .get(ext_id)
        .ok_or_else(|| format!("unknown extension_op_id '{}'", ext_id))?;
    let ref_def = op_defs
        .get(ref_id)
        .ok_or_else(|| format!("unknown reference_macro_op_id '{}'", ref_id))?;
    if ext_def.kind != "ALGEBRA_EXTENSION"
        || ext_def.extension_kind() != Some("DUAL_RING_Q_EPS2")
    {
        return Err("extension_op_id must be DUAL_RING_Q_EPS2 ALGEBRA_EXTENSION".to_string());
    }
    if ref_def.kind != "MACRO_SCHEMA" {
        return Err("reference_macro_op_id must be MACRO_SCHEMA".to_string());
    }

    let gens_arr = step["generators"]
        .as_array()
        .ok_or("generators must be array")?;
    let mut gen_set = BTreeSet::new();
    for g in gens_arr {
        let gs = g.as_str().ok_or("generator must be string")?;
        gen_set.insert(gs);
    }
    let expected: BTreeSet<&str> = ["const", "var", "add", "sub", "mul", "div", "pow"]
        .into_iter()
        .collect();
    if gen_set != expected {
        return Err("DUAL_EXTENSION_SOUNDNESS generators set mismatch".to_string());
    }

    let jet = eval_formal_2jet_operator(ref_def, op_defs)?;
    if !jet.phi.eq_exact(&RatFunc::var(&jet.v_lf))? {
        return Err(
            "DUAL_EXTENSION_SOUNDNESS reference macro does not certify as universal first derivative"
                .to_string(),
        );
    }

    let (a, b, c) = build_poly_test_exprs();
    let cases = [
        c,
        expr_var("x"),
        expr_bin("add", a.clone(), b.clone()),
        expr_bin("sub", a.clone(), b.clone()),
        expr_bin("mul", a.clone(), b.clone()),
        expr_bin("div", a.clone(), b),
        expr_pow(a, 3),
    ];
    for case in cases {
        let r_ext = eval_expr_exact(
            &expr_call(ext_id, vec![case.clone(), expr_var("x")]),
            op_defs,
        )?
        .subst_var("x", &RatFunc::var("x0"))?;
        let r_ref = eval_expr_exact(
            &expr_call(ref_id, vec![case, expr_var("x")]),
            op_defs,
        )?
        .subst_var("x", &RatFunc::var("x0"))?;
        if !r_ext.eq_exact(&r_ref)? {
            return Err(
                "DUAL_EXTENSION_SOUNDNESS mismatch between extension and reference macro".to_string(),
            );
        }
    }
    Ok(())
}

fn verify_tensor_non_degen_bridge(step: &BTreeMap<String, JsonValue>) -> Result<(), String> {
    check_req_opt_keys(
        step,
        &[
            "rule",
            "src_tensor",
            "src_border_cp",
            "dst_tensor",
            "src_border_ub",
            "dst_border_lb",
        ],
        &["src_name", "dst_name"],
    )?;
    validate_opt_ident(step, "src_name")?;
    validate_opt_ident(step, "dst_name")?;
    let src = parse_sparse_tensor(&step["src_tensor"])?;
    let dst = parse_sparse_tensor(&step["dst_tensor"])?;
    let order = src.shape.len();
    if order != dst.shape.len() || !(3..=MAX_KERNEL_TENSOR_ORDER).contains(&order) {
        return Err("TENSOR_NON_DEGEN_BRIDGE requires equal tensor order in 3..6".to_string());
    }
    let ub = verify_border_cp(&src, &step["src_border_cp"])?;
    let lb = verify_border_apolarity_min_plus_one(&dst)?;
    let claimed_ub = step["src_border_ub"]
        .as_usize()
        .ok_or("src_border_ub must be int")?;
    let claimed_lb = step["dst_border_lb"]
        .as_usize()
        .ok_or("dst_border_lb must be int")?;
    if ub != claimed_ub || lb != claimed_lb || ub >= lb {
        return Err(format!(
            "TENSOR_NON_DEGEN_BRIDGE mismatch: actual ({}, {}), claimed ({}, {})",
            ub, lb, claimed_ub, claimed_lb
        ));
    }
    Ok(())
}

fn parse_strict_idx_list(
    val: &JsonValue,
    universe_size: usize,
    allow_empty: bool,
) -> Result<u64, String> {
    let arr = val.as_array().ok_or("index list must be array")?;
    if !allow_empty && arr.is_empty() {
        return Err("clause index list must be non-empty".to_string());
    }
    let mut mask = 0u64;
    let mut prev: Option<usize> = None;
    for item in arr {
        let idx = item
            .as_usize()
            .ok_or("universe element must be non-negative int")?;
        if idx >= universe_size {
            return Err("universe element out of range".to_string());
        }
        if let Some(p) = prev {
            if idx <= p {
                return Err("index list must be strictly ascending".to_string());
            }
        }
        prev = Some(idx);
        mask |= 1u64 << idx;
    }
    Ok(mask)
}

fn parse_clause_masks(val: &JsonValue, universe_size: usize) -> Result<Vec<u64>, String> {
    let arr = val.as_array().ok_or("clauses must be array")?;
    if arr.is_empty() || arr.len() > MAX_HITTING_SET_CLAUSES {
        return Err("clauses count must be in 1..4096".to_string());
    }
    let mut out = Vec::with_capacity(arr.len());
    for c in arr {
        out.push(parse_strict_idx_list(c, universe_size, false)?);
    }
    Ok(out)
}

fn verify_finite_hitting_set_cert(step: &BTreeMap<String, JsonValue>) -> Result<(), String> {
    let mode = step
        .get("mode")
        .and_then(|v| v.as_str())
        .ok_or("FINITE_HITTING_SET_CERT missing mode")?;
    let universe_size = step
        .get("universe_size")
        .and_then(|v| v.as_usize())
        .ok_or("FINITE_HITTING_SET_CERT missing universe_size")?;
    if !(1..=MAX_HITTING_SET_UNIVERSE).contains(&universe_size) {
        return Err("universe_size must be in 1..64".to_string());
    }

    match mode {
        "SUFFICIENCY" => {
            check_exact_keys(step, &["rule", "mode", "universe_size", "selected", "clauses"])?;
            let sel_mask = parse_strict_idx_list(&step["selected"], universe_size, true)?;
            let clauses = parse_clause_masks(&step["clauses"], universe_size)?;
            for c_mask in clauses {
                if (sel_mask & c_mask) == 0 {
                    return Err("SUFFICIENCY selected set misses a clause".to_string());
                }
            }
            Ok(())
        }
        "COUNTEREXAMPLE" => {
            check_exact_keys(
                step,
                &["rule", "mode", "universe_size", "selected", "failing_clause"],
            )?;
            let sel_mask = parse_strict_idx_list(&step["selected"], universe_size, true)?;
            let fail_mask = parse_strict_idx_list(&step["failing_clause"], universe_size, false)?;
            if (sel_mask & fail_mask) != 0 {
                return Err("COUNTEREXAMPLE selected set actually hits failing_clause".to_string());
            }
            Ok(())
        }
        "UNSAT_REFUTATION_TREE" => {
            check_exact_keys(
                step,
                &[
                    "rule",
                    "mode",
                    "universe_size",
                    "max_size",
                    "clauses",
                    "tree",
                ],
            )?;
            let max_size = step["max_size"]
                .as_usize()
                .ok_or("max_size must be non-negative int")?;
            if max_size >= universe_size {
                return Err("max_size must be < universe_size".to_string());
            }
            let clause_masks = parse_clause_masks(&step["clauses"], universe_size)?;
            let tree_arr = step["tree"].as_array().ok_or("tree must be array")?;
            if tree_arr.is_empty() || tree_arr.len() > MAX_REFUTATION_NODES {
                return Err("refutation tree length must be in 1..16384".to_string());
            }
            let mut tree = Vec::with_capacity(tree_arr.len());
            for node in tree_arr {
                let w_idx = node
                    .as_usize()
                    .ok_or("tree entry must be non-negative int")?;
                if w_idx >= clause_masks.len() {
                    return Err("tree witness clause index out of bounds".to_string());
                }
                tree.push(w_idx);
            }

            let full_mask = if universe_size == 64 {
                u64::MAX
            } else {
                (1u64 << universe_size) - 1
            };
            let mut stack: Vec<(u64, u64, usize)> = vec![(0u64, full_mask, max_size)];
            let mut cursor: usize = 0;

            while let Some((chosen, avail, rem)) = stack.pop() {
                if cursor >= tree.len() {
                    return Err("UNSAT_REFUTATION_TREE truncated".to_string());
                }
                let w_idx = tree[cursor];
                cursor += 1;
                let c_mask = clause_masks[w_idx];
                if (chosen & c_mask) != 0 {
                    return Err("UNSAT_REFUTATION_TREE witness clause already hit".to_string());
                }
                if rem > 0 {
                    let mut candidates = c_mask & avail;
                    let mut bits: Vec<u32> = Vec::new();
                    while candidates != 0 {
                        let b = candidates.trailing_zeros();
                        bits.push(b);
                        candidates &= candidates - 1;
                    }
                    let mut prefix: u64 = 0;
                    let mut children = Vec::with_capacity(bits.len());
                    for &b in &bits {
                        let bit = 1u64 << b;
                        prefix |= bit;
                        children.push((chosen | bit, avail & !prefix, rem - 1));
                    }
                    for child in children.into_iter().rev() {
                        stack.push(child);
                    }
                }
            }
            if cursor != tree.len() {
                return Err("UNSAT_REFUTATION_TREE has trailing unused entries".to_string());
            }
            Ok(())
        }
        _ => Err(format!("unknown FINITE_HITTING_SET_CERT mode '{}'", mode)),
    }
}

fn verify_record_conclusion_binding(
    rec: &KnowledgeRecord,
    op_defs: &BTreeMap<String, OperatorDef>,
) -> Result<(), String> {
    let st = &rec.statement;
    match rec.kind.as_str() {
        "AXIOM" | "DEFINITION" | "OBLIGATION" => Ok(()),
        "OPERATOR_DEF" => {
            let od = rec
                .operator_def
                .as_ref()
                .ok_or("OPERATOR_DEF missing operator_def")?;
            if st.get("op_id").and_then(|v| v.as_str()) != Some(od.op_id.as_str()) {
                return Err("OPERATOR_DEF statement.op_id != operator_def.op_id".to_string());
            }
            Ok(())
        }
        "MEASUREMENT_DESIGN" => {
            let pid = st.get("proposed_id").ok_or("missing statement.proposed_id")?;
            let pcost = st
                .get("proposed_cost")
                .ok_or("missing statement.proposed_cost")?;
            if pcost.as_int().is_none() {
                return Err("statement.proposed_cost must be exact int".to_string());
            }
            let matched = rec.steps.iter().any(|step| {
                if step.get("rule").and_then(|v| v.as_str()) != Some("MEASUREMENT_OPTIMALITY_CERT")
                {
                    return false;
                }
                if step.get("proposed_id") != Some(pid) || step.get("proposed_cost") != Some(pcost)
                {
                    return false;
                }
                if let Some(dpi) = st.get("distinguishing_pair_index") {
                    if dpi.as_int().is_none() || step.get("distinguishing_pair_index") != Some(dpi)
                    {
                        return false;
                    }
                }
                if let Some(dp) = st.get("distinguishing_prime") {
                    if dp.as_int().is_none() || step.get("distinguishing_prime") != Some(dp) {
                        return false;
                    }
                }
                true
            });
            if !matched {
                return Err(
                    "MEASUREMENT_DESIGN not backed by matching MEASUREMENT_OPTIMALITY_CERT"
                        .to_string(),
                );
            }
            Ok(())
        }
        "IMPOSSIBILITY" => verify_impossibility_conclusion_binding(rec),
        "LEMMA" | "THEOREM" | "SOLUTION" => verify_claim_conclusion_binding(rec, op_defs),
        other => Err(format!("unknown record kind '{}'", other)),
    }
}

/// Evaluates ALL 4 IMPOSSIBILITY schema triggers per Spec Section 6.6: every triggered
/// schema MUST be verified and exclusively one (`imp_schemas == 1`) may appear.
fn verify_impossibility_conclusion_binding(rec: &KnowledgeRecord) -> Result<(), String> {
    let st = &rec.statement;
    let mut imp_schemas = 0usize;

    // Schema 1: FINITE_STENCIL_INVARIANCE
    if st.contains_key("stencil_size") || st.contains_key("inexpressible") {
        let st_sz = st
            .get("stencil_size")
            .and_then(|v| v.as_usize())
            .ok_or("impossibility schema 1 requires exact int statement.stencil_size")?;
        if st.get("inexpressible") != Some(&JsonValue::Bool(true)) {
            return Err("impossibility schema 1 requires statement.inexpressible == true".to_string());
        }
        let ok = rec.steps.iter().any(|step| {
            step.get("rule").and_then(|v| v.as_str()) == Some("INEXPRESSIBILITY_CERT")
                && step.get("mode").and_then(|v| v.as_str()) == Some("FINITE_STENCIL_INVARIANCE")
                && step
                    .get("stencil_offsets")
                    .and_then(|v| v.as_array())
                    .map(|a| a.len() + 1)
                    == Some(st_sz)
        });
        if !ok {
            return Err(
                "IMPOSSIBILITY finite-stencil statement not established by FINITE_STENCIL_INVARIANCE"
                    .to_string(),
            );
        }
        imp_schemas += 1;
    }

    // Schema 2: KOSZUL_RANK_INVARIANCE
    if ["koszul_lb", "ub_a", "extended_lb", "tensor_a", "tensor_b"]
        .iter()
        .any(|&k| st.contains_key(k))
    {
        if st.get("koszul_lb").and_then(|v| v.as_int()).is_none()
            || st.get("ub_a").and_then(|v| v.as_int()).is_none()
            || st.get("extended_lb").and_then(|v| v.as_int()).is_none()
        {
            return Err(
                "impossibility schema 2 requires exact int koszul_lb, ub_a, extended_lb"
                    .to_string(),
            );
        }
        let ok = rec.steps.iter().any(|step| {
            if step.get("rule").and_then(|v| v.as_str()) != Some("INEXPRESSIBILITY_CERT")
                || step.get("mode").and_then(|v| v.as_str()) != Some("KOSZUL_RANK_INVARIANCE")
            {
                return false;
            }
            let ok_bounds = st.get("koszul_lb") == step.get("koszul_lb_b")
                && st.get("ub_a") == step.get("ub_a")
                && st.get("extended_lb") == step.get("extended_lb_b");
            let ok_a = match st.get("tensor_a") {
                Some(v) => step.get("src_name") == Some(v),
                None => true,
            };
            let ok_b = match st.get("tensor_b") {
                Some(v) => step.get("dst_name") == Some(v),
                None => true,
            };
            ok_bounds && ok_a && ok_b
        });
        if !ok {
            return Err(
                "IMPOSSIBILITY Koszul statement not established by KOSZUL_RANK_INVARIANCE"
                    .to_string(),
            );
        }
        imp_schemas += 1;
    }

    // Schema 3: UNSAT_REFUTATION_TREE
    let trig3 = st.contains_key("max_size") || st.contains_key("infeasible");
    if trig3 {
        if st.get("universe_size").and_then(|v| v.as_int()).is_none()
            || st.get("max_size").and_then(|v| v.as_int()).is_none()
            || st.get("infeasible") != Some(&JsonValue::Bool(true))
        {
            return Err(
                "impossibility schema 3 requires exact int universe_size, max_size, and infeasible == true"
                    .to_string(),
            );
        }
        let ok = rec.steps.iter().any(|step| {
            step.get("rule").and_then(|v| v.as_str()) == Some("FINITE_HITTING_SET_CERT")
                && step.get("mode").and_then(|v| v.as_str()) == Some("UNSAT_REFUTATION_TREE")
                && step.get("universe_size") == st.get("universe_size")
                && step.get("max_size") == st.get("max_size")
        });
        if !ok {
            return Err(
                "IMPOSSIBILITY hitting-set unsat statement not established by UNSAT_REFUTATION_TREE"
                    .to_string(),
            );
        }
        imp_schemas += 1;
    }

    // Schema 4: COUNTEREXAMPLE
    let trig4 = st.contains_key("selected") || st.contains_key("hits_all");
    if trig4 {
        if st.get("universe_size").and_then(|v| v.as_int()).is_none()
            || st.get("selected").is_none()
            || st.get("hits_all") != Some(&JsonValue::Bool(false))
        {
            return Err(
                "impossibility schema 4 requires exact int universe_size, selected, and hits_all == false"
                    .to_string(),
            );
        }
        let ok = rec.steps.iter().any(|step| {
            step.get("rule").and_then(|v| v.as_str()) == Some("FINITE_HITTING_SET_CERT")
                && step.get("mode").and_then(|v| v.as_str()) == Some("COUNTEREXAMPLE")
                && step.get("universe_size") == st.get("universe_size")
                && step.get("selected") == st.get("selected")
        });
        if !ok {
            return Err(
                "IMPOSSIBILITY counterexample statement not established by COUNTEREXAMPLE"
                    .to_string(),
            );
        }
        imp_schemas += 1;
    }

    if st.contains_key("universe_size") && !trig3 && !trig4 {
        return Err(
            "IMPOSSIBILITY statement contains universe_size without UNSAT_REFUTATION_TREE or COUNTEREXAMPLE schema"
                .to_string(),
        );
    }

    if imp_schemas != 1 {
        return Err(format!(
            "IMPOSSIBILITY statement must match exclusively 1 schema (matched {})",
            imp_schemas
        ));
    }
    Ok(())
}

/// Evaluates ALL 7 claim schema triggers per Spec Section 6.6: every triggered schema MUST
/// be verified and exclusively one (`matched_schemas == 1`) may appear in `statement`.
fn verify_claim_conclusion_binding(
    rec: &KnowledgeRecord,
    op_defs: &BTreeMap<String, OperatorDef>,
) -> Result<(), String> {
    let st = &rec.statement;
    let mut matched_schemas = 0usize;

    // Schema 1: lhs/rhs equality
    let trig1 = st.contains_key("lhs")
        || (st.contains_key("rhs")
            && !st.contains_key("unified_expr")
            && !st.contains_key("op_id")
            && !st.contains_key("law_kind"));
    if trig1 {
        let st_lhs_v = st.get("lhs").ok_or("schema 1 missing statement.lhs")?;
        let st_rhs_v = st.get("rhs").ok_or("schema 1 missing statement.rhs")?;
        let st_lhs = eval_expr_exact(st_lhs_v, op_defs)?;
        let st_rhs = eval_expr_exact(st_rhs_v, op_defs)?;
        let mut ok = false;
        for step in &rec.steps {
            let rule = step.get("rule").and_then(|v| v.as_str());
            if matches!(rule, Some("POLY_EQ") | Some("LIMIT_EVAL")) {
                let s_lhs = eval_expr_exact(&step["lhs"], op_defs)?;
                let s_rhs = eval_expr_exact(&step["rhs"], op_defs)?;
                if s_lhs.eq_exact(&st_lhs)? && s_rhs.eq_exact(&st_rhs)? {
                    ok = true;
                    break;
                }
            } else if rule == Some("APPLY_LEMMA") {
                let s_lhs = eval_expr_exact(&step["derived_lhs"], op_defs)?;
                let s_rhs = eval_expr_exact(&step["derived_rhs"], op_defs)?;
                if s_lhs.eq_exact(&st_lhs)? && s_rhs.eq_exact(&st_rhs)? {
                    ok = true;
                    break;
                }
            }
        }
        if !ok {
            return Err("statement {lhs, rhs} not established by any step".to_string());
        }
        matched_schemas += 1;
    }

    // Schema 2: unified_expr / rhs
    if st.contains_key("unified_expr") {
        let st_u_v = &st["unified_expr"];
        let st_rhs_v = st.get("rhs").ok_or("schema 2 missing statement.rhs")?;
        let st_u = eval_expr_exact(st_u_v, op_defs)?;
        let st_rhs = eval_expr_exact(st_rhs_v, op_defs)?;
        let mut ok = false;
        for step in &rec.steps {
            let rule = step.get("rule").and_then(|v| v.as_str());
            if matches!(rule, Some("LIMIT_EVAL") | Some("POLY_EQ")) {
                let s_lhs = eval_expr_exact(&step["lhs"], op_defs)?;
                let s_rhs = eval_expr_exact(&step["rhs"], op_defs)?;
                if s_lhs.eq_exact(&st_u)? && s_rhs.eq_exact(&st_rhs)? {
                    ok = true;
                    break;
                }
            }
        }
        if !ok {
            return Err("statement {unified_expr, rhs} not established by any step".to_string());
        }
        matched_schemas += 1;
    }

    // Schema 3: op_id / law_kind
    if st.contains_key("op_id") || st.contains_key("law_kind") {
        let op_id_v = st.get("op_id").ok_or("schema 3 missing statement.op_id")?;
        let law_kind_v = st
            .get("law_kind")
            .ok_or("schema 3 missing statement.law_kind")?;
        let law_kind = law_kind_v
            .as_str()
            .ok_or("statement.law_kind must be string")?;
        if law_kind == "pow" {
            if st.get("formula").and_then(|v| v.as_str()) != Some("n * A^(n-1) * op(A)") {
                return Err("pow law requires formula == 'n * A^(n-1) * op(A)'".to_string());
            }
            let ok = rec.steps.iter().any(|step| {
                step.get("rule").and_then(|v| v.as_str()) == Some("INDUCTION_POWER_PROOF")
                    && step.get("op_id") == Some(op_id_v)
            });
            if !ok {
                return Err("pow law not established by INDUCTION_POWER_PROOF".to_string());
            }
        } else {
            let st_rhs_v = st.get("rhs").ok_or("affine law statement missing rhs")?;
            let st_rhs = eval_expr_exact(st_rhs_v, op_defs)?;
            let mut ok = false;
            for step in &rec.steps {
                if step.get("rule").and_then(|v| v.as_str()) == Some("AFFINE_LAW_PROOF")
                    && step.get("op_id") == Some(op_id_v)
                    && step.get("law_kind") == Some(law_kind_v)
                {
                    let claimed = eval_expr_exact(&step["claimed_rhs"], op_defs)?;
                    if claimed.eq_exact(&st_rhs)? {
                        ok = true;
                        break;
                    }
                }
            }
            if !ok {
                return Err("affine law statement not established by AFFINE_LAW_PROOF".to_string());
            }
        }
        matched_schemas += 1;
    }

    // Schema 4: opt_kind / x_star / opt_value
    if st.contains_key("opt_kind") || st.contains_key("x_star") || st.contains_key("opt_value") {
        let ok_v = st
            .get("opt_kind")
            .ok_or("schema 4 missing statement.opt_kind")?;
        let xs_v = st.get("x_star").ok_or("schema 4 missing statement.x_star")?;
        let ov_v = st
            .get("opt_value")
            .ok_or("schema 4 missing statement.opt_value")?;
        let st_x = parse_exact_rational(xs_v)?;
        let st_v = parse_exact_rational(ov_v)?;
        let empty_ops = BTreeMap::new();
        let st_obj = match st.get("objective") {
            Some(o) => Some(eval_expr_exact(o, &empty_ops)?),
            None => None,
        };
        let st_dc = match st.get("domain_constraints") {
            Some(dc) => Some(parse_domain_constraints(dc)?),
            None => None,
        };
        let mut ok = false;
        for step in &rec.steps {
            let rule = step.get("rule").and_then(|v| v.as_str());
            if !matches!(rule, Some("LOCAL_EXTREMUM_CERT") | Some("GLOBAL_SOS_CERT")) {
                continue;
            }
            if step.get("opt_kind") != Some(ok_v) {
                continue;
            }
            if parse_exact_rational(&step["x_star"])? != st_x {
                continue;
            }
            if parse_exact_rational(&step["opt_value"])? != st_v {
                continue;
            }
            if let Some(ref obj_rf) = st_obj {
                let s_obj = eval_expr_exact(&step["objective"], &empty_ops)?;
                if !s_obj.eq_exact(obj_rf)? {
                    continue;
                }
            }
            if let Some(ref dc_norm) = st_dc {
                match step.get("domain_constraints") {
                    Some(s_dc_val) => {
                        if &parse_domain_constraints(s_dc_val)? != dc_norm {
                            continue;
                        }
                    }
                    None => continue,
                }
            }
            ok = true;
            break;
        }
        if !ok {
            return Err(
                "extremum statement not established by LOCAL_EXTREMUM_CERT or GLOBAL_SOS_CERT"
                    .to_string(),
            );
        }
        matched_schemas += 1;
    }

    // Schema 5: relation == NON_DEGENERATION
    if st.get("relation").and_then(|v| v.as_str()) == Some("NON_DEGENERATION") {
        let matched = rec.steps.iter().any(|step| {
            if step.get("rule").and_then(|v| v.as_str()) != Some("TENSOR_NON_DEGEN_BRIDGE") {
                return false;
            }
            let ok_bounds = st.get("ub").and_then(|v| v.as_int()).is_some()
                && st.get("ub") == step.get("src_border_ub")
                && st.get("lb").and_then(|v| v.as_int()).is_some()
                && st.get("lb") == step.get("dst_border_lb");
            let ok_src = match st.get("src") {
                Some(v) => step.get("src_name") == Some(v),
                None => true,
            };
            let ok_dst = match st.get("dst") {
                Some(v) => step.get("dst_name") == Some(v),
                None => true,
            };
            ok_bounds && ok_src && ok_dst
        });
        if !matched {
            return Err(
                "NON_DEGENERATION statement not established by TENSOR_NON_DEGEN_BRIDGE".to_string(),
            );
        }
        matched_schemas += 1;
    }

    // Schema 6: w1 / w2
    if st.contains_key("w1") || st.contains_key("w2") {
        let w1_v = st.get("w1").ok_or("schema 6 missing statement.w1")?;
        let w2_v = st.get("w2").ok_or("schema 6 missing statement.w2")?;
        let st_w1 = parse_world(w1_v)?;
        let st_w2 = parse_world(w2_v)?;
        let mut ok = false;
        for step in &rec.steps {
            if step.get("rule").and_then(|v| v.as_str()) != Some("TWO_WORLDS_SPLIT") {
                continue;
            }
            let s_w1 = parse_world(&step["world_1"])?;
            let s_w2 = parse_world(&step["world_2"])?;
            if s_w1 != st_w1 || s_w2 != st_w2 {
                continue;
            }
            if let Some(e1) = st.get("expected_w1") {
                if !values_equal_bool_or_rat(e1, &step["expected_w1"])? {
                    continue;
                }
            }
            if let Some(e2) = st.get("expected_w2") {
                if !values_equal_bool_or_rat(e2, &step["expected_w2"])? {
                    continue;
                }
            }
            ok = true;
            break;
        }
        if !ok {
            return Err("statement {w1, w2} not established by TWO_WORLDS_SPLIT".to_string());
        }
        matched_schemas += 1;
    }

    // Schema 7: universe_size / hitting_set_size / min_hitting_set_exact
    if st.contains_key("universe_size")
        || st.contains_key("hitting_set_size")
        || st.contains_key("min_hitting_set_exact")
    {
        let u_size = st
            .get("universe_size")
            .and_then(|v| v.as_usize())
            .ok_or("schema 7 requires exact int statement.universe_size")?;
        let hs_size = st
            .get("hitting_set_size")
            .and_then(|v| v.as_usize())
            .ok_or("schema 7 requires exact int statement.hitting_set_size")?;

        let mut matching_suff_clauses: Vec<BTreeSet<u64>> = Vec::new();
        for step in &rec.steps {
            if step.get("rule").and_then(|v| v.as_str()) != Some("FINITE_HITTING_SET_CERT")
                || step.get("mode").and_then(|v| v.as_str()) != Some("SUFFICIENCY")
            {
                continue;
            }
            if step.get("universe_size").and_then(|v| v.as_usize()) != Some(u_size) {
                continue;
            }
            let sel_len = step
                .get("selected")
                .and_then(|v| v.as_array())
                .map(|a| a.len());
            if sel_len != Some(hs_size) {
                continue;
            }
            if let Some(st_sel) = st.get("selected") {
                if step.get("selected") != Some(st_sel) {
                    continue;
                }
            }
            let masks: BTreeSet<u64> = parse_clause_masks(&step["clauses"], u_size)?
                .into_iter()
                .collect();
            matching_suff_clauses.push(masks);
        }
        if matching_suff_clauses.is_empty() {
            return Err("hitting set statement not established by SUFFICIENCY step".to_string());
        }

        if let Some(min_exact_v) = st.get("min_hitting_set_exact") {
            let min_exact = min_exact_v
                .as_usize()
                .ok_or("min_hitting_set_exact must be exact int")?;
            if min_exact != hs_size || hs_size < 1 {
                return Err("min_hitting_set_exact must equal hitting_set_size >= 1".to_string());
            }
            let mut matched_unsat = false;
            for step in &rec.steps {
                if step.get("rule").and_then(|v| v.as_str()) != Some("FINITE_HITTING_SET_CERT")
                    || step.get("mode").and_then(|v| v.as_str()) != Some("UNSAT_REFUTATION_TREE")
                {
                    continue;
                }
                if step.get("universe_size").and_then(|v| v.as_usize()) != Some(u_size) {
                    continue;
                }
                if step.get("max_size").and_then(|v| v.as_usize()) != Some(hs_size - 1) {
                    continue;
                }
                let unsat_masks: BTreeSet<u64> = parse_clause_masks(&step["clauses"], u_size)?
                    .into_iter()
                    .collect();
                if matching_suff_clauses
                    .iter()
                    .any(|suff_set| unsat_masks.is_subset(suff_set))
                {
                    matched_unsat = true;
                    break;
                }
            }
            if !matched_unsat {
                return Err(
                    "min_hitting_set_exact requires matching UNSAT_REFUTATION_TREE with clauses subset of SUFFICIENCY"
                        .to_string(),
                );
            }
        }
        matched_schemas += 1;
    }

    if matched_schemas != 1 {
        return Err(format!(
            "claim statement must match exclusively 1 conclusion schema (matched {})",
            matched_schemas
        ));
    }
    Ok(())
}

fn values_equal_bool_or_rat(a: &JsonValue, b: &JsonValue) -> Result<bool, String> {
    if let (Some(ba), Some(bb)) = (a.as_bool(), b.as_bool()) {
        return Ok(ba == bb);
    }
    if a.as_bool().is_some() || b.as_bool().is_some() {
        return Ok(false);
    }
    let ra = parse_exact_rational(a)?;
    let rb = parse_exact_rational(b)?;
    Ok(ra == rb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::{parse_canonical_json, parse_json};

    #[test]
    fn expr_depth_and_nodes_iterative() {
        let mut e = expr_var("x");
        for _ in 0..31 {
            e = expr_pow(e, 1);
        }
        assert!(validate_expr(&e, false).is_ok());
        let too_deep = expr_pow(e, 1);
        assert!(validate_expr(&too_deep, false).is_err());
    }

    #[test]
    fn hitting_set_unsat_iterative_check() {
        let step_json = br#"{"clauses":[[0],[1]],"max_size":1,"mode":"UNSAT_REFUTATION_TREE","rule":"FINITE_HITTING_SET_CERT","tree":[0,1],"universe_size":2}"#;
        let val = parse_canonical_json(step_json).unwrap();
        let map = val.as_object().unwrap();
        assert!(verify_finite_hitting_set_cert(map).is_ok());

        let bad_json = br#"{"clauses":[[0],[1]],"max_size":1,"mode":"UNSAT_REFUTATION_TREE","rule":"FINITE_HITTING_SET_CERT","tree":[0],"universe_size":2}"#;
        let bad_val = parse_canonical_json(bad_json).unwrap();
        assert!(verify_finite_hitting_set_cert(bad_val.as_object().unwrap()).is_err());
    }

    #[test]
    fn border_apolarity_concise_3x3x3() {
        let t = SparseTensor {
            shape: vec![3, 3, 3],
            entries: vec![
                (vec![0, 0, 0], BigRat::one()),
                (vec![0, 1, 1], BigRat::one()),
                (vec![0, 2, 2], BigRat::one()),
                (vec![1, 0, 1], BigRat::one()),
                (vec![2, 1, 2], BigRat::one()),
            ],
        };
        assert_eq!(verify_border_apolarity_min_plus_one(&t).unwrap(), 4);

        let w2 = SparseTensor {
            shape: vec![2, 2, 2],
            entries: vec![
                (vec![0, 0, 1], BigRat::one()),
                (vec![0, 1, 0], BigRat::one()),
                (vec![1, 0, 0], BigRat::one()),
            ],
        };
        assert!(verify_border_apolarity_min_plus_one(&w2).is_err());
        assert_eq!(compute_koszul_lb_3d(&w2).unwrap(), 2);
    }

    #[test]
    fn debruijn_alpha_equivalence_and_universe_64() {
        let e1 = parse_canonical_json(
            br#"{"body":{"args":[{"name":"h","op":"var"},{"op":"const","val":1}],"op":"add"},"op":"lim","target":{"op":"const","val":0},"var":"h"}"#,
        )
        .unwrap();
        let e2 = parse_canonical_json(
            br#"{"body":{"args":[{"name":"eps","op":"var"},{"op":"const","val":1}],"op":"add"},"op":"lim","target":{"op":"const","val":0},"var":"eps"}"#,
        )
        .unwrap();
        assert_eq!(debruijn_canonical(&e1).unwrap(), debruijn_canonical(&e2).unwrap());

        let step64 = parse_canonical_json(
            br#"{"clauses":[[0,63]],"mode":"SUFFICIENCY","rule":"FINITE_HITTING_SET_CERT","selected":[63],"universe_size":64}"#,
        )
        .unwrap();
        assert!(verify_finite_hitting_set_cert(step64.as_object().unwrap()).is_ok());
    }

    #[test]
    fn exponential_macro_dag_dos_blocked_by_shared_budget() {
        // Build a DAG of 10 macros: m0(x) = x + x, m_{i+1}(x) = m_i(x) + m_i(x).
        // Calling m9(x) would expand 2^10 - 1 = 1023 calls if fuel were forked per branch,
        // but shared budget of 64 expansions rejects it immediately.
        let mut op_defs = BTreeMap::new();
        let m0_json = parse_json(
            br#"{"op_id":"m0","kind":"MACRO_SCHEMA","params":["x"],"body":{"op":"add","args":[{"op":"hole","idx":0},{"op":"hole","idx":0}]}}"#,
        )
        .unwrap();
        op_defs.insert("m0".to_string(), OperatorDef::from_json(&m0_json).unwrap());
        for i in 1..10 {
            let prev = format!("m{}", i - 1);
            let cur = format!("m{}", i);
            let s = format!(
                r#"{{"op_id":"{}","kind":"MACRO_SCHEMA","params":["x"],"body":{{"op":"add","args":[{{"op":"call","name":"{}","args":[{{"op":"hole","idx":0}}]}},{{"op":"call","name":"{}","args":[{{"op":"hole","idx":0}}]}}]}}}}"#,
                cur, prev, prev
            );
            let val = parse_json(s.as_bytes()).unwrap();
            op_defs.insert(cur, OperatorDef::from_json(&val).unwrap());
        }
        let call_m9 = expr_call("m9", vec![expr_var("x")]);
        let err = eval_expr_exact(&call_m9, &op_defs).unwrap_err();
        assert!(err.contains("expansion budget"), "unexpected error: {}", err);
    }

    #[test]
    fn subst_and_instantiate_incremental_node_cap() {
        // Build balanced depth-7 tree (127 nodes) for repl, and depth-6 template with 32 leaves
        // (32 * 127 = 4064 > MAX_EXPR_AST_NODES = 2048). Must fail closed incrementally.
        let mut balanced = expr_var("y");
        for _ in 0..6 {
            balanced = expr_bin("add", balanced.clone(), balanced);
        }
        assert_eq!(expr_size(&balanced), 127);

        let mut tmpl_var = expr_var("x");
        let mut tmpl_hole = parse_json(br#"{"op":"hole","idx":0}"#).unwrap();
        for _ in 0..5 {
            tmpl_var = expr_bin("add", tmpl_var.clone(), tmpl_var);
            tmpl_hole = expr_bin("add", tmpl_hole.clone(), tmpl_hole);
        }
        assert!(subst_expr(&tmpl_var, "x", &balanced).is_err());
        assert!(instantiate_holes(&tmpl_hole, &[balanced]).is_err());
    }

    #[test]
    fn reject_macro_free_vars_and_bad_param_binder() {
        let open_macro = parse_json(
            br#"{"op_id":"bad_open","kind":"MACRO_SCHEMA","params":["x"],"body":{"op":"add","args":[{"op":"hole","idx":0},{"op":"var","name":"z"}]}}"#,
        )
        .unwrap();
        assert!(OperatorDef::from_json(&open_macro).is_err());

        let bad_dual_arity = parse_json(
            br#"{"op_id":"bad_dual","kind":"ALGEBRA_EXTENSION","params":["x"],"extension_spec":{"extension_kind":"DUAL_RING_Q_EPS2"}}"#,
        )
        .unwrap();
        assert!(OperatorDef::from_json(&bad_dual_arity).is_err());

        let bad_param = parse_json(
            br#"{"op":"subst","var":"__param_+0","body":{"op":"hole","idx":0},"repl":{"op":"const","val":1}}"#,
        )
        .unwrap();
        assert!(instantiate_holes(&bad_param, &[expr_var("x")]).is_err());
    }

    #[test]
    fn reject_induction_obligation_and_conclusion_shadowing() {
        // 1. INDUCTION_POWER_PROOF referencing an OBLIGATION record must be rejected.
        let mut op_defs = BTreeMap::new();
        let d_macro = parse_json(
            br#"{"op_id":"op:D","kind":"MACRO_SCHEMA","params":["f","x"],"body":{"op":"lim","var":"h","target":{"op":"const","val":0},"body":{"op":"div","args":[{"op":"sub","args":[{"op":"subst","var":"__param_1","body":{"op":"hole","idx":0},"repl":{"op":"add","args":[{"op":"hole","idx":1},{"op":"var","name":"h"}]}},{"op":"hole","idx":0}]},{"op":"var","name":"h"}]}}}"#,
        )
        .unwrap();
        op_defs.insert(
            "op:D".to_string(),
            OperatorDef::from_json(&d_macro).unwrap(),
        );

        let fake_prod = KnowledgeRecord {
            record_id: "obl:mul".to_string(),
            kind: "OBLIGATION".to_string(),
            title: "Unproved obligation".to_string(),
            assumptions: vec![],
            uses: vec![],
            statement: parse_json(
                br#"{"op_id":"op:D","law_kind":"mul","rhs":{"op":"add","args":[{"op":"mul","args":[{"op":"var","name":"LA"},{"op":"var","name":"B0"}]},{"op":"mul","args":[{"op":"var","name":"A0"},{"op":"var","name":"LB"}]}]}}"#,
            )
            .unwrap()
            .as_object()
            .unwrap()
            .clone(),
            steps: vec![],
            metadata: BTreeMap::new(),
            operator_def: None,
        };
        let mut direct_uses = BTreeMap::new();
        direct_uses.insert("obl:mul".to_string(), &fake_prod);
        let ind_step = parse_json(
            br#"{"rule":"INDUCTION_POWER_PROOF","op_id":"op:D","product_lemma_id":"obl:mul","base_rhs":{"op":"var","name":"LA"},"step_lhs":{"op":"add","args":[{"op":"mul","args":[{"op":"var","name":"LA"},{"op":"var","name":"Ak"}]},{"op":"mul","args":[{"op":"mul","args":[{"op":"mul","args":[{"op":"var","name":"A0"},{"op":"var","name":"k"}]},{"op":"var","name":"Akm1"}]},{"op":"var","name":"LA"}]}]},"step_rhs":{"op":"mul","args":[{"op":"mul","args":[{"op":"add","args":[{"op":"var","name":"k"},{"op":"const","val":1}]},{"op":"var","name":"Ak"}]},{"op":"var","name":"LA"}]}}"#,
        )
        .unwrap();
        assert!(verify_induction_power_proof(
            ind_step.as_object().unwrap(),
            &op_defs,
            &direct_uses
        )
        .is_err());

        // 2. Conclusion shadowing mixing trivial 1==1 with unproved NON_DEGENERATION must fail.
        let shadow_rec = KnowledgeRecord {
            record_id: "lem:shadow".to_string(),
            kind: "LEMMA".to_string(),
            title: "Shadow".to_string(),
            assumptions: vec![],
            uses: vec![],
            statement: parse_json(
                br#"{"lhs":{"op":"const","val":1},"rhs":{"op":"const","val":1},"relation":"NON_DEGENERATION","ub":2,"lb":4}"#,
            )
            .unwrap()
            .as_object()
            .unwrap()
            .clone(),
            steps: vec![parse_json(
                br#"{"rule":"POLY_EQ","lhs":{"op":"const","val":1},"rhs":{"op":"const","val":1}}"#,
            )
            .unwrap()
            .as_object()
            .unwrap()
            .clone()],
            metadata: BTreeMap::new(),
            operator_def: None,
        };
        assert!(verify_record_conclusion_binding(&shadow_rec, &BTreeMap::new()).is_err());
    }

    #[test]
    fn reject_local_extremum_ext_h_collision_and_dup_stencil_offsets() {
        // q_witness smuggling internal variable `__ext_h` must be rejected before rename.
        let bad_ext = parse_json(
            br#"{"rule":"LOCAL_EXTREMUM_CERT","objective":{"op":"add","args":[{"op":"pow","base":{"op":"var","name":"x"},"exp":2},{"op":"pow","base":{"op":"var","name":"x"},"exp":3}]},"var":"x","x_star":0,"opt_kind":"min","opt_value":0,"even_order_k":1,"q_witness":{"op":"add","args":[{"op":"const","val":1},{"op":"var","name":"__ext_h"}]}}"#,
        )
        .unwrap();
        assert!(verify_local_extremum_cert(bad_ext.as_object().unwrap()).is_err());

        // Duplicate or zero stencil offsets must be rejected.
        let dup_stencil = parse_json(
            br#"{"rule":"INEXPRESSIBILITY_CERT","mode":"FINITE_STENCIL_INVARIANCE","base_generators":["const","eval_stencil"],"x0":0,"stencil_offsets":[1,1],"witness_f1":{"op":"const","val":0},"witness_f2":{"op":"mul","args":[{"op":"var","name":"x"},{"op":"sub","args":[{"op":"var","name":"x"},{"op":"const","val":1}]}]},"var":"x"}"#,
        )
        .unwrap();
        assert!(verify_inexpressibility_cert(dup_stencil.as_object().unwrap()).is_err());

        let zero_stencil = parse_json(
            br#"{"rule":"INEXPRESSIBILITY_CERT","mode":"FINITE_STENCIL_INVARIANCE","base_generators":["const","eval_stencil"],"x0":0,"stencil_offsets":[0,1],"witness_f1":{"op":"const","val":0},"witness_f2":{"op":"mul","args":[{"op":"var","name":"x"},{"op":"sub","args":[{"op":"var","name":"x"},{"op":"const","val":1}]}]},"var":"x"}"#,
        )
        .unwrap();
        assert!(verify_inexpressibility_cert(zero_stencil.as_object().unwrap()).is_err());
    }

    #[test]
    fn linear_adversary_d3_kernel_direction_soundness() {
        // d = 3, predicate: x0 == 0 && x1 == 0 && x2 == 0.
        // Valid kernel-proportional adversary: w1 = (0,0,0), w2 = (u0, u1, u2).
        // On each branch with u_k != 0: w1 - w2 = -u is proportional to u, and w2 violates clause k.
        let valid_d3 = parse_json(
            br#"{
                "rule": "MEASUREMENT_OPTIMALITY_CERT",
                "mode": "LINEAR_ADVERSARY_LB",
                "catalog_ids": ["p0"],
                "proposed_id": "p_full",
                "proposed_cost": 3,
                "param_vars": ["x0", "x1", "x2"],
                "kernel_vars": ["u0", "u1", "u2"],
                "target_predicate": {
                    "predicate": "CONJUNCTION",
                    "clauses": [
                        {"lhs": {"op": "var", "name": "x0"}, "rel": "eq", "rhs": {"op": "const", "val": 0}},
                        {"lhs": {"op": "var", "name": "x1"}, "rel": "eq", "rhs": {"op": "const", "val": 0}},
                        {"lhs": {"op": "var", "name": "x2"}, "rel": "eq", "rhs": {"op": "const", "val": 0}}
                    ]
                },
                "probe_matrix": [[1,0,0],[0,1,0],[0,0,1]],
                "probe_matrix_inv": [[1,0,0],[0,1,0],[0,0,1]],
                "adversary_branches": [
                    {
                        "zero_vars": [],
                        "nonzero_vars": ["u0"],
                        "w1": {"x0": {"op":"const","val":0}, "x1": {"op":"const","val":0}, "x2": {"op":"const","val":0}},
                        "w2": {"x0": {"op":"var","name":"u0"}, "x1": {"op":"var","name":"u1"}, "x2": {"op":"var","name":"u2"}},
                        "violated_clause_index": 0
                    },
                    {
                        "zero_vars": ["u0"],
                        "nonzero_vars": ["u1"],
                        "w1": {"x0": {"op":"const","val":0}, "x1": {"op":"const","val":0}, "x2": {"op":"const","val":0}},
                        "w2": {"x0": {"op":"const","val":0}, "x1": {"op":"var","name":"u1"}, "x2": {"op":"var","name":"u2"}},
                        "violated_clause_index": 1
                    },
                    {
                        "zero_vars": ["u0", "u1"],
                        "nonzero_vars": ["u2"],
                        "w1": {"x0": {"op":"const","val":0}, "x1": {"op":"const","val":0}, "x2": {"op":"const","val":0}},
                        "w2": {"x0": {"op":"const","val":0}, "x1": {"op":"const","val":0}, "x2": {"op":"var","name":"u2"}},
                        "violated_clause_index": 2
                    }
                ]
            }"#,
        )
        .unwrap();
        assert!(verify_linear_adversary_lb(valid_d3.as_object().unwrap()).is_ok());

        // Non-proportional w2 (orthogonal to a single row, NOT proportional to u) must be REJECTED!
        let bad_d3 = parse_json(
            br#"{
                "rule": "MEASUREMENT_OPTIMALITY_CERT",
                "mode": "LINEAR_ADVERSARY_LB",
                "catalog_ids": ["p0"],
                "proposed_id": "p_full",
                "proposed_cost": 3,
                "param_vars": ["x0", "x1", "x2"],
                "kernel_vars": ["u0", "u1", "u2"],
                "target_predicate": {
                    "predicate": "CONJUNCTION",
                    "clauses": [
                        {"lhs": {"op": "var", "name": "x0"}, "rel": "eq", "rhs": {"op": "const", "val": 0}},
                        {"lhs": {"op": "var", "name": "x1"}, "rel": "eq", "rhs": {"op": "const", "val": 0}},
                        {"lhs": {"op": "var", "name": "x2"}, "rel": "eq", "rhs": {"op": "const", "val": 0}}
                    ]
                },
                "probe_matrix": [[1,0,0],[0,1,0],[0,0,1]],
                "probe_matrix_inv": [[1,0,0],[0,1,0],[0,0,1]],
                "adversary_branches": [
                    {
                        "zero_vars": [],
                        "nonzero_vars": ["u0"],
                        "w1": {"x0": {"op":"const","val":0}, "x1": {"op":"const","val":0}, "x2": {"op":"const","val":0}},
                        "w2": {"x0": {"op":"var","name":"u0"}, "x1": {"op":"const","val":0}, "x2": {"op":"const","val":0}},
                        "violated_clause_index": 0
                    },
                    {
                        "zero_vars": ["u0"],
                        "nonzero_vars": ["u1"],
                        "w1": {"x0": {"op":"const","val":0}, "x1": {"op":"const","val":0}, "x2": {"op":"const","val":0}},
                        "w2": {"x0": {"op":"const","val":0}, "x1": {"op":"var","name":"u1"}, "x2": {"op":"var","name":"u2"}},
                        "violated_clause_index": 1
                    },
                    {
                        "zero_vars": ["u0", "u1"],
                        "nonzero_vars": ["u2"],
                        "w1": {"x0": {"op":"const","val":0}, "x1": {"op":"const","val":0}, "x2": {"op":"const","val":0}},
                        "w2": {"x0": {"op":"const","val":0}, "x1": {"op":"const","val":0}, "x2": {"op":"var","name":"u2"}},
                        "violated_clause_index": 2
                    }
                ]
            }"#,
        )
        .unwrap();
        assert!(verify_linear_adversary_lb(bad_d3.as_object().unwrap()).is_err());
    }

    #[test]
    fn reject_impossibility_shadowing_and_malformed_axiom_expr() {
        // 1. IMPOSSIBILITY conclusion shadowing: valid FINITE_STENCIL_INVARIANCE mixed with
        //    unproved UNSAT_REFUTATION_TREE or KOSZUL_RANK_INVARIANCE or stray universe_size keys.
        let valid_stencil_step = parse_json(
            br#"{"rule":"INEXPRESSIBILITY_CERT","mode":"FINITE_STENCIL_INVARIANCE","base_generators":["const","eval_stencil"],"x0":0,"stencil_offsets":[1],"witness_f1":{"op":"const","val":0},"witness_f2":{"op":"mul","args":[{"op":"var","name":"x"},{"op":"sub","args":[{"op":"var","name":"x"},{"op":"const","val":1}]}]},"var":"x"}"#,
        )
        .unwrap()
        .as_object()
        .unwrap()
        .clone();

        for bad_stmt_bytes in [
            br#"{"stencil_size":2,"inexpressible":true,"universe_size":4,"max_size":1,"infeasible":true}"#.as_slice(),
            br#"{"stencil_size":2,"inexpressible":true,"koszul_lb":3,"ub_a":3,"extended_lb":4}"#.as_slice(),
            br#"{"stencil_size":2,"inexpressible":true,"universe_size":4}"#.as_slice(),
            br#"{"universe_size":4}"#.as_slice(),
        ] {
            let imp_rec = KnowledgeRecord {
                record_id: "imp:shadow".to_string(),
                kind: "IMPOSSIBILITY".to_string(),
                title: "Shadowed impossibility".to_string(),
                assumptions: vec![],
                uses: vec![],
                statement: parse_json(bad_stmt_bytes)
                    .unwrap()
                    .as_object()
                    .unwrap()
                    .clone(),
                steps: vec![valid_stencil_step.clone()],
                metadata: BTreeMap::new(),
                operator_def: None,
            };
            assert!(verify_record_conclusion_binding(&imp_rec, &BTreeMap::new()).is_err());
        }

        // 2. AXIOM containing malformed Expr-shaped dict {"op":"const","val":1,"extra":2}
        //    must be rejected by normalize_exprs (structural_sha256), count_expr_nodes (mdl_cost),
        //    and verify_knowledge_base.
        let bad_axiom = KnowledgeRecord {
            record_id: "ax:bad_expr".to_string(),
            kind: "AXIOM".to_string(),
            title: "Malformed expr axiom".to_string(),
            assumptions: vec![],
            uses: vec![],
            statement: parse_json(br#"{"lhs":{"op":"const","val":1,"extra":2}}"#)
                .unwrap()
                .as_object()
                .unwrap()
                .clone(),
            steps: vec![],
            metadata: BTreeMap::new(),
            operator_def: None,
        };
        assert!(bad_axiom.structural_sha256().is_err());
        assert!(bad_axiom.mdl_cost().is_err());
        assert!(verify_knowledge_base(&[bad_axiom]).is_err());
    }

    fn t_const(v: i64) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("op".to_string(), JsonValue::Str("const".to_string()));
        m.insert("val".to_string(), JsonValue::Int(BigInt::from_i64(v)));
        JsonValue::Object(m)
    }

    fn t_hole(idx: usize) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("op".to_string(), JsonValue::Str("hole".to_string()));
        m.insert("idx".to_string(), JsonValue::Int(BigInt::from_usize(idx)));
        JsonValue::Object(m)
    }

    fn t_subst(var: &str, body: JsonValue, repl: JsonValue) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("op".to_string(), JsonValue::Str("subst".to_string()));
        m.insert("var".to_string(), JsonValue::Str(var.to_string()));
        m.insert("body".to_string(), body);
        m.insert("repl".to_string(), repl);
        JsonValue::Object(m)
    }

    fn t_lim(var: &str, target: JsonValue, body: JsonValue) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("op".to_string(), JsonValue::Str("lim".to_string()));
        m.insert("var".to_string(), JsonValue::Str(var.to_string()));
        m.insert("target".to_string(), target);
        m.insert("body".to_string(), body);
        JsonValue::Object(m)
    }

    fn t_f_at(point: JsonValue) -> JsonValue {
        t_subst("__param_1", t_hole(0), point)
    }

    fn t_f_shift(delta: JsonValue) -> JsonValue {
        t_f_at(expr_bin("add", t_hole(1), delta))
    }

    fn t_macro_2(op_id: &str, body: JsonValue) -> OperatorDef {
        let mut m = BTreeMap::new();
        m.insert("op_id".to_string(), JsonValue::Str(op_id.to_string()));
        m.insert("kind".to_string(), JsonValue::Str("MACRO_SCHEMA".to_string()));
        m.insert(
            "params".to_string(),
            JsonValue::Array(vec![
                JsonValue::Str("f".to_string()),
                JsonValue::Str("x".to_string()),
            ]),
        );
        m.insert("body".to_string(), body);
        OperatorDef::from_json(&JsonValue::Object(m)).unwrap()
    }

    fn t_affine_step(op_id: &str, law_kind: &str, claimed_rhs: JsonValue) -> BTreeMap<String, JsonValue> {
        let mut m = BTreeMap::new();
        m.insert("rule".to_string(), JsonValue::Str("AFFINE_LAW_PROOF".to_string()));
        m.insert("op_id".to_string(), JsonValue::Str(op_id.to_string()));
        m.insert("law_kind".to_string(), JsonValue::Str(law_kind.to_string()));
        m.insert("claimed_rhs".to_string(), claimed_rhs);
        m
    }

    #[test]
    fn formal_2jet_accepts_valid_local_operators_and_laws() {
        let h = expr_var("h");

        // 1. Forward difference derivative
        let fwd_body = t_lim(
            "h",
            t_const(0),
            expr_bin("div", expr_bin("sub", t_f_shift(h.clone()), t_hole(0)), h.clone()),
        );
        let fwd_op = t_macro_2("op:D_fwd", fwd_body);
        let mut ops = BTreeMap::new();
        ops.insert("op:D_fwd".to_string(), fwd_op.clone());

        let jet_fwd = eval_formal_2jet_operator(&fwd_op, &ops).unwrap();
        assert!(jet_fwd.phi.eq_exact(&RatFunc::var(&jet_fwd.v_lf)).unwrap());

        // Verify all 9 AFFINE_LAW_PROOF laws on forward difference derivative.
        assert!(verify_affine_law_proof(&t_affine_step("op:D_fwd", "const", t_const(0)), &ops).is_ok());
        assert!(verify_affine_law_proof(&t_affine_step("op:D_fwd", "id", t_const(1)), &ops).is_ok());
        assert!(verify_affine_law_proof(&t_affine_step("op:D_fwd", "local_linear_approx", expr_var("LA")), &ops).is_ok());
        assert!(verify_affine_law_proof(
            &t_affine_step("op:D_fwd", "add", expr_bin("add", expr_var("LA"), expr_var("LB"))),
            &ops
        ).is_ok());
        assert!(verify_affine_law_proof(
            &t_affine_step("op:D_fwd", "sub", expr_bin("sub", expr_var("LA"), expr_var("LB"))),
            &ops
        ).is_ok());
        assert!(verify_affine_law_proof(
            &t_affine_step("op:D_fwd", "scale", expr_bin("mul", expr_var("C0"), expr_var("LA"))),
            &ops
        ).is_ok());
        let prod_rhs = expr_bin(
            "add",
            expr_bin("mul", expr_var("LA"), expr_var("B0")),
            expr_bin("mul", expr_var("A0"), expr_var("LB")),
        );
        assert!(verify_affine_law_proof(&t_affine_step("op:D_fwd", "mul", prod_rhs), &ops).is_ok());
        let div_rhs = expr_bin(
            "div",
            expr_bin(
                "sub",
                expr_bin("mul", expr_var("LA"), expr_var("B0")),
                expr_bin("mul", expr_var("A0"), expr_var("LB")),
            ),
            expr_pow(expr_var("B0"), 2),
        );
        assert!(verify_affine_law_proof(&t_affine_step("op:D_fwd", "div", div_rhs), &ops).is_ok());
        let chain_rhs = expr_bin("mul", expr_var("LF"), expr_var("LG"));
        assert!(verify_affine_law_proof(&t_affine_step("op:D_fwd", "chain", chain_rhs), &ops).is_ok());

        // 2. Backward difference derivative
        let bwd_body = t_lim(
            "h",
            t_const(0),
            expr_bin(
                "div",
                expr_bin("sub", t_hole(0), t_f_at(expr_bin("sub", t_hole(1), h.clone()))),
                h.clone(),
            ),
        );
        let bwd_op = t_macro_2("op:D_bwd", bwd_body);
        let jet_bwd = eval_formal_2jet_operator(&bwd_op, &ops).unwrap();
        assert!(jet_bwd.phi.eq_exact(&RatFunc::var(&jet_bwd.v_lf)).unwrap());

        // 3. Central difference derivative
        let cen_body = t_lim(
            "h",
            t_const(0),
            expr_bin(
                "div",
                expr_bin(
                    "sub",
                    t_f_shift(h.clone()),
                    t_f_at(expr_bin("sub", t_hole(1), h.clone())),
                ),
                expr_bin("mul", t_const(2), h.clone()),
            ),
        );
        let cen_op = t_macro_2("op:D_cen", cen_body);
        let jet_cen = eval_formal_2jet_operator(&cen_op, &ops).unwrap();
        assert!(jet_cen.phi.eq_exact(&RatFunc::var(&jet_cen.v_lf)).unwrap());

        // 4. 4th-order Richardson derivative: (-F(x+2h) + 8*F(x+h) - 8*F(x-h) + F(x-2h)) / (12*h)
        let two_h = expr_bin("mul", t_const(2), h.clone());
        let rich_num = expr_bin(
            "add",
            expr_bin(
                "sub",
                expr_bin(
                    "sub",
                    expr_bin("mul", t_const(8), t_f_shift(h.clone())),
                    t_f_shift(two_h.clone()),
                ),
                expr_bin("mul", t_const(8), t_f_at(expr_bin("sub", t_hole(1), h.clone()))),
            ),
            t_f_at(expr_bin("sub", t_hole(1), two_h.clone())),
        );
        let rich_body = t_lim(
            "h",
            t_const(0),
            expr_bin("div", rich_num, expr_bin("mul", t_const(12), h.clone())),
        );
        let rich_op = t_macro_2("op:D_rich4", rich_body);
        let jet_rich = eval_formal_2jet_operator(&rich_op, &ops).unwrap();
        assert!(jet_rich.phi.eq_exact(&RatFunc::var(&jet_rich.v_lf)).unwrap());

        // 5. lim(y -> x) derivative: (F(y) - F(x)) / (y - x)
        let lim_x_body = t_lim(
            "y",
            t_hole(1),
            expr_bin(
                "div",
                expr_bin("sub", t_f_at(expr_var("y")), t_hole(0)),
                expr_bin("sub", expr_var("y"), t_hole(1)),
            ),
        );
        let lim_x_op = t_macro_2("op:D_limx", lim_x_body);
        let jet_limx = eval_formal_2jet_operator(&lim_x_op, &ops).unwrap();
        assert!(jet_limx.phi.eq_exact(&RatFunc::var(&jet_limx.v_lf)).unwrap());

        // 6. 2nd-order central curvature: lim(h->0, (F(x+h) - 2*F(x) + F(x-h)) / h^2) == 2*RF
        let curv_num = expr_bin(
            "add",
            expr_bin(
                "sub",
                t_f_shift(h.clone()),
                expr_bin("mul", t_const(2), t_hole(0)),
            ),
            t_f_at(expr_bin("sub", t_hole(1), h.clone())),
        );
        let curv_body = t_lim(
            "h",
            t_const(0),
            expr_bin("div", curv_num, expr_pow(h.clone(), 2)),
        );
        let curv_op = t_macro_2("op:D2", curv_body);
        ops.insert("op:D2".to_string(), curv_op.clone());
        let jet_curv = eval_formal_2jet_operator(&curv_op, &ops).unwrap();
        let two_rf = RatFunc::from_rat(BigRat::from_i64(2))
            .mul(&RatFunc::var(&jet_curv.v_rf))
            .unwrap();
        assert!(jet_curv.phi.eq_exact(&two_rf).unwrap());
        assert!(verify_affine_law_proof(
            &t_affine_step("op:D2", "local_linear_approx", expr_bin("mul", t_const(2), expr_var("RA"))),
            &ops
        ).is_ok());
        // Leibniz 2nd-derivative rule: (A*B)'' = 2*(RA*B0 + LA*LB + A0*RB)
        let d2_mul_rhs = expr_bin(
            "mul",
            t_const(2),
            expr_bin(
                "add",
                expr_bin(
                    "add",
                    expr_bin("mul", expr_var("RA"), expr_var("B0")),
                    expr_bin("mul", expr_var("LA"), expr_var("LB")),
                ),
                expr_bin("mul", expr_var("A0"), expr_var("RB")),
            ),
        );
        assert!(verify_affine_law_proof(&t_affine_step("op:D2", "mul", d2_mul_rhs), &ops).is_ok());
        // Chain rule for 2nd derivative: (F o G)'' = 2*(LF*RG + RF*LG^2)
        let d2_chain_rhs = expr_bin(
            "mul",
            t_const(2),
            expr_bin(
                "add",
                expr_bin("mul", expr_var("LF"), expr_var("RG")),
                expr_bin("mul", expr_var("RF"), expr_pow(expr_var("LG"), 2)),
            ),
        );
        assert!(verify_affine_law_proof(&t_affine_step("op:D2", "chain", d2_chain_rhs), &ops).is_ok());

        // 6b. DUAL_EXTENSION_SOUNDNESS accepts op:D_fwd (phi == LF) and rejects op:D2 (phi == 2*RF)
        let dual_ext = OperatorDef::from_json(
            &parse_json(
                br#"{"op_id":"op:dual","kind":"ALGEBRA_EXTENSION","params":["f","x"],"extension_spec":{"extension_kind":"DUAL_RING_Q_EPS2"}}"#,
            )
            .unwrap(),
        )
        .unwrap();
        ops.insert("op:dual".to_string(), dual_ext);
        let dual_ok = parse_json(
            br#"{"rule":"DUAL_EXTENSION_SOUNDNESS","extension_op_id":"op:dual","reference_macro_op_id":"op:D_fwd","generators":["const","var","add","sub","mul","div","pow"]}"#,
        )
        .unwrap();
        assert!(verify_dual_extension_soundness(dual_ok.as_object().unwrap(), &ops).is_ok());
        let dual_d2 = parse_json(
            br#"{"rule":"DUAL_EXTENSION_SOUNDNESS","extension_op_id":"op:dual","reference_macro_op_id":"op:D2","generators":["const","var","add","sub","mul","div","pow"]}"#,
        )
        .unwrap();
        assert!(verify_dual_extension_soundness(dual_d2.as_object().unwrap(), &ops).is_err());

        // 7. Prefix collision avoidance: macro using `__j0_h` picks `__j1_` cleanly
        let coll_h = expr_var("__j0_h");
        let coll_body = t_lim(
            "__j0_h",
            t_const(0),
            expr_bin("div", expr_bin("sub", t_f_shift(coll_h.clone()), t_hole(0)), coll_h),
        );
        let coll_op = t_macro_2("op:D_coll", coll_body);
        let jet_coll = eval_formal_2jet_operator(&coll_op, &ops).unwrap();
        assert!(jet_coll.v_lf.starts_with("__j1_"));
        assert!(jet_coll.phi.eq_exact(&RatFunc::var(&jet_coll.v_lf)).unwrap());

        // 8. Concrete `const` and `id` laws ACCEPTED on non-local centered stencil,
        //    while universal `local_linear_approx` is REJECTED.
        let cen_stencil_body = expr_bin(
            "div",
            expr_bin(
                "sub",
                t_f_shift(t_const(1)),
                t_f_at(expr_bin("sub", t_hole(1), t_const(1))),
            ),
            t_const(2),
        );
        let cen_stencil_op = t_macro_2("op:S_cen", cen_stencil_body);
        ops.insert("op:S_cen".to_string(), cen_stencil_op);
        assert!(verify_affine_law_proof(&t_affine_step("op:S_cen", "const", t_const(0)), &ops).is_ok());
        assert!(verify_affine_law_proof(&t_affine_step("op:S_cen", "id", t_const(1)), &ops).is_ok());
        assert!(verify_affine_law_proof(
            &t_affine_step("op:S_cen", "local_linear_approx", expr_var("LA")),
            &ops
        ).is_err());
    }

    #[test]
    fn formal_2jet_rejects_nonlocal_stencils_poles_nesting_and_site_overflow() {
        let h = expr_var("h");
        let mut ops = BTreeMap::new();

        // Dual ring extension for DUAL_EXTENSION_SOUNDNESS checks
        let dual_ext = OperatorDef::from_json(
            &parse_json(
                br#"{"op_id":"op:dual","kind":"ALGEBRA_EXTENSION","params":["f","x"],"extension_spec":{"extension_kind":"DUAL_RING_Q_EPS2"}}"#,
            )
            .unwrap(),
        )
        .unwrap();
        ops.insert("op:dual".to_string(), dual_ext);

        // 1. 6-point central stencil (exact on degree <= 5 polynomials!):
        //    (45*F(x+1) - 45*F(x-1) - 9*F(x+2) + 9*F(x-2) + F(x+3) - F(x-3)) / 60
        let six_pt_num = expr_bin(
            "add",
            expr_bin(
                "sub",
                expr_bin(
                    "add",
                    expr_bin(
                        "sub",
                        expr_bin(
                            "sub",
                            expr_bin("mul", t_const(45), t_f_shift(t_const(1))),
                            expr_bin("mul", t_const(9), t_f_shift(t_const(2))),
                        ),
                        expr_bin("mul", t_const(45), t_f_at(expr_bin("sub", t_hole(1), t_const(1)))),
                    ),
                    expr_bin("mul", t_const(9), t_f_at(expr_bin("sub", t_hole(1), t_const(2)))),
                ),
                t_f_at(expr_bin("sub", t_hole(1), t_const(3))),
            ),
            t_f_shift(t_const(3)),
        );
        let six_pt_op = t_macro_2("op:S6", expr_bin("div", six_pt_num, t_const(60)));
        ops.insert("op:S6".to_string(), six_pt_op.clone());
        assert!(eval_formal_2jet_operator(&six_pt_op, &ops).is_err());

        let prod_rhs = expr_bin(
            "add",
            expr_bin("mul", expr_var("LA"), expr_var("B0")),
            expr_bin("mul", expr_var("A0"), expr_var("LB")),
        );
        assert!(verify_affine_law_proof(&t_affine_step("op:S6", "mul", prod_rhs), &ops).is_err());
        assert!(verify_affine_law_proof(
            &t_affine_step("op:S6", "local_linear_approx", expr_var("LA")),
            &ops
        ).is_err());

        let dual_step_bad = parse_json(
            br#"{"rule":"DUAL_EXTENSION_SOUNDNESS","extension_op_id":"op:dual","reference_macro_op_id":"op:S6","generators":["const","var","add","sub","mul","div","pow"]}"#,
        )
        .unwrap();
        assert!(verify_dual_extension_soundness(dual_step_bad.as_object().unwrap(), &ops).is_err());

        // 2. Hidden non-local pole: lim(h->0, (F(x+h) - F(x))/h + h*F(x+1))
        let fwd_q = expr_bin("div", expr_bin("sub", t_f_shift(h.clone()), t_hole(0)), h.clone());
        let hidden_nonlocal = t_macro_2(
            "op:bad_nonlocal",
            t_lim(
                "h",
                t_const(0),
                expr_bin("add", fwd_q.clone(), expr_bin("mul", h.clone(), t_f_shift(t_const(1)))),
            ),
        );
        assert!(eval_formal_2jet_operator(&hidden_nonlocal, &ops).is_err());

        // 3. Remainder-pole cancellation: lim(h->0, (F(x+h)-F(x))/h + h / (rem_probe - 5))
        //    where rem_probe = (F(x+2h) - 2*F(x+h) + 2*F(x-h) - F(x-2h)) / (2*h^3)
        let two_h = expr_bin("mul", t_const(2), h.clone());
        let rem_num = expr_bin(
            "sub",
            expr_bin(
                "add",
                expr_bin(
                    "sub",
                    t_f_shift(two_h.clone()),
                    expr_bin("mul", t_const(2), t_f_shift(h.clone())),
                ),
                expr_bin("mul", t_const(2), t_f_at(expr_bin("sub", t_hole(1), h.clone()))),
            ),
            t_f_at(expr_bin("sub", t_hole(1), two_h)),
        );
        let rem_probe = expr_bin("div", rem_num, expr_bin("mul", t_const(2), expr_pow(h.clone(), 3)));
        let rem_minus_5 = expr_bin("sub", rem_probe, t_const(5));

        let rem_cancel_op = t_macro_2(
            "op:bad_rem_cancel",
            t_lim(
                "h",
                t_const(0),
                expr_bin("add", fwd_q.clone(), expr_bin("div", h.clone(), rem_minus_5.clone())),
            ),
        );
        assert!(eval_formal_2jet_operator(&rem_cancel_op, &ops).is_err());

        // 4. Zero-numerator pole erasure via `div`: 0 / (rem_probe - 5)
        let zero_div_pole = t_macro_2(
            "op:bad_zero_div",
            t_lim(
                "h",
                t_const(0),
                expr_bin("add", fwd_q.clone(), expr_bin("div", t_const(0), rem_minus_5.clone())),
            ),
        );
        assert!(eval_formal_2jet_operator(&zero_div_pole, &ops).is_err());

        // 4b. Zero-numerator pole erasure via negative `pow`: 0 * (rem_probe - 5)^(-1)
        let zero_pow_pole = t_macro_2(
            "op:bad_zero_pow",
            t_lim(
                "h",
                t_const(0),
                expr_bin(
                    "add",
                    fwd_q.clone(),
                    expr_bin("mul", t_const(0), expr_pow(rem_minus_5, -1)),
                ),
            ),
        );
        assert!(eval_formal_2jet_operator(&zero_pow_pole, &ops).is_err());

        // 5. Nested F(F(x)) via subst(__param_1, hole(0), hole(0))
        let nested_f = t_macro_2("op:bad_nested", t_subst("__param_1", t_hole(0), t_hole(0)));
        assert!(eval_formal_2jet_operator(&nested_f, &ops).is_err());

        // 6. lim(h -> F(x), ...)
        let lim_f_target = t_macro_2("op:bad_lim_target", t_lim("h", t_hole(0), fwd_q.clone()));
        assert!(eval_formal_2jet_operator(&lim_f_target, &ops).is_err());

        // 7. > MAX_2JET_SITES (11 distinct nonzero evaluation sites) rejected,
        //    while 10 nonzero sites + delta=0 site accepted.
        let mut sum_11 = t_hole(0);
        for k in 1..=11i64 {
            sum_11 = expr_bin("add", sum_11, t_f_shift(expr_bin("mul", t_const(k), h.clone())));
        }
        let op_11 = t_macro_2(
            "op:bad_11sites",
            t_lim("h", t_const(0), expr_bin("mul", h.clone(), sum_11)),
        );
        assert!(eval_formal_2jet_operator(&op_11, &ops).is_err());

        let mut sum_10 = t_hole(0);
        for k in 1..=10i64 {
            sum_10 = expr_bin("add", sum_10, t_f_shift(expr_bin("mul", t_const(k), h.clone())));
        }
        let op_10 = t_macro_2(
            "op:ok_10sites",
            t_lim("h", t_const(0), expr_bin("mul", h.clone(), sum_10)),
        );
        let jet_10 = eval_formal_2jet_operator(&op_10, &ops).unwrap();
        assert!(jet_10.phi.is_zero());

        // 8. Calling ALGEBRA_EXTENSION inside MACRO_SCHEMA body rejected by 2-jet evaluator.
        let bad_ext_call = t_macro_2(
            "op:bad_ext_call",
            expr_call("op:dual", vec![t_hole(0), t_hole(1)]),
        );
        assert!(eval_formal_2jet_operator(&bad_ext_call, &ops).is_err());
    }
}
