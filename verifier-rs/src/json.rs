//! Strictly iterative, float-free canonical JSON parser and encoder.
//! Enforces MAX_JSON_DEPTH = 48, forbids floats/exponents/NaN/Infinity/duplicate keys,
//! and matches Python json.dumps(..., sort_keys=True, separators=(",", ":"), ensure_ascii=True).

use std::collections::BTreeMap;

use crate::bigint::BigInt;
use crate::sha256::{sha256, to_hex};

pub const MAX_JSON_DEPTH: usize = 48;
pub const MAX_JSON_INT_DIGITS: usize = 4300;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(BigInt),
    Str(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            JsonValue::Object(m) => Some(m),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_int(&self) -> Option<&BigInt> {
        match self {
            JsonValue::Int(i) => Some(i),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        self.as_int().and_then(|i| i.to_i64())
    }

    pub fn as_u64(&self) -> Option<u64> {
        self.as_int().and_then(|i| i.to_u64())
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_int().and_then(|i| i.to_usize())
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object().and_then(|m| m.get(key))
    }
}

enum Container {
    Array(Vec<JsonValue>),
    Object {
        map: BTreeMap<String, JsonValue>,
        pending_key: Option<String>,
    },
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum ParseState {
    ExpectValue,
    AfterValue,
}

/// Strictly iterative JSON parser (zero recursion).
/// Forbids floating-point numbers, exponents, NaN, Infinity, `-0`, leading zeros,
/// lone UTF-16 surrogates, duplicate object keys, and nesting beyond `MAX_JSON_DEPTH`.
pub fn parse_json(bytes: &[u8]) -> Result<JsonValue, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "invalid UTF-8 in JSON".to_string())?;
    let b = text.as_bytes();
    let mut pos: usize = 0;

    let mut stack: Vec<Container> = Vec::new();
    let mut state = ParseState::ExpectValue;
    let mut root: Option<JsonValue> = None;

    loop {
        skip_ws(b, &mut pos);
        match state {
            ParseState::ExpectValue => {
                if stack.len() > MAX_JSON_DEPTH {
                    return Err(format!("JSON nesting exceeds MAX_JSON_DEPTH ({})", MAX_JSON_DEPTH));
                }
                if pos >= b.len() {
                    return Err("unexpected end of JSON input".to_string());
                }
                match b[pos] {
                    b'[' => {
                        pos += 1;
                        skip_ws(b, &mut pos);
                        if pos < b.len() && b[pos] == b']' {
                            pos += 1;
                            let val = JsonValue::Array(Vec::new());
                            attach_value(&mut stack, &mut root, val)?;
                            state = ParseState::AfterValue;
                        } else {
                            if stack.len() + 1 > MAX_JSON_DEPTH {
                                return Err(format!(
                                    "JSON nesting exceeds MAX_JSON_DEPTH ({})",
                                    MAX_JSON_DEPTH
                                ));
                            }
                            stack.push(Container::Array(Vec::new()));
                            state = ParseState::ExpectValue;
                        }
                    }
                    b'{' => {
                        pos += 1;
                        skip_ws(b, &mut pos);
                        if pos < b.len() && b[pos] == b'}' {
                            pos += 1;
                            let val = JsonValue::Object(BTreeMap::new());
                            attach_value(&mut stack, &mut root, val)?;
                            state = ParseState::AfterValue;
                        } else {
                            if stack.len() + 1 > MAX_JSON_DEPTH {
                                return Err(format!(
                                    "JSON nesting exceeds MAX_JSON_DEPTH ({})",
                                    MAX_JSON_DEPTH
                                ));
                            }
                            if pos >= b.len() || b[pos] != b'"' {
                                return Err("expected string key in JSON object".to_string());
                            }
                            let key = parse_json_string(b, &mut pos)?;
                            skip_ws(b, &mut pos);
                            if pos >= b.len() || b[pos] != b':' {
                                return Err("expected ':' after JSON object key".to_string());
                            }
                            pos += 1;
                            stack.push(Container::Object {
                                map: BTreeMap::new(),
                                pending_key: Some(key),
                            });
                            state = ParseState::ExpectValue;
                        }
                    }
                    b'"' => {
                        let s = parse_json_string(b, &mut pos)?;
                        attach_value(&mut stack, &mut root, JsonValue::Str(s))?;
                        state = ParseState::AfterValue;
                    }
                    b't' => {
                        if b.get(pos..pos + 4) == Some(b"true") {
                            pos += 4;
                            attach_value(&mut stack, &mut root, JsonValue::Bool(true))?;
                            state = ParseState::AfterValue;
                        } else {
                            return Err("invalid JSON token starting with 't'".to_string());
                        }
                    }
                    b'f' => {
                        if b.get(pos..pos + 5) == Some(b"false") {
                            pos += 5;
                            attach_value(&mut stack, &mut root, JsonValue::Bool(false))?;
                            state = ParseState::AfterValue;
                        } else {
                            return Err("invalid JSON token starting with 'f'".to_string());
                        }
                    }
                    b'n' => {
                        if b.get(pos..pos + 4) == Some(b"null") {
                            pos += 4;
                            attach_value(&mut stack, &mut root, JsonValue::Null)?;
                            state = ParseState::AfterValue;
                        } else {
                            return Err("invalid JSON token starting with 'n'".to_string());
                        }
                    }
                    b'-' | b'0'..=b'9' => {
                        let iv = parse_json_int(b, &mut pos)?;
                        attach_value(&mut stack, &mut root, JsonValue::Int(iv))?;
                        state = ParseState::AfterValue;
                    }
                    other => {
                        return Err(format!("unexpected JSON byte 0x{:02x} at offset {}", other, pos));
                    }
                }
            }
            ParseState::AfterValue => {
                if stack.is_empty() {
                    if pos != b.len() {
                        return Err("trailing characters after JSON root value".to_string());
                    }
                    return root.ok_or_else(|| "empty JSON document".to_string());
                }
                if pos >= b.len() {
                    return Err("unterminated JSON container".to_string());
                }
                match stack.last_mut().unwrap() {
                    Container::Array(_) => match b[pos] {
                        b',' => {
                            pos += 1;
                            state = ParseState::ExpectValue;
                        }
                        b']' => {
                            pos += 1;
                            let arr = match stack.pop().unwrap() {
                                Container::Array(v) => v,
                                _ => unreachable!(),
                            };
                            attach_value(&mut stack, &mut root, JsonValue::Array(arr))?;
                            state = ParseState::AfterValue;
                        }
                        _ => return Err("expected ',' or ']' in JSON array".to_string()),
                    },
                    Container::Object {
                        map: _,
                        pending_key,
                    } => match b[pos] {
                        b',' => {
                            pos += 1;
                            skip_ws(b, &mut pos);
                            if pos >= b.len() || b[pos] != b'"' {
                                return Err("expected string key after ',' in JSON object".to_string());
                            }
                            let key = parse_json_string(b, &mut pos)?;
                            skip_ws(b, &mut pos);
                            if pos >= b.len() || b[pos] != b':' {
                                return Err("expected ':' after JSON object key".to_string());
                            }
                            pos += 1;
                            *pending_key = Some(key);
                            state = ParseState::ExpectValue;
                        }
                        b'}' => {
                            pos += 1;
                            let obj = match stack.pop().unwrap() {
                                Container::Object { map, .. } => map,
                                _ => unreachable!(),
                            };
                            attach_value(&mut stack, &mut root, JsonValue::Object(obj))?;
                            state = ParseState::AfterValue;
                        }
                        _ => return Err("expected ',' or '}' in JSON object".to_string()),
                    },
                }
            }
        }
    }
}

fn attach_value(
    stack: &mut [Container],
    root: &mut Option<JsonValue>,
    val: JsonValue,
) -> Result<(), String> {
    if let Some(parent) = stack.last_mut() {
        match parent {
            Container::Array(vec) => {
                vec.push(val);
                Ok(())
            }
            Container::Object { map, pending_key } => {
                let key = pending_key
                    .take()
                    .ok_or_else(|| "missing pending object key".to_string())?;
                if map.contains_key(&key) {
                    return Err(format!("duplicate JSON object key: {:?}", key));
                }
                map.insert(key, val);
                Ok(())
            }
        }
    } else {
        if root.is_some() {
            return Err("multiple root JSON values".to_string());
        }
        *root = Some(val);
        Ok(())
    }
}

fn skip_ws(b: &[u8], pos: &mut usize) {
    while *pos < b.len() {
        match b[*pos] {
            b' ' | b'\t' | b'\n' | b'\r' => *pos += 1,
            _ => break,
        }
    }
}

fn parse_json_int(b: &[u8], pos: &mut usize) -> Result<BigInt, String> {
    let start = *pos;
    if b[*pos] == b'-' {
        *pos += 1;
        if *pos >= b.len() {
            return Err("lone '-' in JSON number".to_string());
        }
    }
    let digit_start = *pos;
    if b[*pos] == b'0' {
        *pos += 1;
        if *pos < b.len() && b[*pos].is_ascii_digit() {
            return Err("leading zero in JSON integer".to_string());
        }
    } else if b[*pos].is_ascii_digit() {
        while *pos < b.len() && b[*pos].is_ascii_digit() {
            *pos += 1;
            if *pos - digit_start > MAX_JSON_INT_DIGITS {
                return Err(format!(
                    "JSON integer exceeds MAX_JSON_INT_DIGITS ({})",
                    MAX_JSON_INT_DIGITS
                ));
            }
        }
    } else {
        return Err("invalid JSON number".to_string());
    }
    if *pos < b.len() && matches!(b[*pos], b'.' | b'e' | b'E') {
        return Err("floating-point literals are forbidden in NAGI-TKF JSON".to_string());
    }
    let slice = std::str::from_utf8(&b[start..*pos]).map_err(|_| "invalid UTF-8".to_string())?;
    if slice == "-0" {
        return Err("negative zero '-0' is forbidden in canonical JSON".to_string());
    }
    BigInt::parse_signed_decimal(slice)
}

fn parse_json_string(b: &[u8], pos: &mut usize) -> Result<String, String> {
    if *pos >= b.len() || b[*pos] != b'"' {
        return Err("expected '\"'".to_string());
    }
    *pos += 1;
    let mut out = String::new();
    while *pos < b.len() {
        let byte = b[*pos];
        if byte == b'"' {
            *pos += 1;
            return Ok(out);
        }
        if byte == b'\\' {
            *pos += 1;
            if *pos >= b.len() {
                return Err("unterminated escape in JSON string".to_string());
            }
            match b[*pos] {
                b'"' => {
                    out.push('"');
                    *pos += 1;
                }
                b'\\' => {
                    out.push('\\');
                    *pos += 1;
                }
                b'/' => {
                    out.push('/');
                    *pos += 1;
                }
                b'b' => {
                    out.push('\u{0008}');
                    *pos += 1;
                }
                b'f' => {
                    out.push('\u{000C}');
                    *pos += 1;
                }
                b'n' => {
                    out.push('\n');
                    *pos += 1;
                }
                b'r' => {
                    out.push('\r');
                    *pos += 1;
                }
                b't' => {
                    out.push('\t');
                    *pos += 1;
                }
                b'u' => {
                    *pos += 1;
                    let u1 = parse_hex4(b, pos)?;
                    if (0xD800..=0xDBFF).contains(&u1) {
                        if *pos + 6 > b.len() || b[*pos] != b'\\' || b[*pos + 1] != b'u' {
                            return Err("unpaired high UTF-16 surrogate in JSON string".to_string());
                        }
                        *pos += 2;
                        let u2 = parse_hex4(b, pos)?;
                        if !(0xDC00..=0xDFFF).contains(&u2) {
                            return Err("invalid low UTF-16 surrogate in JSON string".to_string());
                        }
                        let cp = 0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                        let ch = char::from_u32(cp)
                            .ok_or_else(|| "invalid Unicode scalar from surrogate pair".to_string())?;
                        out.push(ch);
                    } else if (0xDC00..=0xDFFF).contains(&u1) {
                        return Err("unpaired low UTF-16 surrogate in JSON string".to_string());
                    } else {
                        let ch = char::from_u32(u1 as u32)
                            .ok_or_else(|| "invalid Unicode scalar".to_string())?;
                        out.push(ch);
                    }
                }
                other => {
                    return Err(format!("invalid JSON escape \\x{:02x}", other));
                }
            }
        } else if byte < 0x20 {
            return Err("unescaped control character in JSON string".to_string());
        } else {
            // Copy maximal contiguous run of unescaped UTF-8 chars.
            let start = *pos;
            while *pos < b.len() && b[*pos] != b'"' && b[*pos] != b'\\' && b[*pos] >= 0x20 {
                *pos += 1;
            }
            let chunk = std::str::from_utf8(&b[start..*pos])
                .map_err(|_| "invalid UTF-8 inside JSON string".to_string())?;
            out.push_str(chunk);
        }
    }
    Err("unterminated JSON string".to_string())
}

fn parse_hex4(b: &[u8], pos: &mut usize) -> Result<u16, String> {
    if *pos + 4 > b.len() {
        return Err("truncated \\uXXXX escape".to_string());
    }
    let mut val: u16 = 0;
    for i in 0..4 {
        let d = match b[*pos + i] {
            b'0'..=b'9' => (b[*pos + i] - b'0') as u16,
            b'a'..=b'f' => (b[*pos + i] - b'a' + 10) as u16,
            b'A'..=b'F' => (b[*pos + i] - b'A' + 10) as u16,
            _ => return Err("invalid hex digit in \\uXXXX escape".to_string()),
        };
        val = (val << 4) | d;
    }
    *pos += 4;
    Ok(val)
}

enum EmitFrame<'a> {
    Value(&'a JsonValue),
    Raw(&'static [u8]),
    Key(&'a str),
}

/// Strictly iterative canonical JSON encoder (zero recursion).
/// Matches Python `json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)`.
pub fn encode_canonical_json(val: &JsonValue) -> Vec<u8> {
    let mut out = Vec::new();
    let mut stack: Vec<EmitFrame<'_>> = vec![EmitFrame::Value(val)];

    while let Some(frame) = stack.pop() {
        match frame {
            EmitFrame::Raw(bytes) => out.extend_from_slice(bytes),
            EmitFrame::Key(k) => {
                encode_canonical_string(k, &mut out);
                out.push(b':');
            }
            EmitFrame::Value(v) => match v {
                JsonValue::Null => out.extend_from_slice(b"null"),
                JsonValue::Bool(true) => out.extend_from_slice(b"true"),
                JsonValue::Bool(false) => out.extend_from_slice(b"false"),
                JsonValue::Int(i) => out.extend_from_slice(i.to_decimal_string().as_bytes()),
                JsonValue::Str(s) => encode_canonical_string(s, &mut out),
                JsonValue::Array(items) => {
                    out.push(b'[');
                    stack.push(EmitFrame::Raw(b"]"));
                    for (idx, item) in items.iter().enumerate().rev() {
                        stack.push(EmitFrame::Value(item));
                        if idx > 0 {
                            stack.push(EmitFrame::Raw(b","));
                        }
                    }
                }
                JsonValue::Object(map) => {
                    out.push(b'{');
                    stack.push(EmitFrame::Raw(b"}"));
                    // BTreeMap<String, _> iterates in strict Unicode code point ascending order
                    // because UTF-8 byte order equals Unicode scalar value order.
                    let entries: Vec<(&String, &JsonValue)> = map.iter().collect();
                    for (idx, (k, v)) in entries.into_iter().enumerate().rev() {
                        stack.push(EmitFrame::Value(v));
                        stack.push(EmitFrame::Key(k.as_str()));
                        if idx > 0 {
                            stack.push(EmitFrame::Raw(b","));
                        }
                    }
                }
            },
        }
    }

    out
}

fn encode_canonical_string(s: &str, out: &mut Vec<u8>) {
    out.push(b'"');
    for ch in s.chars() {
        let code = ch as u32;
        match ch {
            '"' => out.extend_from_slice(b"\\\""),
            '\\' => out.extend_from_slice(b"\\\\"),
            '\u{0008}' => out.extend_from_slice(b"\\b"),
            '\u{000C}' => out.extend_from_slice(b"\\f"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\r' => out.extend_from_slice(b"\\r"),
            '\t' => out.extend_from_slice(b"\\t"),
            c if code < 0x20 => {
                out.extend_from_slice(format!("\\u{:04x}", c as u32).as_bytes());
            }
            c if code <= 0x7F => {
                // Printable ASCII 0x20..=0x7E and DEL 0x7F emitted verbatim per spec Section 5.4.
                out.push(c as u8);
            }
            c if code <= 0xFFFF => {
                out.extend_from_slice(format!("\\u{:04x}", c as u32).as_bytes());
            }
            _ => {
                let adj = code - 0x10000;
                let hi = 0xD800 + (adj >> 10);
                let lo = 0xDC00 + (adj & 0x3FF);
                out.extend_from_slice(format!("\\u{:04x}\\u{:04x}", hi, lo).as_bytes());
            }
        }
    }
    out.push(b'"');
}

/// Parses JSON strictly and verifies byte-for-byte canonical round-trip equality.
pub fn parse_canonical_json(bytes: &[u8]) -> Result<JsonValue, String> {
    let val = parse_json(bytes)?;
    let reencoded = encode_canonical_json(&val);
    if reencoded.as_slice() != bytes {
        return Err("JSON blob is not in canonical byte-exact form".to_string());
    }
    Ok(val)
}

pub fn sha256_canonical(val: &JsonValue) -> String {
    let bytes = encode_canonical_json(val);
    to_hex(&sha256(&bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_escaping_and_surrogates() {
        let mut m = BTreeMap::new();
        m.insert("b".to_string(), JsonValue::Str("a\x00\x08\x0c\n\r\t\"\\\x7f\u{00e9}\u{1F600}".to_string()));
        m.insert("a".to_string(), JsonValue::Int(BigInt::from_i64(-42)));
        let val = JsonValue::Object(m);
        let enc = encode_canonical_json(&val);
        let expected = br#"{"a":-42,"b":"a\u0000\b\f\n\r\t\"\\"#;
        assert!(enc.starts_with(expected));
        assert!(enc.ends_with(br#"\u00e9\ud83d\ude00"}"#));
        assert!(enc.contains(&0x7F));
        let reparsed = parse_canonical_json(&enc).unwrap();
        assert_eq!(reparsed, val);
    }

    #[test]
    fn rejects_invalid_forms() {
        assert!(parse_canonical_json(b"{\"a\": 1}").is_err());
        assert!(parse_json(b"{\"a\":1,\"a\":2}").is_err());
        assert!(parse_json(b"1.0").is_err());
        assert!(parse_json(b"1e5").is_err());
        assert!(parse_json(b"-0").is_err());
        assert!(parse_json(b"01").is_err());
        assert!(parse_json(b"NaN").is_err());
        assert!(parse_json(b"Infinity").is_err());
    }

    #[test]
    fn depth_limit_enforced() {
        let ok_str = format!("{}0{}", "[".repeat(48), "]".repeat(48));
        assert!(parse_canonical_json(ok_str.as_bytes()).is_ok());
        let bad_str = format!("{}0{}", "[".repeat(49), "]".repeat(49));
        assert!(parse_canonical_json(bad_str.as_bytes()).is_err());
    }

    #[test]
    fn int_digit_limit_enforced() {
        let ok_pos = format!("1{}", "0".repeat(MAX_JSON_INT_DIGITS - 1));
        assert!(parse_canonical_json(ok_pos.as_bytes()).is_ok());
        let ok_neg = format!("-1{}", "0".repeat(MAX_JSON_INT_DIGITS - 1));
        assert!(parse_canonical_json(ok_neg.as_bytes()).is_ok());

        let bad_pos = format!("1{}", "0".repeat(MAX_JSON_INT_DIGITS));
        assert!(parse_json(bad_pos.as_bytes()).is_err());
        let bad_neg = format!("-1{}", "0".repeat(MAX_JSON_INT_DIGITS));
        assert!(parse_json(bad_neg.as_bytes()).is_err());
    }
}
