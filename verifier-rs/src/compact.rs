//! Clean-room pure-std verifier for NAGI-TKF Opt-In Compact Transport Profile (NTKC v1).

use std::path::Path;

use crate::sha256::{sha256, to_hex};
use crate::wire::{read_regular_file_bounded, verify_ntkf_bytes, MAX_FILE_BYTES};

pub const COMPACT_MAGIC: &[u8; 4] = b"NTKC";
pub const COMPACT_VERSION: u8 = 1;
pub const COMPACT_HEADER_SIZE: usize = 48;

pub const PAYLOAD_TKF_CONTAINER: u8 = 0;
pub const PAYLOAD_RANK_FACTOR_Q4: u8 = 1;

pub const CODEC_RAW: u8 = 0;
pub const CODEC_RANS_O0: u8 = 1;
pub const CODEC_ZLIB_DEFLATE: u8 = 2;

pub const FLAG_HAS_MICRO_BOOT: u8 = 0x01;
pub const MAX_MICRO_BOOT_BYTES: usize = 128;

const RANS_M_BITS: u32 = 12;
const RANS_M: usize = 1 << RANS_M_BITS;
const RANS_L: u32 = 1 << 23;
const RANS_MAX_STATE: u32 = RANS_L << 8;

const MAX_FACTOR_NAME_BYTES: usize = 128;
const MAX_FACTOR_DIM: u32 = 65_536;
const MAX_FACTOR_RANK: u16 = 64;

#[derive(Debug, Clone)]
pub struct CompactVerifySummary {
    pub payload_kind: &'static str,
    pub codec: &'static str,
    pub decoded_bytes: usize,
    pub encoded_bytes: usize,
    pub micro_boot: String,
    pub content_sha256: String,
    pub file_sha256: String,
    pub tensor_name: Option<String>,
    pub tensor_rows: Option<u32>,
    pub tensor_cols: Option<u32>,
    pub tensor_rank: Option<u16>,
    pub safetensors_sha256: Option<String>,
}

fn read_u16_le(b: &[u8], off: usize) -> Result<u16, String> {
    let end = off.checked_add(2).ok_or("offset overflow reading u16")?;
    let slice = b.get(off..end).ok_or("unexpected EOF reading u16")?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(b: &[u8], off: usize) -> Result<u32, String> {
    let end = off.checked_add(4).ok_or("offset overflow reading u32")?;
    let slice = b.get(off..end).ok_or("unexpected EOF reading u32")?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn validate_tensor_name(raw: &[u8]) -> Result<String, String> {
    if raw.is_empty() || raw.len() > MAX_FACTOR_NAME_BYTES {
        return Err("invalid NTKC tensor name length".to_string());
    }
    for &c in raw {
        let ok = c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b':' | b'/' | b'-');
        if !ok {
            return Err(format!("unsafe byte 0x{:02x} in NTKC tensor name", c));
        }
    }
    let s = std::str::from_utf8(raw)
        .map_err(|_| "non-UTF8 NTKC tensor name".to_string())?
        .to_string();
    if s.contains("..") || s.contains("::") || s.ends_with(':') {
        return Err("forbidden substring ('..', '::', or trailing ':') in NTKC tensor name".to_string());
    }
    Ok(s)
}

fn validate_micro_boot(raw: &[u8]) -> Result<String, String> {
    if raw.len() > MAX_MICRO_BOOT_BYTES {
        return Err("NTKC micro_boot exceeds 128 bytes".to_string());
    }
    for &b in raw {
        if !(0x20..=0x7E).contains(&b) {
            return Err(format!("non-printable byte 0x{:02x} in NTKC micro_boot", b));
        }
    }
    std::str::from_utf8(raw)
        .map(|s| s.to_string())
        .map_err(|_| "invalid ASCII in NTKC micro_boot".to_string())
}

fn validate_scales_raw(scales: &[u8], rank: u16) -> Result<(), String> {
    let expected = (rank as usize) * 12;
    if scales.len() != expected {
        return Err("RANK_FACTOR_Q4 scales byte length mismatch".to_string());
    }
    for i in 0..(3 * rank as usize) {
        let bits = read_u32_le(scales, i * 4)?;
        if bits == 0x8000_0000 {
            return Err("non-canonical -0.0 scale in RANK_FACTOR_Q4".to_string());
        }
        let val = f32::from_bits(bits);
        if !val.is_finite() || val < 0.0 {
            return Err(format!("invalid scale at index {}", i));
        }
    }
    Ok(())
}

fn expected_rf_decoded_bytes(
    nlen: usize,
    rows: u32,
    cols: u32,
    rank: u16,
) -> Result<usize, String> {
    let r = rank as usize;
    let scales_len = r.checked_mul(12).ok_or("scales length overflow")?;
    let u_len = (rows as usize)
        .checked_mul(r)
        .map(|v| v / 2)
        .ok_or("u_packed length overflow")?;
    let v_len = (cols as usize)
        .checked_mul(r)
        .map(|v| v / 2)
        .ok_or("v_packed length overflow")?;
    1usize
        .checked_add(nlen)
        .and_then(|x| x.checked_add(12))
        .and_then(|x| x.checked_add(scales_len))
        .and_then(|x| x.checked_add(u_len))
        .and_then(|x| x.checked_add(v_len))
        .ok_or_else(|| "RANK_FACTOR_Q4 decoded length overflow".to_string())
}

pub fn rans_o0_decode(blob: &[u8], n_syms: usize, alphabet: usize) -> Result<Vec<u8>, String> {
    if alphabet != 16 && alphabet != 256 {
        return Err("unsupported rANS alphabet size".to_string());
    }
    if n_syms == 0 {
        return Err("rANS n_syms must be positive".to_string());
    }
    let mask_bytes = alphabet / 8;
    if blob.len() < mask_bytes + 4 {
        return Err("truncated rANS stream".to_string());
    }
    let mut active_syms = Vec::new();
    for byte_idx in 0..mask_bytes {
        let b = blob[byte_idx];
        for bit in 0..8 {
            if ((b >> bit) & 1) != 0 {
                active_syms.push((byte_idx * 8 + bit) as u8);
            }
        }
    }
    if active_syms.is_empty() {
        return Err("empty rANS symbol bitmask".to_string());
    }
    let n_stored = active_syms.len() - 1;
    let f_len = if n_stored > 0 {
        (12 * n_stored).div_ceil(8)
    } else {
        0
    };
    let stream_off = mask_bytes + f_len;
    if blob.len() < stream_off + 4 {
        return Err("truncated rANS frequency table or state".to_string());
    }

    let mut freqs = vec![0u32; alphabet];
    if n_stored > 0 {
        let f_slice = &blob[mask_bytes..stream_off];
        if (12 * n_stored) % 8 != 0 && (f_slice[f_len - 1] & 0xF0) != 0 {
            return Err("non-zero trailing bits in rANS frequency table".to_string());
        }
        let mut acc: u32 = 0;
        for idx in 0..n_stored {
            let bit_pos = idx * 12;
            let byte_pos = bit_pos / 8;
            let shift = bit_pos % 8;
            let raw = u16::from_le_bytes([f_slice[byte_pos], f_slice[byte_pos + 1]]);
            let f = ((raw >> shift) & 0x0FFF) as u32;
            if f == 0 {
                return Err("zero frequency for active symbol in rANS table".to_string());
            }
            freqs[active_syms[idx] as usize] = f;
            acc = acc
                .checked_add(f)
                .ok_or("rANS frequency sum overflow")?;
        }
        if acc >= RANS_M as u32 {
            return Err("rANS frequency sum >= M before final active symbol".to_string());
        }
        freqs[*active_syms.last().unwrap() as usize] = (RANS_M as u32) - acc;
    } else {
        freqs[active_syms[0] as usize] = RANS_M as u32;
    }

    let mut cum = vec![0u32; alphabet + 1];
    for i in 0..alphabet {
        cum[i + 1] = cum[i] + freqs[i];
    }
    if cum[alphabet] != RANS_M as u32 {
        return Err("rANS cumulative frequency sum != M".to_string());
    }

    let mut slot2sym = vec![0u8; RANS_M];
    for s in 0..alphabet {
        let c0 = cum[s] as usize;
        let c1 = cum[s + 1] as usize;
        for slot in &mut slot2sym[c0..c1] {
            *slot = s as u8;
        }
    }

    let stream = &blob[stream_off..];
    let mut x = read_u32_le(stream, stream.len() - 4)?;
    if !(RANS_L..RANS_MAX_STATE).contains(&x) {
        return Err(format!("non-canonical initial rANS state {}", x));
    }
    let mut pos = stream.len() - 4;
    let mut out = vec![0u8; n_syms];
    let mut seen = vec![false; alphabet];
    let mask_m = (RANS_M as u32) - 1;
    for slot_out in &mut out {
        let slot = x & mask_m;
        let s = slot2sym[slot as usize];
        *slot_out = s;
        seen[s as usize] = true;
        let f = freqs[s as usize];
        let c = cum[s as usize];
        x = f
            .checked_mul(x >> RANS_M_BITS)
            .and_then(|v| v.checked_add(slot - c))
            .ok_or("rANS state arithmetic overflow")?;
        while x < RANS_L {
            if pos == 0 {
                return Err("unexpected end of rANS bitstream".to_string());
            }
            pos -= 1;
            x = (x << 8) | (stream[pos] as u32);
        }
    }
    if pos != 0 || x != RANS_L {
        return Err(format!(
            "non-canonical rANS termination (pos={}, state={})",
            pos, x
        ));
    }
    for &s in &active_syms {
        if !seen[s as usize] {
            return Err("phantom unused active symbol in rANS bitmask".to_string());
        }
    }
    Ok(out)
}

fn pack_q4_nibbles(syms: &[u8]) -> Result<Vec<u8>, String> {
    if syms.len() % 2 != 0 {
        return Err("Q4 nibble stream length must be even".to_string());
    }
    let mut out = Vec::with_capacity(syms.len() / 2);
    for pair in syms.chunks_exact(2) {
        if pair[0] >= 16 || pair[1] >= 16 {
            return Err("Q4 nibble out of range 0..15".to_string());
        }
        out.push(pair[0] | (pair[1] << 4));
    }
    Ok(out)
}

fn build_safetensors_sha256(
    name: &str,
    rank: u16,
    scales_raw: &[u8],
    u_packed: &[u8],
    v_packed: &[u8],
) -> String {
    let sc_len = scales_raw.len();
    let u_len = u_packed.len();
    let v_len = v_packed.len();
    let mut hdr = format!(
        "{{\"{0}::scales\":{{\"dtype\":\"F32\",\"shape\":[{1}],\"data_offsets\":[0,{2}]}},\"{0}::u_q4\":{{\"dtype\":\"U8\",\"shape\":[{3}],\"data_offsets\":[{2},{4}]}},\"{0}::v_q4\":{{\"dtype\":\"U8\",\"shape\":[{5}],\"data_offsets\":[{4},{6}]}}}}",
        name,
        3 * (rank as usize),
        sc_len,
        u_len,
        sc_len + u_len,
        v_len,
        sc_len + u_len + v_len,
    )
    .into_bytes();
    let rem = hdr.len() % 8;
    if rem != 0 {
        hdr.resize(hdr.len() + (8 - rem), b' ');
    }
    let mut full = Vec::with_capacity(8 + hdr.len() + sc_len + u_len + v_len);
    full.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    full.extend_from_slice(&hdr);
    full.extend_from_slice(scales_raw);
    full.extend_from_slice(u_packed);
    full.extend_from_slice(v_packed);
    to_hex(&sha256(&full))
}

pub fn verify_ntkc_bytes(
    raw: &[u8],
    allow_compressed: bool,
    max_decoded_bytes: usize,
) -> Result<CompactVerifySummary, String> {
    if !allow_compressed {
        return Err(
            "NTKC compact compressed profile is opt-in and refused without --allow-compressed"
                .to_string(),
        );
    }
    if max_decoded_bytes == 0 || max_decoded_bytes > MAX_FILE_BYTES {
        return Err("invalid max_decoded_bytes bound".to_string());
    }
    if raw.len() > MAX_FILE_BYTES {
        return Err("NTKC input exceeds MAX_FILE_BYTES".to_string());
    }
    if raw.len() < COMPACT_HEADER_SIZE {
        return Err("truncated NTKC header".to_string());
    }
    if &raw[0..4] != COMPACT_MAGIC {
        return Err("bad NTKC magic".to_string());
    }
    let version = raw[4];
    if version != COMPACT_VERSION {
        return Err(format!("unsupported NTKC version {}", version));
    }
    let payload_kind = raw[5];
    let codec_id = raw[6];
    let flags = raw[7];
    if (flags & !FLAG_HAS_MICRO_BOOT) != 0 {
        return Err(format!("reserved NTKC flags set: 0x{:02x}", flags));
    }
    let decoded_bytes = read_u32_le(raw, 8)? as usize;
    let encoded_bytes = read_u32_le(raw, 12)? as usize;
    let expected_digest = &raw[16..48];

    if decoded_bytes == 0 || decoded_bytes > max_decoded_bytes {
        return Err(format!(
            "NTKC decoded_bytes {} outside allowed bound [1, {}]",
            decoded_bytes, max_decoded_bytes
        ));
    }
    if encoded_bytes == 0 {
        return Err("NTKC encoded_bytes cannot be zero".to_string());
    }

    let mut pos = COMPACT_HEADER_SIZE;
    let (mb_section, micro_boot) = if (flags & FLAG_HAS_MICRO_BOOT) != 0 {
        if pos >= raw.len() {
            return Err("truncated NTKC micro_boot length".to_string());
        }
        let mb_len = raw[pos] as usize;
        if mb_len == 0 || mb_len > MAX_MICRO_BOOT_BYTES {
            return Err(format!("invalid NTKC micro_boot length {}", mb_len));
        }
        let mb_end = pos
            .checked_add(1)
            .and_then(|v| v.checked_add(mb_len))
            .ok_or("micro_boot offset overflow")?;
        if mb_end > raw.len() {
            return Err("truncated NTKC micro_boot payload".to_string());
        }
        let s = validate_micro_boot(&raw[pos + 1..mb_end])?;
        let sec = &raw[pos..mb_end];
        pos = mb_end;
        (sec, s)
    } else {
        (&[][..], String::new())
    };

    if pos.checked_add(encoded_bytes) != Some(raw.len()) {
        return Err("NTKC trailing bytes or size mismatch".to_string());
    }
    let body = &raw[pos..];

    let (kind_name, codec_name, decoded_payload, tensor_info) = match payload_kind {
        PAYLOAD_TKF_CONTAINER => {
            let (cname, payload) = match codec_id {
                CODEC_RAW => {
                    if body.len() != decoded_bytes {
                        return Err("RAW TKF_CONTAINER length mismatch".to_string());
                    }
                    ("RAW", body.to_vec())
                }
                CODEC_RANS_O0 => ("RANS_O0", rans_o0_decode(body, decoded_bytes, 256)?),
                CODEC_ZLIB_DEFLATE => {
                    return Err(
                        "pure-std Rust verifier supports RAW and RANS_O0 codecs natively (zlib requires Python reference verifier)"
                            .to_string(),
                    )
                }
                _ => return Err(format!("unknown NTKC codec_id {}", codec_id)),
            };
            ("TKF_CONTAINER", cname, payload, None)
        }
        PAYLOAD_RANK_FACTOR_Q4 => {
            let (cname, decoded, name, rows, cols, rank, st_sha) = match codec_id {
                CODEC_RAW => {
                    if body.len() != decoded_bytes {
                        return Err("RAW RANK_FACTOR_Q4 length mismatch".to_string());
                    }
                    let (name, rows, cols, rank, scales_raw, u_packed, v_packed) =
                        parse_canonical_rf(body)?;
                    let st_sha = build_safetensors_sha256(&name, rank, scales_raw, u_packed, v_packed);
                    ("RAW", body.to_vec(), name, rows, cols, rank, st_sha)
                }
                CODEC_RANS_O0 => {
                    if body.len() < 1 + 12 + 4 {
                        return Err("truncated RANS_O0 RANK_FACTOR_Q4 body".to_string());
                    }
                    let nlen = body[0] as usize;
                    if nlen == 0 || nlen > MAX_FACTOR_NAME_BYTES || body.len() < 1 + nlen + 12 {
                        return Err("invalid RANS_O0 RANK_FACTOR_Q4 name length".to_string());
                    }
                    let name = validate_tensor_name(&body[1..1 + nlen])?;
                    let mut bpos = 1 + nlen;
                    let rows = read_u32_le(body, bpos)?;
                    let cols = read_u32_le(body, bpos + 4)?;
                    let rank = read_u16_le(body, bpos + 8)?;
                    let qbits = body[bpos + 10];
                    let zero_point = body[bpos + 11];
                    bpos += 12;
                    validate_rf_dims(rows, cols, rank, qbits, zero_point)?;
                    // Pre-decode bomb guard: verify implied canonical length matches header decoded_bytes
                    // (which is already <= max_decoded_bytes) BEFORE invoking rANS decode.
                    let implied_decoded = expected_rf_decoded_bytes(nlen, rows, cols, rank)?;
                    if implied_decoded != decoded_bytes {
                        return Err(format!(
                            "RANK_FACTOR_Q4 implied decoded length {} != header {}",
                            implied_decoded, decoded_bytes
                        ));
                    }
                    let scales_len = (rank as usize) * 12;
                    let scales_end = bpos
                        .checked_add(scales_len)
                        .and_then(|v| v.checked_add(4))
                        .ok_or("RANK_FACTOR_Q4 scales offset overflow")?;
                    if body.len() < scales_end {
                        return Err("truncated RANK_FACTOR_Q4 scales".to_string());
                    }
                    let scales_raw = &body[bpos..bpos + scales_len];
                    validate_scales_raw(scales_raw, rank)?;
                    bpos += scales_len;
                    let u_rans_len = read_u32_le(body, bpos)? as usize;
                    bpos += 4;
                    let u_end = bpos
                        .checked_add(u_rans_len)
                        .ok_or("RANK_FACTOR_Q4 u_rans_len overflow")?;
                    if u_rans_len == 0 || u_end >= body.len() {
                        return Err("invalid u_rans_len in RANK_FACTOR_Q4".to_string());
                    }
                    let u_syms = rans_o0_decode(
                        &body[bpos..u_end],
                        (rows as usize) * (rank as usize),
                        16,
                    )?;
                    let v_syms = rans_o0_decode(
                        &body[u_end..],
                        (cols as usize) * (rank as usize),
                        16,
                    )?;
                    let u_packed = pack_q4_nibbles(&u_syms)?;
                    let v_packed = pack_q4_nibbles(&v_syms)?;
                    let mut canonical = Vec::with_capacity(implied_decoded);
                    canonical.push(nlen as u8);
                    canonical.extend_from_slice(name.as_bytes());
                    canonical.extend_from_slice(&rows.to_le_bytes());
                    canonical.extend_from_slice(&cols.to_le_bytes());
                    canonical.extend_from_slice(&rank.to_le_bytes());
                    canonical.push(qbits);
                    canonical.push(zero_point);
                    canonical.extend_from_slice(scales_raw);
                    canonical.extend_from_slice(&u_packed);
                    canonical.extend_from_slice(&v_packed);
                    let st_sha = build_safetensors_sha256(&name, rank, scales_raw, &u_packed, &v_packed);
                    ("RANS_O0", canonical, name, rows, cols, rank, st_sha)
                }
                _ => return Err(format!("unsupported codec_id {} for RANK_FACTOR_Q4", codec_id)),
            };
            ("RANK_FACTOR_Q4", cname, decoded, Some((name, rows, cols, rank, st_sha)))
        }
        _ => return Err(format!("unknown NTKC payload_kind {}", payload_kind)),
    };

    let mut hash_input = Vec::with_capacity(16 + mb_section.len() + decoded_payload.len());
    hash_input.extend_from_slice(&raw[0..16]);
    hash_input.extend_from_slice(mb_section);
    hash_input.extend_from_slice(&decoded_payload);
    let actual_digest = sha256(&hash_input);
    if actual_digest.as_slice() != expected_digest {
        return Err("NTKC content_sha256 mismatch".to_string());
    }

    if payload_kind == PAYLOAD_TKF_CONTAINER {
        verify_ntkf_bytes(&decoded_payload)?;
    }

    let (tensor_name, tensor_rows, tensor_cols, tensor_rank, safetensors_sha256) = match tensor_info {
        Some((n, r, c, k, s)) => (Some(n), Some(r), Some(c), Some(k), Some(s)),
        None => (None, None, None, None, None),
    };

    Ok(CompactVerifySummary {
        payload_kind: kind_name,
        codec: codec_name,
        decoded_bytes,
        encoded_bytes,
        micro_boot,
        content_sha256: to_hex(&actual_digest),
        file_sha256: to_hex(&sha256(raw)),
        tensor_name,
        tensor_rows,
        tensor_cols,
        tensor_rank,
        safetensors_sha256,
    })
}

fn validate_rf_dims(
    rows: u32,
    cols: u32,
    rank: u16,
    qbits: u8,
    zero_point: u8,
) -> Result<(), String> {
    if rows == 0 || rows > MAX_FACTOR_DIM || cols == 0 || cols > MAX_FACTOR_DIM {
        return Err("RANK_FACTOR_Q4 dimensions out of bounds".to_string());
    }
    if rank == 0 || rank > MAX_FACTOR_RANK {
        return Err("RANK_FACTOR_Q4 rank out of bounds".to_string());
    }
    if qbits != 4 || zero_point > 15 {
        return Err("RANK_FACTOR_Q4 requires qbits==4 and zero_point<=15".to_string());
    }
    if ((rows as usize) * (rank as usize)) % 2 != 0 || ((cols as usize) * (rank as usize)) % 2 != 0 {
        return Err("RANK_FACTOR_Q4 nibble counts must be even".to_string());
    }
    Ok(())
}

fn parse_canonical_rf(body: &[u8]) -> Result<(String, u32, u32, u16, &[u8], &[u8], &[u8]), String> {
    if body.len() < 1 + 12 {
        return Err("truncated canonical RANK_FACTOR_Q4".to_string());
    }
    let nlen = body[0] as usize;
    if nlen == 0 || nlen > MAX_FACTOR_NAME_BYTES || body.len() < 1 + nlen + 12 {
        return Err("invalid canonical RANK_FACTOR_Q4 name length".to_string());
    }
    let name = validate_tensor_name(&body[1..1 + nlen])?;
    let mut pos = 1 + nlen;
    let rows = read_u32_le(body, pos)?;
    let cols = read_u32_le(body, pos + 4)?;
    let rank = read_u16_le(body, pos + 8)?;
    let qbits = body[pos + 10];
    let zero_point = body[pos + 11];
    pos += 12;
    validate_rf_dims(rows, cols, rank, qbits, zero_point)?;
    let scales_len = (rank as usize) * 12;
    let u_len = ((rows as usize) * (rank as usize)) / 2;
    let v_len = ((cols as usize) * (rank as usize)) / 2;
    if body.len() != pos + scales_len + u_len + v_len {
        return Err("canonical RANK_FACTOR_Q4 length mismatch".to_string());
    }
    let scales_raw = &body[pos..pos + scales_len];
    validate_scales_raw(scales_raw, rank)?;
    let u_packed = &body[pos + scales_len..pos + scales_len + u_len];
    let v_packed = &body[pos + scales_len + u_len..];
    Ok((name, rows, cols, rank, scales_raw, u_packed, v_packed))
}

pub fn verify_ntkc_file(
    path: &Path,
    allow_compressed: bool,
    max_decoded_bytes: usize,
) -> Result<CompactVerifySummary, String> {
    let raw = read_regular_file_bounded(path, MAX_FILE_BYTES as u64)?;
    verify_ntkc_bytes(&raw, allow_compressed, max_decoded_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_ntkc_raw(kind: u8, flags: u8, mb: &[u8], payload: &[u8]) -> Vec<u8> {
        let mut prefix = Vec::with_capacity(16);
        prefix.extend_from_slice(COMPACT_MAGIC);
        prefix.push(COMPACT_VERSION);
        prefix.push(kind);
        prefix.push(CODEC_RAW);
        prefix.push(flags);
        prefix.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        prefix.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        let mut mb_sec = Vec::new();
        if (flags & FLAG_HAS_MICRO_BOOT) != 0 {
            mb_sec.push(mb.len() as u8);
            mb_sec.extend_from_slice(mb);
        }
        let mut hi = Vec::new();
        hi.extend_from_slice(&prefix);
        hi.extend_from_slice(&mb_sec);
        hi.extend_from_slice(payload);
        let d = sha256(&hi);
        let mut out = Vec::new();
        out.extend_from_slice(&prefix);
        out.extend_from_slice(&d);
        out.extend_from_slice(&mb_sec);
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn bundled_mistral_422b_example_cross_verifies_in_rust() {
        let p = Path::new("../examples/mistral-422b-rank1-q4-patch.ntkc");
        let raw = read_regular_file_bounded(p, MAX_FILE_BYTES as u64).unwrap();
        assert_eq!(raw.len(), 2602);
        assert!(verify_ntkc_bytes(&raw, false, MAX_FILE_BYTES).is_err());
        assert!(verify_ntkc_bytes(&raw, true, 1024).is_err());
        let s = verify_ntkc_bytes(&raw, true, MAX_FILE_BYTES).unwrap();
        assert_eq!(s.payload_kind, "RANK_FACTOR_Q4");
        assert_eq!(s.codec, "RANS_O0");
        assert_eq!(s.micro_boot, "NTKC1:Q4SVD");
        assert_eq!(s.tensor_name.as_deref(), Some("layers.42.routed_expert_up_proj"));
        assert_eq!(s.tensor_rows, Some(5632));
        assert_eq!(s.tensor_cols, Some(1536));
        assert_eq!(s.tensor_rank, Some(1));
        assert_eq!(
            s.safetensors_sha256.as_deref(),
            Some("3477dd768306f8acbf99f2bf09895f146bee46b15057e2220a26ab4604c16e64")
        );
        let mut bad = raw.clone();
        bad[raw.len() - 1] ^= 1;
        assert!(verify_ntkc_bytes(&bad, true, MAX_FILE_BYTES).is_err());
    }

    #[test]
    fn tkf_container_raw_and_rf_raw_without_micro_boot_verify() {
        // Wrap real pos_01_minimal_semantic.ntkf with flags == 0 (no micro_boot).
        let ntkf = read_regular_file_bounded(
            Path::new("../conformance/valid/pos_01_minimal_semantic.ntkf"),
            MAX_FILE_BYTES as u64,
        )
        .unwrap();
        let env = build_ntkc_raw(PAYLOAD_TKF_CONTAINER, 0, b"", &ntkf);
        let s = verify_ntkc_bytes(&env, true, MAX_FILE_BYTES).unwrap();
        assert_eq!(s.payload_kind, "TKF_CONTAINER");
        assert_eq!(s.codec, "RAW");
        assert_eq!(s.micro_boot, "");

        // RANK_FACTOR_Q4 + RAW without micro_boot.
        let mut rf = Vec::new();
        rf.push(4);
        rf.extend_from_slice(b"test");
        rf.extend_from_slice(&2u32.to_le_bytes());
        rf.extend_from_slice(&2u32.to_le_bytes());
        rf.extend_from_slice(&1u16.to_le_bytes());
        rf.push(4);
        rf.push(8);
        rf.extend_from_slice(&1.0f32.to_le_bytes());
        rf.extend_from_slice(&1.0f32.to_le_bytes());
        rf.extend_from_slice(&1.0f32.to_le_bytes());
        rf.push(0x88);
        rf.push(0x88);
        let env_rf = build_ntkc_raw(PAYLOAD_RANK_FACTOR_Q4, 0, b"", &rf);
        let sr = verify_ntkc_bytes(&env_rf, true, MAX_FILE_BYTES).unwrap();
        assert_eq!(sr.payload_kind, "RANK_FACTOR_Q4");
        assert_eq!(sr.codec, "RAW");
        assert_eq!(sr.tensor_name.as_deref(), Some("test"));
    }

    #[test]
    fn rans_hostile_edge_cases_and_predecode_bomb_guard_rejected() {
        // 1. Single-symbol 16-sym and 256-sym rANS streams decode cleanly.
        let mut one16 = vec![0x01, 0x00];
        one16.extend_from_slice(&RANS_L.to_le_bytes());
        assert_eq!(rans_o0_decode(&one16, 8, 16).unwrap(), vec![0u8; 8]);
        let mut one256 = vec![0u8; 32];
        one256[0] = 0x02; // symbol 1
        one256.extend_from_slice(&RANS_L.to_le_bytes());
        assert_eq!(rans_o0_decode(&one256, 8, 256).unwrap(), vec![1u8; 8]);

        // 2. Non-canonical initial state x == RANS_MAX_STATE (1 << 31) rejected!
        let mut bad_x = vec![0x03, 0x00, 0x10, 0x00]; // active=[0,1], freq[0]=16, freq[1]=4080
        bad_x.extend_from_slice(&RANS_MAX_STATE.to_le_bytes());
        assert!(rans_o0_decode(&bad_x, 1, 16).is_err());

        // 3. Non-zero trailing bits in 12-bit freq table rejected!
        let mut bad_pad = vec![0x03, 0x00, 0x10, 0xF0];
        bad_pad.extend_from_slice(&RANS_L.to_le_bytes());
        assert!(rans_o0_decode(&bad_pad, 1, 16).is_err());

        // 4. Phantom unused active symbol rejected (symbols [0, 1] active, decode 1 sym -> symbol 1 never seen)!
        // Encode single symbol 0 with freqs [2048, 2048]: x = ((L / 2048) << 12) + (L % 2048) + 0 = (4096 << 12) = 1 << 24.
        let mut phantom = vec![0x03, 0x00, 0x00, 0x08]; // freq[0] = 0x800 = 2048
        phantom.extend_from_slice(&(1u32 << 24).to_le_bytes());
        assert!(rans_o0_decode(&phantom, 1, 16).is_err());

        // 5. Pre-decode bomb guard: 90-byte RANK_FACTOR_Q4 claiming rows=cols=65536 but decoded_bytes=1 rejected BEFORE rANS!
        let mut body = Vec::new();
        body.push(1);
        body.push(b'a');
        body.extend_from_slice(&65536u32.to_le_bytes());
        body.extend_from_slice(&65536u32.to_le_bytes());
        body.extend_from_slice(&1u16.to_le_bytes());
        body.push(4);
        body.push(8);
        body.extend_from_slice(&1.0f32.to_le_bytes());
        body.extend_from_slice(&1.0f32.to_le_bytes());
        body.extend_from_slice(&1.0f32.to_le_bytes());
        body.extend_from_slice(&(one16.len() as u32).to_le_bytes());
        body.extend_from_slice(&one16);
        body.extend_from_slice(&one16);
        let mut bomb = Vec::new();
        bomb.extend_from_slice(COMPACT_MAGIC);
        bomb.push(COMPACT_VERSION);
        bomb.push(PAYLOAD_RANK_FACTOR_Q4);
        bomb.push(CODEC_RANS_O0);
        bomb.push(0);
        bomb.extend_from_slice(&1u32.to_le_bytes()); // declared decoded_bytes = 1
        bomb.extend_from_slice(&(body.len() as u32).to_le_bytes());
        bomb.extend_from_slice(&[0u8; 32]);
        bomb.extend_from_slice(&body);
        let err = verify_ntkc_bytes(&bomb, true, 16).unwrap_err();
        assert!(err.contains("implied decoded length"), "got: {}", err);

        // 6. Tensor name rejections: '..', '::', trailing ':', newline.
        assert!(validate_tensor_name(b"a..b").is_err());
        assert!(validate_tensor_name(b"a::b").is_err());
        assert!(validate_tensor_name(b"layer:").is_err());
        assert!(validate_tensor_name(b"layer\n").is_err());
        assert!(validate_tensor_name(b"layers.42.routed_expert_up_proj").is_ok());

        // 7. u_rans_len = u32::MAX overflow guard does not panic.
        let mut ovf_body = body[..1 + 1 + 12 + 12].to_vec();
        ovf_body.extend_from_slice(&u32::MAX.to_le_bytes());
        ovf_body.extend_from_slice(&one16);
        let mut ovf = Vec::new();
        ovf.extend_from_slice(COMPACT_MAGIC);
        ovf.push(COMPACT_VERSION);
        ovf.push(PAYLOAD_RANK_FACTOR_Q4);
        ovf.push(CODEC_RANS_O0);
        ovf.push(0);
        let implied = expected_rf_decoded_bytes(1, 65536, 65536, 1).unwrap() as u32;
        ovf.extend_from_slice(&implied.to_le_bytes());
        ovf.extend_from_slice(&(ovf_body.len() as u32).to_le_bytes());
        ovf.extend_from_slice(&[0u8; 32]);
        ovf.extend_from_slice(&ovf_body);
        assert!(verify_ntkc_bytes(&ovf, true, MAX_FILE_BYTES).is_err());
    }
}
