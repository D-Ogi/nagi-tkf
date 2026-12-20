"""Adversarial & round-trip tests for NAGI-TKF Opt-In Compact Transport Profile (NTKC v1)."""

from __future__ import annotations

import hashlib
import pathlib
import struct
import unittest
import zlib

from nagi_tkf import compact as cp
from nagi_tkf import core as tc

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
MISTRAL_EXAMPLE = REPO_ROOT / "examples" / "mistral-422b-rank1-q4-patch.ntkc"
NPT_EXAMPLE = REPO_ROOT / "examples" / "nagi-npt-cqa.ntkf"


class TestCompactTransport(unittest.TestCase):
    def test_01_bundled_mistral_422b_example_verifies_and_beats_qr_zlib(self) -> None:
        raw = MISTRAL_EXAMPLE.read_bytes()
        # Must strictly beat the 2,817 B zlib-compressed SafeTensors payload from QR v40.
        self.assertEqual(len(raw), 2602)
        self.assertLess(len(raw), 2817)

        # Fail closed by default without allow_compressed=True.
        with self.assertRaises(tc.TKFSecurityError):
            cp.decode_compact(raw)
        with self.assertRaises(tc.TKFSecurityError):
            tc.decode_tkf(raw)

        env = cp.decode_compact(raw, allow_compressed=True)
        self.assertEqual(env.version, 1)
        self.assertEqual(env.payload_kind, cp.PAYLOAD_RANK_FACTOR_Q4)
        self.assertEqual(env.codec_id, cp.CODEC_RANS_O0)
        self.assertEqual(env.micro_boot, b"NTKC1:Q4SVD")
        self.assertIsNotNone(env.rank_factor)
        rf = env.rank_factor
        assert rf is not None
        self.assertEqual(rf.name, "layers.42.routed_expert_up_proj")
        self.assertEqual((rf.rows, rf.cols, rf.rank, rf.qbits, rf.zero_point), (5632, 1536, 1, 4, 8))

        # Bit-exact SafeTensors round-trip (exact SHA-256 of Mistral 422B local test patch).
        st_bytes = cp.export_rank_factor_safetensors(rf)
        self.assertEqual(len(st_bytes), 3892)
        self.assertEqual(
            hashlib.sha256(st_bytes).hexdigest(),
            "3477dd768306f8acbf99f2bf09895f146bee46b15057e2220a26ab4604c16e64",
        )
        # Re-importing exported SafeTensors and re-encoding produces bit-identical NTKC bytes.
        rf2 = cp.import_rank_factor_safetensors(st_bytes, zero_point=8)
        re_encoded = cp.encode_compact_rank_factor(rf2, codec_id=cp.CODEC_RANS_O0, micro_boot=b"NTKC1:Q4SVD")
        self.assertEqual(re_encoded, raw)

    def test_02_zero_micro_boot_mode_and_raw_codec(self) -> None:
        raw = MISTRAL_EXAMPLE.read_bytes()
        rf = cp.decode_compact(raw, allow_compressed=True).rank_factor
        assert rf is not None
        no_boot = cp.encode_compact_rank_factor(rf, codec_id=cp.CODEC_RANS_O0, micro_boot=b"")
        self.assertEqual(len(no_boot), 2590)
        env = cp.decode_compact(no_boot, allow_compressed=True)
        self.assertEqual(env.flags, 0)
        self.assertEqual(env.micro_boot, b"")
        self.assertEqual(cp.export_rank_factor_safetensors(env.rank_factor), cp.export_rank_factor_safetensors(rf))  # type: ignore[arg-type]

        raw_mode = cp.encode_compact_rank_factor(rf, codec_id=cp.CODEC_RAW, micro_boot=b"")
        env_raw = cp.decode_compact(raw_mode, allow_compressed=True)
        self.assertEqual(env_raw.codec_id, cp.CODEC_RAW)
        self.assertEqual(env_raw.decoded_payload, env.decoded_payload)

    def test_03_wrap_and_unpack_tkf_container_zlib_and_rans(self) -> None:
        tkf_raw = NPT_EXAMPLE.read_bytes()
        for codec in (cp.CODEC_ZLIB_DEFLATE, cp.CODEC_RANS_O0, cp.CODEC_RAW):
            packed = cp.encode_compact_tkf(tkf_raw, codec_id=codec, micro_boot=b"NTKC1:TKF")
            if codec == cp.CODEC_ZLIB_DEFLATE:
                self.assertLess(len(packed), len(tkf_raw) // 2)
            with self.assertRaises(tc.TKFSecurityError):
                cp.decode_compact(packed)
            env = cp.decode_compact(packed, allow_compressed=True)
            self.assertEqual(env.payload_kind, cp.PAYLOAD_TKF_CONTAINER)
            self.assertEqual(env.decoded_payload, tkf_raw)

    def test_04_hostile_tampering_and_bomb_guards(self) -> None:
        raw = MISTRAL_EXAMPLE.read_bytes()
        # 1. Trailing byte rejected.
        with self.assertRaises(tc.TKFSecurityError):
            cp.decode_compact(raw + b"\x00", allow_compressed=True)
        # 2. Single bit flip in micro_boot, header, or rANS stream rejected.
        for idx in (0, 4, 16, 49, len(raw) - 1):
            mut = bytearray(raw)
            mut[idx] ^= 0x01
            with self.assertRaises(tc.TKFSecurityError):
                cp.decode_compact(bytes(mut), allow_compressed=True)
        # 3. max_decoded_bytes bomb guard rejects declared size > cap.
        with self.assertRaises(tc.TKFSecurityError):
            cp.decode_compact(raw, allow_compressed=True, max_decoded_bytes=1024)
        # 4. Real zlib decompression bomb (payload expands beyond declared decoded_bytes).
        bomb_data = b"A" * 4096
        z_bomb = zlib.compress(bomb_data, level=9)
        prefix = struct.pack("<4sBBBBII", cp.COMPACT_MAGIC, 1, cp.PAYLOAD_TKF_CONTAINER, cp.CODEC_ZLIB_DEFLATE, 0, 128, len(z_bomb))
        fake_digest = hashlib.sha256(prefix + bomb_data[:128]).digest()
        with self.assertRaises(tc.TKFSecurityError):
            cp.decode_compact(prefix + fake_digest + z_bomb, allow_compressed=True)
        # 5. Reserved flags rejected.
        mut_flag = bytearray(raw)
        mut_flag[7] = 0x02
        with self.assertRaises(tc.TKFSecurityError):
            cp.decode_compact(bytes(mut_flag), allow_compressed=True)
        # 6. Non-canonical -0.0 scale rejected.
        rf = cp.decode_compact(raw, allow_compressed=True).rank_factor
        assert rf is not None
        bad_scales = struct.pack("<I", 0x80000000) + rf.scales_raw[4:]
        bad_rf = cp.RankFactorQ4(rf.name, rf.rows, rf.cols, rf.rank, rf.qbits, rf.zero_point, bad_scales, rf.u_packed, rf.v_packed)
        with self.assertRaises(tc.TKFSecurityError):
            cp.encode_compact_rank_factor(bad_rf)
        # 7. Unsafe tensor name with '..' rejected.
        bad_name_rf = cp.RankFactorQ4("../evil", rf.rows, rf.cols, rf.rank, rf.qbits, rf.zero_point, rf.scales_raw, rf.u_packed, rf.v_packed)
        with self.assertRaises(tc.TKFSecurityError):
            cp.encode_compact_rank_factor(bad_name_rf)
        # 8. Non-printable micro_boot rejected.
        with self.assertRaises(tc.TKFSecurityError):
            cp.encode_compact_rank_factor(rf, micro_boot=b"BAD\nBOOT")

    def test_05_rans_canonical_bitstream_edge_cases(self) -> None:
        # Single-symbol degenerate alphabet (freq = 4096, 0 stored freq bytes).
        syms = [7] * 64
        enc = cp.rans_o0_encode(syms, 16)
        self.assertEqual(cp.rans_o0_decode(enc, 64, 16), syms)
        # Non-zero trailing bit in 12-bit freq table (2 active symbols -> 1 stored 12-bit value -> 4 spare bits).
        syms2 = [0, 1] * 32
        enc2 = bytearray(cp.rans_o0_encode(syms2, 16))
        enc2[3] |= 0xF0  # high 4 unused bits of 2-byte packed 12-bit table
        with self.assertRaises(tc.TKFSecurityError):
            cp.rans_o0_decode(bytes(enc2), 64, 16)
        # Trailing garbage byte after state fails canonical pos==0 check.
        with self.assertRaises(tc.TKFSecurityError):
            cp.rans_o0_decode(b"\x00" + enc, 64, 16)
        # Non-canonical initial state x >= (RANS_L << 8) rejected (MUST-FIX-1).
        bad_x = struct.pack("<H", 0x0003) + struct.pack("<H", 16) + struct.pack("<I", cp.RANS_MAX_STATE)
        with self.assertRaises(tc.TKFSecurityError):
            cp.rans_o0_decode(bad_x, 1, 16)
        # Phantom unused active symbol rejected (SHOULD-FIX-1).
        phantom = struct.pack("<H", 0x0003) + struct.pack("<H", 2048) + struct.pack("<I", 1 << 24)
        with self.assertRaises(tc.TKFSecurityError):
            cp.rans_o0_decode(phantom, 1, 16)

    def test_06_audit_regressions_bomb_guard_names_and_safetensors_strictness(self) -> None:
        raw = MISTRAL_EXAMPLE.read_bytes()
        rf = cp.decode_compact(raw, allow_compressed=True).rank_factor
        assert rf is not None

        # BLOCKER-1: pre-decode bomb guard catches implied decoded length != header decoded_bytes BEFORE rANS!
        one16 = struct.pack("<HI", 0x0001, cp.RANS_L)
        bomb_body = (
            b"\x01a"
            + struct.pack("<IIHBB", 65536, 65536, 1, 4, 8)
            + struct.pack("<3f", 1.0, 1.0, 1.0)
            + struct.pack("<I", len(one16))
            + one16
            + one16
        )
        bomb_hdr = struct.pack(
            "<4sBBBBII32s",
            cp.COMPACT_MAGIC,
            1,
            cp.PAYLOAD_RANK_FACTOR_Q4,
            cp.CODEC_RANS_O0,
            0,
            1,
            len(bomb_body),
            b"\x00" * 32,
        )
        with self.assertRaisesRegex(tc.TKFSecurityError, "implied decoded length"):
            cp.decode_compact(bomb_hdr + bomb_body, allow_compressed=True, max_decoded_bytes=16)

        # BLOCKER-2 & MUST-FIX-3: trailing newline, '::', trailing ':' rejected in tensor names.
        for bad_name in ("layers.0.evil\n", "a::b", "layer:", "a..b"):
            bad_rf = cp.RankFactorQ4(bad_name, 2, 2, 1, 4, 8, rf.scales_raw, b"\x88", b"\x88")
            with self.assertRaises(tc.TKFSecurityError):
                cp.encode_compact_rank_factor(bad_rf)

        # MUST-FIX-4: strict bool/int checks on decode_compact args and MAX_FILE_BYTES cap on slices.
        with self.assertRaises(tc.TKFSecurityError):
            cp.decode_compact(raw, allow_compressed="false")  # type: ignore[arg-type]
        with self.assertRaises(tc.TKFSecurityError):
            cp.decode_compact(raw, allow_compressed=True, max_decoded_bytes=True)  # type: ignore[arg-type]

        # MUST-FIX-2: hostile SafeTensors JSON (null entry, dup key, bool shape, extra key, slack bytes, NaN).
        def _mk_st(hdr_bytes: bytes, body: bytes) -> bytes:
            return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + body

        # Null entry must raise TKFSecurityError, never AttributeError!
        with self.assertRaises(tc.TKFSecurityError):
            cp.import_rank_factor_safetensors(_mk_st(b'{"a::scales":null,"a::u_q4":null,"a::v_q4":null}', b""))
        # Duplicate JSON key rejected.
        with self.assertRaises(tc.TKFSecurityError):
            cp.import_rank_factor_safetensors(
                _mk_st(
                    b'{"a::scales":{"dtype":"F32","shape":[3],"data_offsets":[0,12]},'
                    b'"a::scales":{"dtype":"F32","shape":[3],"data_offsets":[0,12]},'
                    b'"a::u_q4":{"dtype":"U8","shape":[1],"data_offsets":[12,13]},'
                    b'"a::v_q4":{"dtype":"U8","shape":[1],"data_offsets":[13,14]}}',
                    b"\x00" * 14,
                )
            )
        # Bool in shape rejected.
        with self.assertRaises(tc.TKFSecurityError):
            cp.import_rank_factor_safetensors(
                _mk_st(
                    b'{"a::scales":{"dtype":"F32","shape":[3],"data_offsets":[0,12]},'
                    b'"a::u_q4":{"dtype":"U8","shape":[true],"data_offsets":[12,13]},'
                    b'"a::v_q4":{"dtype":"U8","shape":[1],"data_offsets":[13,14]}}',
                    struct.pack("<3f", 1.0, 1.0, 1.0) + b"\x88\x88",
                )
            )
        # Overlapping offsets / trailing slack rejected.
        with self.assertRaises(tc.TKFSecurityError):
            cp.import_rank_factor_safetensors(
                _mk_st(
                    b'{"a::scales":{"dtype":"F32","shape":[3],"data_offsets":[0,12]},'
                    b'"a::u_q4":{"dtype":"U8","shape":[1],"data_offsets":[12,13]},'
                    b'"a::v_q4":{"dtype":"U8","shape":[1],"data_offsets":[12,13]}}',
                    struct.pack("<3f", 1.0, 1.0, 1.0) + b"\x88\x00\x00",
                )
            )
        # SHOULD-FIX-2: truncated zlib stream with huge declared decoded_bytes fails cleanly without 16 MiB alloc.
        trunc_z = zlib.compress(b"A" * 100, level=9)[:-8]
        t_hdr = struct.pack(
            "<4sBBBBII32s",
            cp.COMPACT_MAGIC,
            1,
            cp.PAYLOAD_TKF_CONTAINER,
            cp.CODEC_ZLIB_DEFLATE,
            0,
            tc.MAX_FILE_BYTES,
            len(trunc_z),
            b"\x00" * 32,
        )
        with self.assertRaises(tc.TKFSecurityError):
            cp.decode_compact(t_hdr + trunc_z, allow_compressed=True)


if __name__ == "__main__":
    unittest.main()
