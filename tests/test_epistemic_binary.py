"""Unit and hostile binary security tests for NAGI-TKF v1-rc1 epistemic sections (EROL/KOBJ/OPDF/CERT)."""

from __future__ import annotations

import hashlib
import pathlib
import struct
import tempfile
import unittest

from nagi_tkf import core
from nagi_tkf import epistemic_kernel as ek
from nagi_tkf.mmap_engine import MmapTKF


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
OPENAI_EXAMPLE = REPO_ROOT / "examples" / "openai-sac-atg.ntkf"
NPT_EXAMPLE = REPO_ROOT / "examples" / "nagi-npt-cqa.ntkf"
DISCOVERIES_EXAMPLE = REPO_ROOT / "examples" / "nagi-tkf-discoveries.ntkf"


def _reassemble(raw: bytes, overrides: dict[bytes, bytes]) -> bytes:
    """Reassemble a valid-Merkle 19-section v1-rc1 binary replacing selected section payloads."""
    mv = memoryview(raw)
    profile, _, toc = core.parse_and_verify_header_toc(mv)
    sec_count = len(core.CANONICAL_TAGS)
    hdr_toc = core.HEADER_SIZE + sec_count * core.TOC_ENTRY_SIZE
    cursor = hdr_toc
    toc_buf = bytearray()
    body = bytearray()
    for tag in core.CANONICAL_TAGS:
        off0, blen0, _ = toc[tag]
        payload = overrides[tag] if tag in overrides else bytes(mv[off0 : off0 + blen0])
        aligned = core.align_up(cursor, core.SECTION_ALIGN)
        body.extend(b"\x00" * (aligned - cursor))
        sha = hashlib.sha256(payload).digest()
        toc_buf.extend(core._TOC_STRUCT.pack(tag, 0, aligned, len(payload), sha))
        body.extend(payload)
        cursor = aligned + len(payload)
    hdr_prefix = core._HDR_PREFIX_STRUCT.pack(
        core.MAGIC,
        core.MINOR_VERSION,
        profile,
        0,
        sec_count,
        0,
        cursor,
        hdr_toc,
        0,
        b"\x00" * 16,
    )
    merkle = hashlib.sha256(hdr_prefix + bytes(toc_buf)).digest()
    return hdr_prefix + merkle + bytes(toc_buf) + bytes(body)


class TestUnifiedEpistemicBinaryRoundTrip(unittest.TestCase):
    def test_all_three_bundled_examples_verify_and_roundtrip_bit_exact(self) -> None:
        for path, min_kobj, min_opdf in (
            (OPENAI_EXAMPLE, 2, 0),
            (NPT_EXAMPLE, 2, 0),
            (DISCOVERIES_EXAMPLE, 70, 3),
        ):
            self.assertTrue(path.exists(), f"Missing bundled example {path.name}")
            raw = core.read_bounded_regular_file(path, core.MAX_FILE_BYTES)
            doc = core.decode_tkf(raw)
            self.assertEqual(core.encode_tkf(doc), raw)
            self.assertIsNotNone(doc.verified_kb)
            assert doc.verified_kb is not None
            self.assertGreaterEqual(len(doc.knowledge_records), min_kobj)
            self.assertEqual(len(doc.verified_kb.op_defs), min_opdf)
            self.assertEqual(len(doc.edge_roles), len(doc.edges.dst))

            with MmapTKF(path) as mm:
                self.assertEqual(mm.kobj_count(), len(doc.knowledge_records))
                self.assertEqual(mm.opdf_count(), min_opdf)
                self.assertEqual(mm.cert_count(), sum(len(r.steps) for r in doc.knowledge_records))
                with mm.erol_view() as ev:
                    self.assertEqual(len(ev), len(doc.edges.dst))
                    self.assertEqual(tuple(ev), doc.edge_roles)
                vkb = mm.verify_epistemic()
                self.assertEqual(vkb.kb_sha256, doc.verified_kb.kb_sha256)
                full = mm.verify_full()
                self.assertEqual(full.root_merkle_sha256, doc.root_merkle_sha256)


class TestHostileEpistemicBinaryTampering(unittest.TestCase):
    def setUp(self) -> None:
        self.valid_bytes = DISCOVERIES_EXAMPLE.read_bytes()
        _, _, self.toc = core.parse_and_verify_header_toc(memoryview(self.valid_bytes))

    def test_reject_trailing_slack_byte(self) -> None:
        with self.assertRaises(core.TKFSecurityError):
            core.decode_tkf(self.valid_bytes + b"\x00")

    def test_reject_header_reserved_byte_smuggling(self) -> None:
        bad = bytearray(self.valid_bytes)
        bad[32] = 1
        with self.assertRaises(core.TKFSecurityError):
            core.decode_tkf(bytes(bad))

    def test_reject_bitflip_in_each_epistemic_section(self) -> None:
        for tag in (b"EROL", b"KOBJ", b"OPDF", b"CERT"):
            off, blen, _ = self.toc[tag]
            self.assertGreater(blen, 0)
            bad = bytearray(self.valid_bytes)
            bad[off + blen - 1] ^= 0x01
            with self.assertRaises(core.TKFSecurityError, msg=f"bitflip in {tag!r} not rejected"):
                core.decode_tkf(bytes(bad))

    def test_reject_nonzero_inter_section_padding(self) -> None:
        hdr_toc = core.HEADER_SIZE + len(core.CANONICAL_TAGS) * core.TOC_ENTRY_SIZE
        first_off = self.toc[core.CANONICAL_TAGS[0]][0]
        self.assertGreater(first_off, hdr_toc)
        bad = bytearray(self.valid_bytes)
        bad[hdr_toc] = 0xFF
        with self.assertRaises(core.TKFSecurityError):
            core.decode_tkf(bytes(bad))

    def test_reject_rehashed_invalid_erol_enum(self) -> None:
        off, blen, _ = self.toc[b"EROL"]
        erol = bytearray(self.valid_bytes[off : off + blen])
        erol[64] = 99
        bad = _reassemble(self.valid_bytes, {b"EROL": bytes(erol)})
        with self.assertRaises(core.TKFSecurityError):
            core.decode_tkf(bad)

    def test_reject_rehashed_float_smuggled_in_cert_blob(self) -> None:
        rec = ek.KnowledgeRecord(
            record_id="lem:t1",
            kind="LEMMA",
            title="Test",
            assumptions=(),
            uses=(),
            statement={"lhs": ek.e_const(1), "rhs": ek.e_const(1)},
            steps=({"rule": "POLY_EQ", "lhs": ek.e_const(1), "rhs": ek.e_const(1)},),
        )
        raw = core.with_epistemic_payload(self.valid_bytes, [rec])
        _, _, toc = core.parse_and_verify_header_toc(memoryview(raw))
        off, blen, _ = toc[b"CERT"]
        cert = bytearray(raw[off : off + blen])
        idx = cert.find(b'"1"')
        self.assertGreater(idx, 64)
        cert[idx : idx + 3] = b"1.0"
        blob_start = core.align_up(64 + core._CERT_ROW.size, core.SECTION_ALIGN)
        new_sha = hashlib.sha256(bytes(cert[blob_start:])).digest()
        cert[64 + 8 : 64 + 40] = new_sha
        bad = _reassemble(raw, {b"CERT": bytes(cert)})
        with self.assertRaises(core.TKFSecurityError):
            core.decode_tkf(bad)

    def test_mmap_lazy_verify_catches_tampered_cert_on_touch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "tampered.ntkf"
            bad = bytearray(self.valid_bytes)
            off, blen, _ = self.toc[b"CERT"]
            bad[off + blen - 1] ^= 0x55
            p.write_bytes(bytes(bad))
            with MmapTKF(p) as mm:
                with self.assertRaises(core.TKFSecurityError):
                    mm.verify_epistemic()

    def test_mmap_gaps_truncated_kobj_smuggled_steps_n_uses_and_closed_handle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. Inter-section gap smuggling before ARTS rejected by MmapTKF.verify_epistemic()
            p_gap = pathlib.Path(td) / "gap.ntkf"
            bad = bytearray(self.valid_bytes)
            hdr_toc = core.HEADER_SIZE + len(core.CANONICAL_TAGS) * core.TOC_ENTRY_SIZE
            bad[hdr_toc] = 0xAA
            p_gap.write_bytes(bytes(bad))
            with MmapTKF(p_gap) as mm:
                with self.assertRaises(core.TKFSecurityError):
                    mm.verify_epistemic()

            # 2. 0-byte KOBJ raises TKFSecurityError (not struct.error) on kobj_count()
            trunc_bytes = _reassemble(self.valid_bytes, {b"KOBJ": b""})
            p_trunc = pathlib.Path(td) / "trunc_kobj.ntkf"
            p_trunc.write_bytes(trunc_bytes)
            with MmapTKF(p_trunc) as mm:
                with self.assertRaises(core.TKFSecurityError):
                    mm.kobj_count()

            # 3. Closed MmapTKF handle raises TKFSecurityError (not TypeError)
            mm_closed = MmapTKF(DISCOVERIES_EXAMPLE)
            mm_closed.close()
            with self.assertRaises(core.TKFSecurityError):
                mm_closed.section_view(b"KOBJ")
            with self.assertRaises(core.TKFSecurityError):
                mm_closed.verify_epistemic()

        # 4. KOBJ JSON blob with smuggled "steps" key rejected fail-closed
        rec = ek.KnowledgeRecord(
            record_id="ax:k1",
            kind="AXIOM",
            title="Ax",
            assumptions=(),
            uses=(),
            statement={},
            steps=(),
        )
        raw = core.with_epistemic_payload(self.valid_bytes, [rec])
        smuggled_json = core._canonical_json_encode(
            {
                "record_id": "ax:k1",
                "kind": "AXIOM",
                "title": "Ax",
                "assumptions": [],
                "uses": [],
                "statement": {},
                "metadata": {},
                "steps": ["SMUGGLED"],
            }
        )
        k_hdr = core._KOBJ_HDR64.pack(1, 0, len(smuggled_json), 0, b"\x00" * 48)
        k_row = core._KOBJ_ROW.pack(
            0, 0, 0, rec.mdl_cost(), bytes.fromhex(rec.structural_sha256()), bytes.fromhex(rec.record_sha256()), 0, len(smuggled_json)
        )
        k_sec = bytearray(k_hdr + k_row)
        core._pad_to(k_sec, core.SECTION_ALIGN)
        k_sec.extend(struct.pack("<2I", 0, 0))
        core._pad_to(k_sec, core.SECTION_ALIGN)
        k_sec.extend(smuggled_json)
        smuggled_bytes = _reassemble(raw, {b"KOBJ": bytes(k_sec)})
        with self.assertRaises(core.TKFSecurityError):
            core.decode_tkf(smuggled_bytes)

        # 5. n_uses > n_kobj^2 rejected fail-closed
        bad_uses_hdr = core._KOBJ_HDR64.pack(1, 5, 0, 0, b"\x00" * 48)
        bad_uses_bytes = _reassemble(raw, {b"KOBJ": bad_uses_hdr})
        with self.assertRaises(core.TKFSecurityError):
            core.decode_tkf(bad_uses_bytes)

    def test_hostile_erol_view_header_bounds_noncanonical_dup_keys_and_huge_int(self) -> None:
        # 1. PoC A: MmapTKF.erol_view() rejects illegal role byte > 6 and releases view cleanly
        off, blen, _ = self.toc[b"EROL"]
        bad_erol = bytearray(self.valid_bytes[off : off + blen])
        bad_erol[64] = 99
        raw_bad_erol = _reassemble(self.valid_bytes, {b"EROL": bytes(bad_erol)})
        with tempfile.TemporaryDirectory() as td:
            p_erol = pathlib.Path(td) / "bad_erol.ntkf"
            p_erol.write_bytes(raw_bad_erol)
            with MmapTKF(p_erol) as mm:
                with self.assertRaises(core.TKFSecurityError):
                    mm.erol_view()

            # 2. PoC B & K: kobj_count / opdf_count / cert_count reject impossible header bounds
            raw_bad_k = _reassemble(self.valid_bytes, {b"KOBJ": core._KOBJ_HDR64.pack(1, 999999, 99999999, 0, b"\x00" * 48)})
            raw_bad_o = _reassemble(self.valid_bytes, {b"OPDF": core._OPDF_HDR64.pack(1, 99999999, 0, b"\x00" * 52)})
            raw_bad_c = _reassemble(self.valid_bytes, {b"CERT": core._CERT_HDR64.pack(1, 99999999, 0, b"\x00" * 52)})
            for fname, payload, method in (
                ("bk.ntkf", raw_bad_k, "kobj_count"),
                ("bo.ntkf", raw_bad_o, "opdf_count"),
                ("bc.ntkf", raw_bad_c, "cert_count"),
            ):
                pf = pathlib.Path(td) / fname
                pf.write_bytes(payload)
                with MmapTKF(pf) as mm:
                    with self.assertRaises(core.TKFSecurityError):
                        getattr(mm, method)()

        # 3. Build single-record container to test PoC F (whitespace), PoC G (unsorted keys),
        #    PoC J (duplicate keys), and PoC I (5000-digit integer ValueError -> TKFSecurityError)!
        rec = ek.KnowledgeRecord(
            record_id="lem:canon1",
            kind="LEMMA",
            title="Canon",
            assumptions=(),
            uses=(),
            statement={"lhs": ek.e_const(1), "rhs": ek.e_const(1)},
            steps=({"rule": "POLY_EQ", "lhs": ek.e_const(1), "rhs": ek.e_const(1)},),
        )
        raw = core.with_epistemic_payload(self.valid_bytes, [rec])

        def _craft_cert(blob: bytes) -> bytes:
            c_sha = hashlib.sha256(blob).digest()
            c_hdr = core._CERT_HDR64.pack(1, len(blob), 0, b"\x00" * 52)
            c_row = core._CERT_ROW.pack(core.STEP_RULE_ENUM["POLY_EQ"], 0, 0, 0, c_sha, 0, len(blob))
            sec = bytearray(c_hdr + c_row)
            core._pad_to(sec, core.SECTION_ALIGN)
            sec.extend(blob)
            return _reassemble(raw, {b"CERT": bytes(sec)})

        # PoC F: extra whitespace in CERT JSON
        ws_blob = b'{"lhs": {"op":"const","val":"1"},"rhs":{"op":"const","val":"1"},"rule":"POLY_EQ"}'
        with self.assertRaises(core.TKFSecurityError):
            core.decode_tkf(_craft_cert(ws_blob))

        # PoC G: unsorted keys in CERT JSON
        unsorted_blob = b'{"rule":"POLY_EQ","lhs":{"op":"const","val":"1"},"rhs":{"op":"const","val":"1"}}'
        with self.assertRaises(core.TKFSecurityError):
            core.decode_tkf(_craft_cert(unsorted_blob))

        # PoC J: duplicate keys in CERT JSON
        dup_blob = b'{"lhs":{"op":"const","val":"1"},"rhs":{"op":"const","val":"2"},"rhs":{"op":"const","val":"1"},"rule":"POLY_EQ"}'
        with self.assertRaises(core.TKFSecurityError):
            core.decode_tkf(_craft_cert(dup_blob))

        # PoC I: 5000-digit JSON integer literal raises TKFSecurityError (NOT unhandled ValueError!)
        huge_int_blob = b'{"lhs":{"op":"const","val":' + (b"9" * 5000) + b'},"rhs":{"op":"const","val":"1"},"rule":"POLY_EQ"}'
        with self.assertRaises(core.TKFSecurityError):
            core.decode_tkf(_craft_cert(huge_int_blob))


if __name__ == "__main__":
    unittest.main()
