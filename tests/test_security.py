"""Adversarial security, ReDoS, 64B alignment, k-bit, MmapTKF, MmapPack, and invariant test suite for NAGI-TKF v1-rc1."""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import pathlib
import struct
import sys
import tempfile
import time
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from nagi_tkf import core as tc  # noqa: E402
from nagi_tkf import latex_compiler as compiler  # noqa: E402
from nagi_tkf import tensor_factor as tf  # noqa: E402
from nagi_tkf.mmap_engine import MmapTKF  # noqa: E402
from nagi_tkf.pack import MmapPack, pack_documents  # noqa: E402


def _minimal_valid_doc(profile: int = tc.PROFILE_VERBATIM) -> tc.TKFDocument:
    syms = sorted(["doc.tex", "eq:1", "x", "y", "+"])
    smap = {s: i for i, s in enumerate(syms)}
    arts = [tc.ArtifactRec(0, 0, 0, 12, hashlib.sha256(b"hello world!").digest(), smap["doc.tex"])]
    if profile == tc.PROFILE_SEMANTIC_TENSOR:
        nodes = [
            tc.NodeRec(0, 0, 0, 0, tc.NONE_U32, tc.NONE_U32, tc.NONE_U32, 0, 0, 12, 0, 0, 0, 0),
            tc.NodeRec(
                1, 9, tc.NODE_FLAG_HAS_LABEL | tc.NODE_FLAG_HAS_MATH_AST, 1, 0,
                smap["eq:1"], tc.NONE_U32, 0, 0, 12, 0, 0, 0, 1,
            ),
        ]
        tokens: list[int] = []
    else:
        nodes = [
            tc.NodeRec(0, 0, 0, 0, tc.NONE_U32, tc.NONE_U32, tc.NONE_U32, 0, 0, 12, 0, 1, 0, 0),
            tc.NodeRec(
                1, 9, tc.NODE_FLAG_HAS_LABEL | tc.NODE_FLAG_HAS_MATH_AST, 1, 0,
                smap["eq:1"], tc.NONE_U32, 0, 0, 12, 1, 2, 0, 1,
            ),
        ]
        tokens = [smap["x"], tc.TOKEN_MATH_BIT | 0, smap["y"]]
    math_exprs = [tc.MathExprRec(0, 1, 0, 0, 1, 0, 3, smap["eq:1"], 3)]
    mast = [
        tc.MastNodeRec(0, 2, 0, tc.NONE_U32, tc.NONE_U32),
        tc.MastNodeRec(1, 0, 1, 0, smap["x"]),
        tc.MastNodeRec(3, 0, 1, 0, smap["+"]),
    ]
    edges = tc.EdgeCSR(2, (0, 1, 1), (1,), (0,), (1,))
    hype = tc.HypergraphRec((0,), (1,), (0, 2), (0, 1), (0, 1))
    smtx = tc.SymMatrixCSR(2, len(syms), (0, 0, 2), (smap["+"], smap["x"]), (1, 1))
    rels = tc.RelationTensor(
        head_node=(1,),
        rel_type=(tc.REL_TYPE_BY_NAME["CONTAINS_TERM"],),
        tail_is_node=(False,),
        tail_id=(smap["x"],),
        scope_node=(0,),
        weight=(2,),
    )
    ft = tc.FactorTensor(
        num_nodes=2,
        num_concepts=2,
        rank=1,
        concept_sym_ids=tuple(sorted((smap["x"], smap["y"]))),
        sigma=(1.0,),
        s_u=(0.01,),
        s_v=(0.01,),
        q_u=bytes([10, 100]),
        q_v=bytes([100, 50]),
        res_scale=0.001,
        res_node=(1,),
        res_concept=(0,),
        res_q16=(120,),
        energy_retained_pct=95.0,
        frob_rel_err=0.22,
    )
    feat = [0.0] * (2 * tc.FEAT_DIMS)
    covg = [tc.CoverageRec(0, 12, 12, 11, 11, 0)]
    return tc.TKFDocument(
        arts, syms, nodes, tokens, math_exprs, mast, edges, hype, smtx, feat, covg,
        profile=profile, relations=rels, factor=ft,
        edge_roles=(tc.EDGE_ROLE_ENUM["CONTEXTUAL_REF"],),
    )


def _resign_envelope(buf: bytearray) -> bytes:
    """Recompute section SHA-256s + header Merkle hash for tests attacking post-hash validation."""
    sec_count = struct.unpack_from("<H", buf, 12)[0]
    hdr_toc = tc.HEADER_SIZE + sec_count * tc.TOC_ENTRY_SIZE
    struct.pack_into("<Q", buf, 16, len(buf))
    struct.pack_into("<I", buf, 24, hdr_toc)
    for i in range(sec_count):
        base = tc.HEADER_SIZE + i * tc.TOC_ENTRY_SIZE
        off, blen = struct.unpack_from("<QQ", buf, base + 8)
        sha = hashlib.sha256(buf[off : off + blen]).digest()
        buf[base + 24 : base + 56] = sha
    merkle = hashlib.sha256(bytes(buf[0:48]) + bytes(buf[tc.HEADER_SIZE:hdr_toc])).digest()
    buf[48:80] = merkle
    return bytes(buf)


def _toc_entry(buf: bytes | bytearray, tag: bytes) -> Tuple[int, int, int]:
    idx = tc.CANONICAL_TAGS.index(tag)
    base = tc.HEADER_SIZE + idx * tc.TOC_ENTRY_SIZE
    off, blen = struct.unpack_from("<QQ", buf, base + 8)
    return idx, off, blen


class TestTKFSecurity(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = _minimal_valid_doc(tc.PROFILE_VERBATIM)
        self.raw = tc.encode_tkf(self.doc)
        self.sdoc = _minimal_valid_doc(tc.PROFILE_SEMANTIC_TENSOR)
        self.sraw = tc.encode_tkf(self.sdoc)

    def test_01_valid_roundtrip_deterministic_both_profiles(self) -> None:
        self.assertEqual(tc.encode_tkf(tc.decode_tkf(self.raw)), self.raw)
        self.assertEqual(tc.encode_tkf(tc.decode_tkf(self.sraw)), self.sraw)

    def test_02_reject_truncated_header(self) -> None:
        with self.assertRaises(tc.TKFSecurityError):
            tc.decode_tkf(self.raw[:40])

    def test_03_reject_bad_magic(self) -> None:
        b = bytearray(self.raw)
        b[0:4] = b"PDF%"
        with self.assertRaises(tc.TKFSecurityError):
            tc.decode_tkf(b)

    def test_04_reject_polyglot_trailing_bytes(self) -> None:
        with self.assertRaises(tc.TKFSecurityError):
            tc.decode_tkf(self.raw + b"\x00PK\x03\x04smuggled")

    def test_05_reject_header_merkle_tamper(self) -> None:
        b = bytearray(self.raw)
        b[50] ^= 0x01
        with self.assertRaises(tc.TKFSecurityError):
            tc.decode_tkf(b)

    def test_06_reject_payload_bitflip(self) -> None:
        b = bytearray(self.raw)
        b[-1] ^= 0x80
        with self.assertRaises(tc.TKFSecurityError):
            tc.decode_tkf(b)

    def test_07_reject_unknown_profile_flags_and_reserved(self) -> None:
        b = bytearray(self.raw)
        b[10] = 2  # invalid profile
        with self.assertRaises(tc.TKFSecurityError):
            tc.decode_tkf(_resign_envelope(b))
        b2 = bytearray(self.raw)
        b2[11] = 1  # non-zero reserved flags
        with self.assertRaises(tc.TKFSecurityError):
            tc.decode_tkf(_resign_envelope(b2))

    def test_08_reject_section_compression_flag(self) -> None:
        b = bytearray(self.raw)
        struct.pack_into("<I", b, tc.HEADER_SIZE + 4, 1)
        with self.assertRaises(tc.TKFSecurityError):
            tc.decode_tkf(_resign_envelope(b))

    def test_09_reject_section_gap_smuggling(self) -> None:
        b = bytearray(self.raw)
        sec_count = len(tc.CANONICAL_TAGS)
        hdr_toc = tc.HEADER_SIZE + sec_count * tc.TOC_ENTRY_SIZE
        # Insert 64 zero bytes before section 0 (violates minimal align_up(hdr_toc, 64)!)
        b[hdr_toc:hdr_toc] = b"\x00" * 64
        for i in range(sec_count):
            base = tc.HEADER_SIZE + i * tc.TOC_ENTRY_SIZE
            off = struct.unpack_from("<Q", b, base + 8)[0]
            struct.pack_into("<Q", b, base + 8, off + 64)
        with self.assertRaises(tc.TKFSecurityError):
            tc.decode_tkf(_resign_envelope(b))

    def test_10_reject_oversized_file(self) -> None:
        b = bytearray(tc.MAX_FILE_BYTES + 1)
        with self.assertRaises(tc.TKFSecurityError):
            tc.decode_tkf(b)

    def test_11_reject_path_traversal_artifact_name(self) -> None:
        d = _minimal_valid_doc()
        d.symbols = sorted(["../etc/passwd", "eq:1", "x", "y", "+"])
        smap = {s: i for i, s in enumerate(d.symbols)}
        d.artifacts = [tc.ArtifactRec(0, 0, 0, 12, hashlib.sha256(b"x").digest(), smap["../etc/passwd"])]
        with self.assertRaises(tc.TKFSecurityError):
            tc.encode_tkf(d)

    def test_12_reject_trojan_source_bidi_override(self) -> None:
        d = _minimal_valid_doc()
        d.symbols = sorted(["doc.tex", "eq:1", "x\u202ey", "y", "+"])
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d)

    def test_13_reject_c0_c1_esc_nul_in_symt(self) -> None:
        for bad in ("x\x00y", "x\x1b[31my", "x\x0dy", "x\x7fy", "x\x9by"):
            d = _minimal_valid_doc()
            d.symbols = sorted(["doc.tex", "eq:1", bad, "y", "+"])
            with self.assertRaises(tc.TKFSecurityError):
                tc.validate_document(d)

    def test_14_reject_unsorted_or_duplicate_symt(self) -> None:
        d = _minimal_valid_doc()
        d.symbols = list(reversed(d.symbols))
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d)

    def test_15_reject_node_parent_cycle(self) -> None:
        d = _minimal_valid_doc()
        n0, n1 = d.nodes[0], d.nodes[1]
        d.nodes = [
            tc.NodeRec(0, n0.kind, n0.flags, 0, 1, n0.label_sym_id, n0.title_sym_id, 0, 0, 12, 0, 1, 0, 0),
            tc.NodeRec(1, n1.kind, n1.flags, 1, 0, n1.label_sym_id, n1.title_sym_id, 0, 0, 12, 1, 2, 0, 1),
        ]
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d)

    def test_16_reject_mast_cyclic_forward_and_multiroot(self) -> None:
        d = _minimal_valid_doc()
        d.mast_nodes = [
            tc.MastNodeRec(0, 1, 0, tc.NONE_U32, tc.NONE_U32),
            tc.MastNodeRec(1, 0, 1, 2, 0),
            tc.MastNodeRec(3, 0, 1, 1, 0),
        ]
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d)
        d2 = _minimal_valid_doc()
        d2.mast_nodes = [
            tc.MastNodeRec(0, 1, 0, tc.NONE_U32, tc.NONE_U32),
            tc.MastNodeRec(1, 0, 1, 0, 0),
            tc.MastNodeRec(3, 0, 0, tc.NONE_U32, 0),
        ]
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d2)

    def test_17_reject_mast_depth_bomb_arity_and_orphans(self) -> None:
        d = _minimal_valid_doc()
        d.mast_nodes = [
            tc.MastNodeRec(0, 2, 0, tc.NONE_U32, tc.NONE_U32),
            tc.MastNodeRec(1, 0, tc.MAX_AST_DEPTH + 1, 0, 0),
            tc.MastNodeRec(3, 0, 1, 0, 0),
        ]
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d)
        d2 = _minimal_valid_doc()
        d2.mast_nodes = [
            tc.MastNodeRec(0, 9, 0, tc.NONE_U32, tc.NONE_U32),
            tc.MastNodeRec(1, 0, 1, 0, 0),
            tc.MastNodeRec(3, 0, 1, 0, 0),
        ]
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d2)
        d3 = _minimal_valid_doc()
        d3.mast_nodes.append(tc.MastNodeRec(99, 0, 99, tc.NONE_U32, 99999))
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d3)

    def test_18_reject_nan_and_inf_in_feat(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            d = _minimal_valid_doc()
            d.features[3] = bad
            with self.assertRaises(tc.TKFSecurityError):
                tc.validate_document(d)

    def test_19_reject_ecsr_unsorted_duplicate_and_zero_weight(self) -> None:
        d = _minimal_valid_doc()
        d.edges = tc.EdgeCSR(2, (0, 2, 2), (1, 1), (0, 0), (1, 1))
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d)
        d2 = _minimal_valid_doc()
        d2.edges = tc.EdgeCSR(2, (0, 1, 1), (1,), (0,), (0,))
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d2)

    def test_20_reject_smtx_zero_freq(self) -> None:
        d = _minimal_valid_doc()
        d.sym_matrix = tc.SymMatrixCSR(2, len(d.symbols), (0, 0, 1), (0,), (0,))
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d)

    def test_21_reject_integer_overflow_symt_count_wire(self) -> None:
        b = bytearray(self.raw)
        _, symt_off, _ = _toc_entry(b, b"SYMT")
        struct.pack_into("<I", b, symt_off, 0xFFFFFFFF)
        with self.assertRaises(tc.TKFSecurityError):
            tc.decode_tkf(_resign_envelope(b))

    def test_22_reject_invalid_utf8_in_symt_wire(self) -> None:
        b = bytearray(self.raw)
        _, symt_off, symt_len = _toc_entry(b, b"SYMT")
        b[symt_off + symt_len - 1] = 0xFF
        with self.assertRaises(tc.TKFSecurityError):
            tc.decode_tkf(_resign_envelope(b))

    def test_23_reject_unknown_node_and_math_flags(self) -> None:
        d = _minimal_valid_doc()
        d.nodes[0] = dataclasses.replace(d.nodes[0], flags=0x80)
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d)
        d2 = _minimal_valid_doc()
        d2.math_exprs[0] = dataclasses.replace(d2.math_exprs[0], flags=0x01)
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d2)

    def test_24_reject_node_depth_mismatch_and_span_overflow(self) -> None:
        d = _minimal_valid_doc()
        d.nodes[1] = dataclasses.replace(d.nodes[1], depth=3)
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d)
        d2 = _minimal_valid_doc()
        d2.nodes[1] = dataclasses.replace(d2.nodes[1], src_byte_end=9999)
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d2)

    def test_25_reject_negative_offsets_with_security_error(self) -> None:
        d = _minimal_valid_doc()
        d.nodes[0] = dataclasses.replace(d.nodes[0], tok_offset=-1)
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d)

    def test_26_reject_duplicate_hype_and_covg(self) -> None:
        d = _minimal_valid_doc()
        d.hyperedges = tc.HypergraphRec((0,), (1,), (0, 2), (1, 1), (0, 0))
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d)
        d2 = _minimal_valid_doc()
        d2.coverage = [tc.CoverageRec(0, 12, 12, 11, 11, 0), tc.CoverageRec(0, 12, 12, 11, 11, 0)]
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d2)
        d3 = _minimal_valid_doc()
        d3.coverage = [tc.CoverageRec(0, 99, 12, 11, 11, 0)]
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d3)

    def test_27_bounded_regular_file_reader_rejects_oversize_and_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = pathlib.Path(tmp)
            with self.assertRaises(tc.TKFSecurityError):
                tc.read_bounded_regular_file(tdir, 1024)
            probe = tdir / "probe.bin"
            probe.write_bytes(b"A" * 2048)
            self.assertEqual(len(tc.read_bounded_regular_file(probe, 2048)), 2048)
            with self.assertRaises(tc.TKFSecurityError):
                tc.read_bounded_regular_file(probe, 1024)

    def test_28_linear_math_scanner_zero_redos(self) -> None:
        for payload in (r"\begin{equation}" * 4000, r"\[" * 4000, r"\(" * 4000, "$" * 4000):
            t0 = time.perf_counter()
            spans = compiler.iter_math_spans_linear(payload)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(spans, [])
            self.assertLess(dt_ms, 100.0, f"Potential ReDoS: {dt_ms:.1f} ms")

    def test_29_kbit_reject_nonzero_tail_padding_nonminimal_k_and_k_gt_32(self) -> None:
        # 3 values of 3 bits = 9 bits -> 2 bytes, upper 7 bits of byte 1 MUST be 0!
        packed = tc.pack_kbit([5, 3, 7], 3)
        self.assertEqual(tc.unpack_kbit_canonical(packed, 3, 3), (5, 3, 7))
        bad = bytearray(packed)
        bad[-1] |= 0x80  # set unused trailing padding bit!
        with self.assertRaises(tc.TKFSecurityError):
            tc.unpack_kbit(bad, 3, 3)
        # Non-minimal k (packing [1, 2] at k=5 instead of k=2) MUST fail closed!
        wide = tc.pack_kbit([1, 2], 5)
        with self.assertRaises(tc.TKFSecurityError):
            tc.unpack_kbit_canonical(wide, 2, 5)
        # k > 32 MUST fail closed!
        with self.assertRaises(tc.TKFSecurityError):
            tc.pack_kbit([1], 33)
        with self.assertRaises(tc.TKFSecurityError):
            tc.unpack_kbit(b"\x00" * 5, 1, 33)

    def test_30_reject_semantic_profile_with_nonzero_toks(self) -> None:
        d = _minimal_valid_doc(tc.PROFILE_VERBATIM)
        d.profile = tc.PROFILE_SEMANTIC_TENSOR
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d)
        # Wire attack: flip profile byte on VERBATIM file to SEMANTIC_TENSOR
        b = bytearray(self.raw)
        b[10] = tc.PROFILE_SEMANTIC_TENSOR
        with self.assertRaises(tc.TKFSecurityError):
            tc.decode_tkf(_resign_envelope(b))

    def test_31_reject_fact_nan_inf_unsorted_and_oob_residuals(self) -> None:
        for bad in (float("nan"), float("inf"), -1.0):
            d = _minimal_valid_doc()
            d.factor = dataclasses.replace(d.factor, sigma=(bad,))
            with self.assertRaises(tc.TKFSecurityError):
                tc.validate_document(d)
            d2 = _minimal_valid_doc()
            d2.factor = dataclasses.replace(d2.factor, s_u=(bad,))
            with self.assertRaises(tc.TKFSecurityError):
                tc.validate_document(d2)
            d3 = _minimal_valid_doc()
            d3.factor = dataclasses.replace(d3.factor, res_scale=bad)
            with self.assertRaises(tc.TKFSecurityError):
                tc.validate_document(d3)
        # Out-of-bounds residual concept index
        d4 = _minimal_valid_doc()
        d4.factor = dataclasses.replace(d4.factor, res_concept=(99,))
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d4)
        # Zero residual q16 forbidden
        d5 = _minimal_valid_doc()
        d5.factor = dataclasses.replace(d5.factor, res_q16=(0,))
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d5)

    def test_32_reject_relt_unsorted_duplicate_zero_weight_and_oob(self) -> None:
        d = _minimal_valid_doc()
        d.relations = tc.RelationTensor((1, 1), (5, 5), (False, False), (0, 0), (0, 0), (1, 1))
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d)
        d2 = _minimal_valid_doc()
        d2.relations = tc.RelationTensor((1,), (5,), (False,), (0,), (0,), (0,))
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d2)
        d3 = _minimal_valid_doc()
        d3.relations = tc.RelationTensor((1,), (5,), (True,), (999,), (0,), (1,))
        with self.assertRaises(tc.TKFSecurityError):
            tc.validate_document(d3)

    def test_33_reject_nonzero_64b_alignment_padding_smuggling(self) -> None:
        # Inter-section padding between TOC (1,200B) and BOOT (1,216B): bytes [1200:1216] MUST be 0x00!
        b = bytearray(self.raw)
        hdr_toc = tc.HEADER_SIZE + len(tc.CANONICAL_TAGS) * tc.TOC_ENTRY_SIZE
        _, boot_off, _ = _toc_entry(b, b"BOOT")
        self.assertGreater(boot_off, hdr_toc)
        b[hdr_toc] = 0xAA  # smuggle 1 byte in inter-section alignment gap!
        with self.assertRaises(tc.TKFSecurityError):
            tc.decode_tkf(_resign_envelope(b))
        # Internal 64B padding inside FEAT header (bytes [8:64] MUST be 0x00!)
        b2 = bytearray(self.raw)
        _, feat_off, _ = _toc_entry(b2, b"FEAT")
        b2[feat_off + 20] = 0xFF
        with self.assertRaises(tc.TKFSecurityError):
            tc.decode_tkf(_resign_envelope(b2))

    def test_34_reject_lidx_and_rcsr_tampering(self) -> None:
        # Tamper LIDX node_id (point eq:1 to node 0 instead of node 1)
        b = bytearray(self.raw)
        _, lidx_off, _ = _toc_entry(b, b"LIDX")
        # LIDX: 64B hdr + 4B sym_id (padded to 64B = offset 128) + 4B node_id
        struct.pack_into("<I", b, lidx_off + 128, 0)
        with self.assertRaises(tc.TKFSecurityError):
            tc.decode_tkf(_resign_envelope(b))
        # Tamper RCSR weight (mismatch with ECSR transpose!)
        b2 = bytearray(self.raw)
        _, rcsr_off, rcsr_len = _toc_entry(b2, b"RCSR")
        struct.pack_into("<H", b2, rcsr_off + rcsr_len - 2, 99)
        with self.assertRaises(tc.TKFSecurityError):
            tc.decode_tkf(_resign_envelope(b2))

    def test_35_mmap_lazy_verify_on_touch_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "test.ntkf"
            p.write_bytes(self.sraw)
            with MmapTKF(p) as mf:
                # Immediately after open: 0 sections verified, only 1,144B header+TOC touched!
                self.assertEqual(mf.verified_tags, set())
                self.assertEqual(mf.bytes_verified, tc.HEADER_SIZE + len(tc.CANONICAL_TAGS) * tc.TOC_ENTRY_SIZE)
                nid = mf.label_lookup("eq:1")
                self.assertEqual(nid, 1)
                self.assertEqual(mf.verified_tags, {b"SYMT", b"LIDX"})
                self.assertEqual(mf.in_edges(1), [(0, 0, 1)])
                self.assertEqual(mf.verified_tags, {b"SYMT", b"LIDX", b"RCSR"})
                # FACT/MAST/TOKS/FEAT remain completely untouched!
                self.assertNotIn(b"FACT", mf.verified_tags)
                self.assertNotIn(b"FEAT", mf.verified_tags)

            # Corrupt 1 bit inside FEAT (un-touched at open): open succeeds, touching FEAT fails closed!
            corrupted = bytearray(self.sraw)
            _, feat_off, feat_len = _toc_entry(corrupted, b"FEAT")
            corrupted[feat_off + feat_len - 1] ^= 0x01
            p2 = pathlib.Path(tmp) / "tampered.ntkf"
            p2.write_bytes(corrupted)
            with MmapTKF(p2) as mf2:
                self.assertEqual(mf2.label_lookup("eq:1"), 1)  # SYMT + LIDX still authentic!
                with self.assertRaises(tc.TKFSecurityError):
                    mf2.feat_view()  # Lazy Verify-on-Touch catches FEAT bitflip immediately!

    def test_36_mmap_zero_copy_pointer_and_64b_alignment_proof(self) -> None:
        class _PyBuffer(ctypes.Structure):
            _fields_ = [
                ("buf", ctypes.c_void_p),
                ("obj", ctypes.py_object),
                ("len", ctypes.c_ssize_t),
                ("itemsize", ctypes.c_ssize_t),
                ("readonly", ctypes.c_int),
                ("ndim", ctypes.c_int),
                ("format", ctypes.c_char_p),
                ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
                ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
                ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
                ("internal", ctypes.c_void_p),
            ]

        def buf_addr(obj: object) -> int:
            pb = _PyBuffer()
            rc = ctypes.pythonapi.PyObject_GetBuffer(ctypes.py_object(obj), ctypes.byref(pb), 0)
            if rc != 0:
                raise RuntimeError("PyObject_GetBuffer failed")
            try:
                return int(pb.buf)
            finally:
                ctypes.pythonapi.PyBuffer_Release(ctypes.byref(pb))

        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "zc.ntkf"
            p.write_bytes(self.sraw)
            with MmapTKF(p) as mf:
                base_addr = buf_addr(mf._mm)
                _, _, fmv = mf.feat_view()
                try:
                    f_addr = buf_addr(fmv)
                    self.assertEqual((f_addr - base_addr) % 64, 0)
                    self.assertGreaterEqual(f_addr, base_addr)
                    self.assertLess(f_addr, base_addr + mf.total_bytes)
                finally:
                    fmv.release()
                fv = mf.fact_views()
                try:
                    qu_addr = buf_addr(fv["q_u"])
                    self.assertEqual((qu_addr - base_addr) % 64, 0)
                    self.assertEqual(bytes(fv["q_u"]), self.sdoc.factor.q_u)
                finally:
                    for v in fv.values():
                        if isinstance(v, memoryview):
                            v.release()

    def test_37_ntkp_pack_page_alignment_and_security(self) -> None:
        pack_raw = pack_documents([self.sraw, self.raw])
        with tempfile.TemporaryDirectory() as tmp:
            pp = pathlib.Path(tmp) / "shard.ntkp"
            pp.write_bytes(pack_raw)
            with MmapPack(pp) as mp:
                self.assertEqual(mp.doc_count, 2)
                for i in range(2):
                    self.assertEqual(mp._catalog[i][0] % 4096, 0)
                with mp.open_doc(0) as d0, mp.open_doc(1) as d1:
                    self.assertEqual(d0.profile, tc.PROFILE_SEMANTIC_TENSOR)
                    self.assertEqual(d1.profile, tc.PROFILE_VERBATIM)
                    self.assertEqual(d0.label_lookup("eq:1"), 1)
                    self.assertEqual(d1.label_lookup("eq:1"), 1)

            # Tamper catalog Merkle -> refused on open!
            bad1 = bytearray(pack_raw)
            bad1[50] ^= 0xFF
            p_bad1 = pathlib.Path(tmp) / "bad1.ntkp"
            p_bad1.write_bytes(bad1)
            with self.assertRaises(tc.TKFSecurityError):
                MmapPack(p_bad1)

            # Smuggle non-zero byte in 4 KiB inter-doc padding -> refused on open_doc!
            bad2 = bytearray(pack_raw)
            bad2[4095] = 0x55
            p_bad2 = pathlib.Path(tmp) / "bad2.ntkp"
            p_bad2.write_bytes(bad2)
            with MmapPack(p_bad2) as mp2:
                with self.assertRaises(tc.TKFSecurityError):
                    mp2.open_doc(0)

    def test_38_semantic_query_and_analogy_on_zero_token_doc(self) -> None:
        d = tc.decode_tkf(self.sraw)
        self.assertEqual(len(d.tokens), 0)
        q = tf.semantic_query(d, "x", top=2)
        self.assertEqual(q["mode"], "concept_contraction")
        self.assertGreaterEqual(len(q["top_nodes"]), 1)

    def test_39_example_openai_semantic_tensor_full_invariants(self) -> None:
        ntkf = _REPO_ROOT / "examples" / "openai-sac-atg.ntkf"
        self.assertTrue(ntkf.exists(), "Bundled OpenAI example monograph missing")
        raw = tc.read_bounded_regular_file(ntkf, tc.MAX_FILE_BYTES)
        doc = tc.decode_tkf(raw)
        self.assertEqual(doc.profile, tc.PROFILE_SEMANTIC_TENSOR)
        self.assertEqual(len(doc.tokens), 0)
        self.assertGreater(len(doc.relations.head_node), 1000)
        self.assertGreater(doc.factor.rank, 0)
        self.assertEqual(tc.encode_tkf(doc), raw)
        for c in doc.coverage:
            pct = 100.0 * c.covered_nonws_bytes / max(c.nonws_bytes, 1)
            self.assertGreaterEqual(pct, 99.9)
            self.assertEqual(c.unresolved_refs, 0)
        with MmapTKF(ntkf) as mf:
            cone = mf.cone_zero_copy("sec:N", max_depth=3)
            self.assertGreaterEqual(len(cone["cone_nodes"]), 1)
            self.assertNotIn("FACT", cone["verified_tags"])

    def test_40_example_npt_cqa_semantic_tensor_full_invariants(self) -> None:
        ntkf = _REPO_ROOT / "examples" / "nagi-npt-cqa.ntkf"
        self.assertTrue(ntkf.exists(), "Bundled NPT-CQA example monograph missing")
        raw = tc.read_bounded_regular_file(ntkf, tc.MAX_FILE_BYTES)
        doc = tc.decode_tkf(raw)
        self.assertEqual(doc.profile, tc.PROFILE_SEMANTIC_TENSOR)
        self.assertEqual(len(doc.tokens), 0)
        self.assertGreater(len(doc.relations.head_node), 100)
        self.assertGreater(doc.factor.rank, 0)
        self.assertEqual(tc.encode_tkf(doc), raw)
        for c in doc.coverage:
            pct = 100.0 * c.covered_nonws_bytes / max(c.nonws_bytes, 1)
            self.assertGreaterEqual(pct, 99.9)
            self.assertEqual(c.unresolved_refs, 0)
        with MmapTKF(ntkf) as mf:
            cone = mf.cone_zero_copy("thm:bank", max_depth=4)
            self.assertGreaterEqual(len(cone["cone_nodes"]), 2)
            self.assertNotIn("FACT", cone["verified_tags"])

    def _rewrite_section(self, raw: bytes, tag: bytes, new_payload: bytes) -> bytes:
        """Rebuild a valid-Merkle .ntkf replacing one section payload (for post-hash adversarial tests)."""
        _, _, toc = tc.parse_and_verify_header_toc(memoryview(raw))
        header_prefix = bytearray(raw[:48])
        toc_entries = bytearray()
        body = bytearray()
        cursor = tc.HEADER_SIZE + len(tc.CANONICAL_TAGS) * tc.TOC_ENTRY_SIZE
        for t in tc.CANONICAL_TAGS:
            off0, blen0, _ = toc[t]
            payload = new_payload if t == tag else raw[off0 : off0 + blen0]
            aligned = tc.align_up(cursor, tc.SECTION_ALIGN)
            body.extend(b"\x00" * (aligned - cursor))
            sha = hashlib.sha256(payload).digest()
            toc_entries.extend(tc._TOC_STRUCT.pack(t, 0, aligned, len(payload), sha))
            body.extend(payload)
            cursor = aligned + len(payload)
        struct.pack_into("<Q", header_prefix, 16, cursor)
        merkle = hashlib.sha256(bytes(header_prefix) + bytes(toc_entries)).digest()
        return bytes(header_prefix) + merkle + bytes(toc_entries) + bytes(body)

    def test_41_corrupt_ecsr_indptr_and_dst_rejected_cleanly(self) -> None:
        _, off, blen = _toc_entry(self.sraw, b"ECSR")
        # 1) Corrupt indptr[1] = 0xFFFFFFFF (must raise TKFSecurityError, NOT IndexError/DoS)
        bad_ind = bytearray(self.sraw[off : off + blen])
        struct.pack_into("<I", bad_ind, 64 + 4, 0xFFFFFFFF)
        crafted_ind = self._rewrite_section(self.sraw, b"ECSR", bytes(bad_ind))
        with self.assertRaises(tc.TKFSecurityError):
            tc.decode_tkf(crafted_ind)
        with MmapTKF(memoryview(crafted_ind)) as mf:
            with self.assertRaises(tc.TKFSecurityError):
                mf.ecsr_views()

        # 2) Corrupt dst[0] = 0xFFFFFFFF (out of range node index)
        bad_dst = bytearray(self.sraw[off : off + blen])
        ind_end = tc.align_up(64 + (2 + 1) * 4, tc.SECTION_ALIGN)
        struct.pack_into("<I", bad_dst, ind_end, 0xFFFFFFFF)
        crafted_dst = self._rewrite_section(self.sraw, b"ECSR", bytes(bad_dst))
        with self.assertRaises(tc.TKFSecurityError):
            tc.decode_tkf(crafted_dst)
        with MmapTKF(memoryview(crafted_dst)) as mf:
            with self.assertRaises(tc.TKFSecurityError):
                mf.cone_zero_copy("eq:1")

    def test_42_truncated_ecsr_and_fact_in_mmap_raise_security_error_and_close(self) -> None:
        _, e_off, e_len = _toc_entry(self.sraw, b"ECSR")
        trunc_ecsr = self._rewrite_section(self.sraw, b"ECSR", self.sraw[e_off : e_off + 68])
        _, f_off, f_len = _toc_entry(self.sraw, b"FACT")
        trunc_fact = self._rewrite_section(self.sraw, b"FACT", self.sraw[f_off : f_off + 68])

        with tempfile.TemporaryDirectory() as td:
            p_e = pathlib.Path(td) / "trunc_ecsr.ntkf"
            p_f = pathlib.Path(td) / "trunc_fact.ntkf"
            p_e.write_bytes(trunc_ecsr)
            p_f.write_bytes(trunc_fact)
            with MmapTKF(p_e) as mf:
                with self.assertRaises(tc.TKFSecurityError):
                    mf.ecsr_views()
            with MmapTKF(p_f) as mf:
                with self.assertRaises(tc.TKFSecurityError):
                    mf.fact_views()

    def test_43_corrupt_lidx_node_id_and_bad_fact_header_rejected_in_mmap(self) -> None:
        _, l_off, l_len = _toc_entry(self.sraw, b"LIDX")
        bad_lidx = bytearray(self.sraw[l_off : l_off + l_len])
        nids_start = tc.align_up(64 + 4, tc.SECTION_ALIGN)
        struct.pack_into("<I", bad_lidx, nids_start, 0xFFFFFFFF)
        crafted_lidx = self._rewrite_section(self.sraw, b"LIDX", bytes(bad_lidx))
        with MmapTKF(memoryview(crafted_lidx)) as mf:
            with self.assertRaises(tc.TKFSecurityError):
                mf.cone_zero_copy("eq:1")

        _, f_off, f_len = _toc_entry(self.sraw, b"FACT")
        bad_nan = bytearray(self.sraw[f_off : f_off + f_len])
        struct.pack_into("<f", bad_nan, 16, float("nan"))
        crafted_nan = self._rewrite_section(self.sraw, b"FACT", bytes(bad_nan))
        with MmapTKF(memoryview(crafted_nan)) as mf:
            with self.assertRaises(tc.TKFSecurityError):
                mf.fact_views()

        bad_rk = bytearray(self.sraw[f_off : f_off + f_len])
        struct.pack_into("<I", bad_rk, 8, 5)  # rank=5 > min(num_nodes=2, num_concepts=2)
        crafted_rk = self._rewrite_section(self.sraw, b"FACT", bytes(bad_rk))
        with MmapTKF(memoryview(crafted_rk)) as mf:
            with self.assertRaises(tc.TKFSecurityError):
                mf.fact_views()

    def test_44_section_view_sha_failure_releases_view_cleanly(self) -> None:
        _, f_off, _ = _toc_entry(self.sraw, b"FEAT")
        corrupt = bytearray(self.sraw)
        corrupt[f_off] ^= 0xFF
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "bad_feat.ntkf"
            p.write_bytes(bytes(corrupt))
            mf = MmapTKF(p)
            with self.assertRaises(tc.TKFSecurityError):
                mf.section_view(b"FEAT")
            # Must close mmap cleanly without BufferError on Windows
            mf.close()
            self.assertIsNone(mf._mm)


if __name__ == "__main__":
    unittest.main(verbosity=2)
