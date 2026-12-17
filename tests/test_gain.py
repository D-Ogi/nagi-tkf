"""Tests for demand-aware GAIN projection, dual Claim/Proof identity, and cross-doc catalog."""

from __future__ import annotations

import dataclasses
import itertools
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

from nagi_tkf import core, epistemic_kernel as ek, gain, gain_catalog
from nagi_tkf.mmap_engine import MmapTKF

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
NPT_EXAMPLE = REPO_ROOT / "examples" / "nagi-npt-cqa.ntkf"
OPENAI_EXAMPLE = REPO_ROOT / "examples" / "openai-sac-atg.ntkf"
DISCOVERIES_EXAMPLE = REPO_ROOT / "examples" / "nagi-tkf-discoveries.ntkf"
POS2_EXAMPLE = REPO_ROOT / "conformance" / "valid" / "pos_02_verbatim_all_13_rules.ntkf"


def _build_slop_cases() -> dict[str, bytes]:
    base_raw = NPT_EXAMPLE.read_bytes()
    doc = core.decode_tkf(base_raw)
    ax, lem = doc.knowledge_records
    x = ek.e_var("x")

    copies = [
        dataclasses.replace(lem, record_id=f"lem:copy_{i}", title=f"Copy title {i}")
        for i in range(2, 101)
    ]
    identities = [
        ek.KnowledgeRecord(
            record_id=f"lem:id_{i}",
            kind="LEMMA",
            title=f"Reflexive {i}",
            assumptions=(),
            uses=(),
            statement={"lhs": ek.e_const(i), "rhs": ek.e_const(i)},
            steps=({"rule": "POLY_EQ", "lhs": ek.e_const(i), "rhs": ek.e_const(i)},),
        )
        for i in range(2, 101)
    ]
    novel = [
        ek.KnowledgeRecord(
            record_id=f"lem:add{i}",
            kind="LEMMA",
            title=f"Ground sum {i}",
            assumptions=(),
            uses=(),
            statement={
                "lhs": ek.e_add(ek.e_const(i), ek.e_const(1)),
                "rhs": ek.e_add(ek.e_const(1), ek.e_const(i)),
            },
            steps=(
                {
                    "rule": "POLY_EQ",
                    "lhs": ek.e_add(ek.e_const(i), ek.e_const(1)),
                    "rhs": ek.e_add(ek.e_const(1), ek.e_const(i)),
                },
            ),
        )
        for i in range(2, 101)
    ]
    long_proof = dataclasses.replace(
        lem,
        record_id="lem:long",
        steps=(
            {"rule": "POLY_EQ", "lhs": x, "rhs": x},
            *lem.steps,
        ),
    )
    obligation = ek.KnowledgeRecord(
        record_id="obl:open",
        kind="OBLIGATION",
        title="Unproved open obligation",
        assumptions=("open",),
        uses=(),
        statement={"goal": "open"},
        steps=(),
    )
    big_meta = dataclasses.replace(
        lem,
        record_id="lem:bigmeta",
        metadata={"note": "x" * 3000},
    )
    ctx_scope = dataclasses.replace(
        lem,
        record_id="lem:scoped",
        assumptions=("w > 0",),
    )
    ctx_unit = dataclasses.replace(
        lem,
        record_id="lem:unit",
        metadata={"unit": "meters"},
    )

    def _pack(extra: list[ek.KnowledgeRecord]) -> bytes:
        return core.with_epistemic_payload(doc, (*doc.knowledge_records, *extra))

    return {
        "original": base_raw,
        "copies": _pack(copies),
        "identities": _pack(identities),
        "novel": _pack(novel),
        "proof": _pack([long_proof]),
        "obligation": _pack([obligation]),
        "metadata": _pack([big_meta]),
        "context": _pack([ctx_scope, ctx_unit]),
        "mixed": _pack(copies + identities + novel + [long_proof, obligation, big_meta, ctx_scope, ctx_unit]),
    }


def _cat_row(
    claim: int = 1,
    proof: int = 2,
    document: int = 3,
    record: str = "lem:x",
    cost_bytes: int = 100,
    steps: int = 2,
) -> dict[str, object]:
    return {
        "claim": f"{claim:064x}",
        "proof": f"{proof:064x}",
        "document": f"{document:064x}",
        "record": record,
        "cost_bytes": cost_bytes,
        "steps": steps,
    }


class TestGainProjection(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = _build_slop_cases()
        cls.results = {k: gain.publish(v) for k, v in cls.raw.items()}
        cls.base, cls.receipt = cls.results["original"]
        cls.claim_hash = next(gain.rows(cls.raw["original"]))["claim"]

    def test_logical_and_physical_growth_are_separated_on_native_v1_rc1(self) -> None:
        self.assertEqual(self.base, self.raw["original"])
        for name, why, count in (
            ("copies", "duplicate", 99),
            ("identities", "reflexive", 99),
            ("novel", "closed_instance", 99),
            ("proof", "alternate_proof", 1),
            ("obligation", "open_obligation", 1),
            ("metadata", "metadata_budget", 1),
        ):
            with self.subTest(case=name):
                out, report = self.results[name]
                self.assertEqual(out, self.base)
                self.assertEqual(report["decisions"][why], count)
                self.assertLess(len(out), len(self.raw[name]))
                self.assertEqual(report["file_bytes_saved"], len(self.raw[name]) - len(out))
                self.assertEqual(report["active"]["records"], 2)
                doc = core.decode_tkf(out)
                self.assertTrue(doc.embed_boot)

    def test_different_scopes_and_units_survive_and_gate_decisions(self) -> None:
        out, receipt = self.results["mixed"]
        self.assertEqual(receipt["active"]["records"], 4)
        self.assertEqual(receipt["active"]["distinct_proved_claims"], 3)
        self.assertEqual(out, self.results["context"][0])
        self.assertEqual(len(receipt["review"]), 32)
        self.assertGreater(receipt["review_omitted"], 0)
        self.assertEqual(gain.compare(self.base, out)["decision"], "REVIEW_UNREQUESTED")
        goals = [row["claim"] for row in gain.rows(out)]
        self.assertEqual(gain.compare(self.base, out, goals)["decision"], "NEW_GOAL_MET")
        self.assertEqual(gain.compare(out, self.base)["decision"], "REVIEW_LOSS")
        self.assertEqual(gain.compare(out, out)["decision"], "NO_CHANGE")

    def test_baseline_publication_gate_and_shorter_proof_acceptance(self) -> None:
        for name in ("copies", "mixed", "obligation"):
            with self.assertRaises(ValueError):
                gain.publish(self.raw[name], baseline=self.base)
        new_proj, _ = self.results["context"]
        wanted = [r["claim"] for r in gain.rows(new_proj) if r["claim"] != self.claim_hash]
        accepted, receipt = gain.publish(self.raw["mixed"], baseline=self.base, want=wanted)
        self.assertEqual(receipt["change"]["decision"], "NEW_GOAL_MET")
        self.assertEqual(accepted, new_proj)
        with self.assertRaisesRegex(ValueError, "REVIEW_LOSS"):
            gain.publish(self.raw["original"], baseline=new_proj)
        gain.replay(
            self.raw["mixed"],
            new_proj,
            gain.canonical(receipt) + b"\n",
            baseline=self.base,
            want=wanted,
        )

        # Shorter proof of identical claim is accepted as LOWER_COST
        doc_proof = core.decode_tkf(self.raw["proof"])
        verbose_recs = [r for r in doc_proof.knowledge_records if r.record_id.startswith("ax:") or r.record_id == "lem:long"]
        verbose, _ = gain.publish(core.with_epistemic_payload(doc_proof, verbose_recs))
        _, rep = gain.publish(self.raw["original"], baseline=verbose)
        self.assertEqual(rep["change"]["decision"], "LOWER_COST")

    def test_context_goals_closed_instance_and_empty_projection(self) -> None:
        policy = gain.Policy(goals=(self.claim_hash,))
        out, _ = gain.publish(self.raw["mixed"], policy)
        self.assertEqual(out, self.base)
        ctx = gain.context(self.raw["mixed"], policy)
        self.assertEqual(len(ctx), self.receipt["active"]["context_jsonl_bytes"])
        self.assertEqual([json.loads(r)["kind"] for r in ctx.splitlines()], ["AXIOM", "LEMMA"])
        for attr, value in (
            ("max_records", 1),
            ("max_steps", 0),
            ("context_bytes", len(ctx) - 1),
            ("file_bytes", len(out) - 1),
        ):
            with self.subTest(attr=attr), self.assertRaises(ValueError):
                gain.publish(self.raw["original"], dataclasses.replace(policy, **{attr: value}))
        self.assertEqual(gain.context(self.raw["original"], gain.Policy(max_records=1)), b"")
        with self.assertRaises(ValueError):
            gain.publish(self.raw["original"], gain.Policy(goals=("f" * 64,)))

        # Ground constant equality can be requested explicitly via --goal
        row = next(r for r in gain.rows(self.raw["novel"], include_review=True) if r["record"] == "lem:add5")
        chosen, _ = gain.publish(self.raw["novel"], gain.Policy(goals=(row["claim"],)))
        self.assertEqual([r.record_id for r in core.decode_tkf(chosen).knowledge_records], ["lem:add5"])

        # Empty projection is valid native 20-section v1-rc1
        empty_out, empty_rec = gain.publish(self.raw["original"], gain.Policy(max_steps=0))
        self.assertEqual(empty_rec["active"]["records"], 0)
        self.assertEqual(gain.context(empty_out), b"")

    def test_contextual_ancestors_copy_dependencies_and_open_obligation_quarantine(self) -> None:
        d = core.decode_tkf(self.raw["original"])
        ax, lem = d.knowledge_records
        other = core.with_epistemic_payload(d, (dataclasses.replace(ax, assumptions=("other domain",)), lem))
        self.assertNotEqual(next(gain.rows(other))["claim"], self.claim_hash)
        cat = gain_catalog.group(list(gain.rows(other)) + list(gain.rows(self.raw["original"])))
        self.assertEqual(cat["conflict_ids"], 1)
        self.assertEqual(cat["claims"], 2)

        # Duplicate proof referenced by child record MUST remain intact
        dup = dataclasses.replace(lem, record_id="lem:copy")
        child = dataclasses.replace(lem, record_id="lem:child", uses=(dup.record_id,))
        raw_dep = core.with_epistemic_payload(d, (ax, lem, dup, child))
        out_dep, rep_dep = gain.publish(raw_dep)
        checked = core.decode_tkf(out_dep)
        self.assertEqual(len(checked.knowledge_records), 4)
        self.assertEqual(rep_dep["active"]["distinct_proved_claims"], 2)
        assert checked.verified_kb is not None
        self.assertEqual(checked.verified_kb.records["lem:child"].uses, ("lem:copy",))

        # Dependency on an open OBLIGATION is quarantined
        d_obl = core.decode_tkf(self.raw["obligation"])
        recs_obl = [dataclasses.replace(r, uses=("obl:open",)) if r.kind == "LEMMA" else r for r in d_obl.knowledge_records]
        out_obl, rep_obl = gain.publish(core.with_epistemic_payload(d_obl, recs_obl))
        self.assertEqual(rep_obl["decisions"]["open_dependency"], 1)
        self.assertEqual(len(core.decode_tkf(out_obl).knowledge_records), 0)

    def test_replay_idempotence_embed_boot_and_label_test_duplicate_safe(self) -> None:
        out, report = self.results["copies"]
        receipt = gain.canonical(report) + b"\n"
        self.assertEqual(gain.replay(self.raw["copies"], out, receipt)["status"], "REPLAYED")
        with self.assertRaises(ValueError):
            gain.replay(self.raw["original"], out, receipt)
        with self.assertRaises(ValueError):
            gain.replay(self.raw["copies"], out, receipt, gain.Policy(max_steps=100))
        with self.assertRaises(ValueError):
            gain.replay(self.raw["copies"], out, receipt + b" ")

        # Preserve embed_boot=False vs embed_boot=True and reject REVIEW_SOURCE if BOOT differs
        no_boot = core.with_epistemic_payload(self.raw["original"], core.decode_tkf(self.raw["original"]).knowledge_records, embed_boot=False)
        no_boot_proj, _ = gain.publish(no_boot)
        self.assertFalse(core.decode_tkf(no_boot_proj).embed_boot)
        self.assertEqual(gain.compare(no_boot_proj, self.base)["decision"], "REVIEW_SOURCE")

        # Duplicate-label LIDX file (pos_02) passes label_test cleanly
        pos2_doc = core.decode_tkf(POS2_EXAMPLE.read_bytes())
        lt = gain.label_test(pos2_doc)
        self.assertEqual(lt["labels"], 2)
        self.assertGreaterEqual(lt["index_probes"], 2)

        # Bundled examples project cleanly (discoveries holds its 2 honest obligations out of active view!)
        for path in (OPENAI_EXAMPLE, NPT_EXAMPLE):
            raw = path.read_bytes()
            proj, rep = gain.publish(raw)
            self.assertEqual(proj, raw)
            self.assertEqual(rep["source_steps"], rep["active"]["proof_steps"])
        disc_proj, disc_rep = gain.publish(DISCOVERIES_EXAMPLE.read_bytes())
        self.assertEqual(disc_rep["decisions"].get("open_obligation"), 2)
        self.assertTrue(core.decode_tkf(disc_proj).embed_boot)
        with MmapTKF(memoryview(disc_proj)) as mm:
            self.assertTrue(mm.has_boot())
            self.assertEqual(mm.boot_bytes(), core.CANONICAL_BOOT_V1)
            mm.verify_epistemic()

    def test_strict_json_and_policy_bounds(self) -> None:
        for invalid in (-1, 0.1, True, core.MAX_KOBJS + 1):
            with self.assertRaises(ValueError):
                gain.Policy(max_records=invalid)  # type: ignore[arg-type]
        for bad_json in (
            b'{"a":1,"a":2}',
            b'{"x":1.5}',
            b'{"x":NaN}',
            b"[" * 49 + b"1" + b"]" * 49,
            b"[" * 60 + b"]" * 60,
        ):
            with self.assertRaises(ValueError):
                gain.parse_strict_json(bad_json, "hostile")

    def test_audit_regressions_compare_active_hygiene_profile_pow_and_large_rows(self) -> None:
        doc = core.decode_tkf(self.raw["original"])
        ax, lem = doc.knowledge_records
        x = ek.e_var("x")

        # 1. Smuggled OBLIGATION and duplicate active roots in `new` must NEVER return LOWER_COST
        verbose_lem = dataclasses.replace(
            lem,
            record_id="lem:verbose",
            steps=tuple({"rule": "POLY_EQ", "lhs": x, "rhs": x} for _ in range(16)) + lem.steps,
        )
        old_verbose = core.with_epistemic_payload(doc, (ax, verbose_lem))
        obl = ek.KnowledgeRecord(
            record_id="obl:smuggled",
            kind="OBLIGATION",
            title="Smuggled obligation",
            assumptions=(),
            uses=(),
            statement={"goal": "open"},
            steps=(),
        )
        new_with_obl = core.with_epistemic_payload(doc, (ax, lem, obl))
        self.assertEqual(gain.compare(old_verbose, new_with_obl)["decision"], "REVIEW_ACTIVE_PROFILE")

        dup_root = dataclasses.replace(lem, record_id="lem:dup_root")
        new_with_dup = core.with_epistemic_payload(doc, (ax, lem, dup_root))
        self.assertEqual(gain.compare(old_verbose, new_with_dup)["decision"], "REVIEW_ACTIVE_PROFILE")

        # 2. Mutating header.profile (0 -> 1 with empty TOKS) returns REVIEW_SOURCE
        prof_doc = dataclasses.replace(doc, profile=core.PROFILE_VERBATIM, root_merkle_sha256=b"", section_digests={})
        new_prof = core.encode_tkf(prof_doc)
        self.assertEqual(gain.compare(old_verbose, new_prof)["decision"], "REVIEW_SOURCE")

        # 3. Ground pow (2^3 = 8) filtered as closed_instance; reflexive SOLUTION filtered as reflexive
        lem_pow = ek.KnowledgeRecord(
            record_id="lem:pow_ground",
            kind="LEMMA",
            title="2^3 = 8",
            assumptions=(),
            uses=(),
            statement={"lhs": ek.e_pow(ek.e_const(2), 3), "rhs": ek.e_const(8)},
            steps=({"rule": "POLY_EQ", "lhs": ek.e_pow(ek.e_const(2), 3), "rhs": ek.e_const(8)},),
        )
        sol_ref = ek.KnowledgeRecord(
            record_id="sol:ref_one",
            kind="SOLUTION",
            title="1 = 1",
            assumptions=(),
            uses=(),
            statement={"lhs": ek.e_const(1), "rhs": ek.e_const(1)},
            steps=({"rule": "POLY_EQ", "lhs": ek.e_const(1), "rhs": ek.e_const(1)},),
        )
        raw_slop = core.with_epistemic_payload(doc, (ax, lem, lem_pow, sol_ref))
        _, rep_slop = gain.publish(raw_slop)
        self.assertEqual(rep_slop["decisions"]["closed_instance"], 1)
        self.assertEqual(rep_slop["decisions"]["reflexive"], 1)

        # 4. rows() does not silently truncate documents with > 128 distinct proved lemmas
        many_recs = [
            ek.KnowledgeRecord(
                record_id=f"lem:many_{i}",
                kind="LEMMA",
                title=f"x + {i} = {i} + x",
                assumptions=(),
                uses=(),
                statement={"lhs": ek.e_add(x, ek.e_const(i)), "rhs": ek.e_add(ek.e_const(i), x)},
                steps=({"rule": "POLY_EQ", "lhs": ek.e_add(x, ek.e_const(i)), "rhs": ek.e_add(ek.e_const(i), x)},),
            )
            for i in range(140)
        ]
        raw_many = core.with_epistemic_payload(doc, many_recs)
        self.assertEqual(len(list(gain.rows(raw_many))), 140)

    def test_cli_gain_build_replay_compare_catalog_and_exclusive_write(self) -> None:
        def _cli(*args: object, ok: bool = True) -> bytes:
            res = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "tkf.py"), *(str(a) for a in args)],
                capture_output=True,
                check=False,
            )
            self.assertEqual(res.returncode == 0, ok, res.stderr.decode("utf-8", errors="replace"))
            return res.stdout

        with tempfile.TemporaryDirectory() as work:
            d = pathlib.Path(work)
            src, dst, receipt, back = (d / name for name in ("src.ntkf", "dst.ntkf", "rec.json", "back.ntkf"))
            src.write_bytes(self.raw["mixed"])
            _cli("gain", "build", src, "--out", dst, "--receipt", receipt)
            _cli("gain", "build", src, "--out", dst, ok=False)
            _cli("gain", "build", src, "--out", back, "--receipt", receipt, ok=False)
            self.assertFalse(back.exists())
            _cli("gain", "replay", src, dst, receipt)
            ver = json.loads(_cli("verify", dst))
            self.assertEqual(ver["status"], "VERIFIED")
            self.assertTrue(ver["embed_boot"])
            _cli("gain", "build", src, "--out", back, "--baseline", dst, ok=False)
            self.assertFalse(back.exists())
            cat = json.loads(_cli("gain", "catalog", dst, dst))
            self.assertEqual(cat["claims"], 3)
            self.assertEqual(json.loads(_cli("stats", dst))["kobj_count"], 4)


class TestGainCatalog(unittest.TestCase):
    def test_deduplication_order_stability_conflicts_and_exact_budgets(self) -> None:
        rows = [_cat_row(), _cat_row(), _cat_row(record="lem:copy"), _cat_row(document=7)]
        out = gain_catalog.group(rows)
        self.assertEqual(out["input_rows"], 4)
        self.assertEqual(out["unique_records"], 3)
        self.assertEqual(out["documents"], 2)
        self.assertEqual(out["claims"], 1)
        self.assertEqual(out["conflict_ids"], 0)
        self.assertEqual(gain_catalog.group(rows * 5)["results"], out["results"])

        preferred = _cat_row(document=9, proof=6, cost_bytes=20, steps=1)
        order_rows = [
            _cat_row(),
            _cat_row(document=4, proof=5, steps=0, cost_bytes=21),
            _cat_row(document=8, proof=4, cost_bytes=20, steps=2),
            preferred,
        ]
        expected = gain_catalog.group(order_rows, sources=1)
        self.assertEqual(expected["results"][0]["proof"], preferred["proof"])
        for perm in itertools.permutations(order_rows):
            self.assertEqual(gain_catalog.group(iter(perm), sources=1), expected)

        conflict_rows = [_cat_row(), _cat_row(document=5, claim=42, proof=9), _cat_row(record="lem:alias", document=8, cost_bytes=1)]
        c_out = gain_catalog.group(conflict_rows)
        self.assertEqual(c_out["conflict_ids"], 1)
        self.assertEqual(len(c_out["results"]), 2)
        with self.assertRaises(ValueError):
            gain_catalog.group([_cat_row(), _cat_row(claim=42)])

        # Exact byte budget enforcement
        grid = [_cat_row(claim=i, document=j, record=f"lem:c{i}") for i in range(10) for j in range(6)]
        full = gain_catalog.group(grid, sources=6)
        full_sz = len(gain.canonical(full))
        self.assertEqual(gain_catalog.group(grid, sources=6, max_bytes=full_sz), full)
        self.assertEqual(gain_catalog.group(grid, sources=6, max_bytes=full_sz - 1)["omitted_sources"], 1)
        small = len(gain.canonical(gain_catalog.group(grid, limit=0)))
        with self.assertRaises(ValueError):
            gain_catalog.group(grid, max_bytes=small - 1)
        for cap in range(small, full_sz + 1, 137):
            sub_out = gain_catalog.group(grid, max_bytes=cap, sources=6)
            self.assertLessEqual(len(gain.canonical(sub_out)), cap)
            self.assertEqual(len(sub_out["results"]) + sub_out["omitted_claims"], 10)

    def test_hostile_catalog_inputs_rejected(self) -> None:
        for field in ("limit", "sources", "max_bytes"):
            for bad in (False, -1, 0.5):
                with self.assertRaises(ValueError):
                    gain_catalog.group([], **{field: bad})  # type: ignore[arg-type]
        for bad_row in (
            {**_cat_row(), "extra": 1},
            {},
            _cat_row(record="bad\n"),
            _cat_row(steps=False),  # type: ignore[arg-type]
            _cat_row(cost_bytes=-1),
            {**_cat_row(), "proof": "xy"},
        ):
            with self.assertRaises(ValueError):
                gain_catalog.group([bad_row])
        with self.assertRaises(ValueError):
            gain_catalog.group(itertools.repeat(_cat_row(), gain_catalog.MAX_ROWS + 1))
        # Exceeding MAX_DOCUMENTS (64) directly in group() fails closed
        with self.assertRaises(ValueError):
            gain_catalog.group([_cat_row(document=i + 1) for i in range(gain_catalog.MAX_DOCUMENTS + 1)])


if __name__ == "__main__":
    unittest.main()
