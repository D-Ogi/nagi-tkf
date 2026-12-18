"""End-to-End Reproducible Runner: Four Epistemic Milestones + Crucial Derivative Experiment.

Executes the complete freeze-then-reveal scientific protocol:
  1. Milestone 1: Autonomous missing-theorem discovery (symbolic algebra + tensor bridge).
  2. Milestone 2: Indistinguishable worlds + out-of-catalog measurement + optimality LB.
  3. Phase 1 (Visible ONLY): Concept invention (geometry + kinematics -> op:c_*) +
     autonomous symbolic law discovery, FROZEN and serialized into a native binary
     NAGI-TKF v1-rc1 container BEFORE the hidden evaluation suite is revealed.
  4. Milestone 3: Hidden MDL proof-compression benchmark (charging 100% of definition
     and lemma costs against baseline primitive proofs).
  5. Crucial Experiment: Hidden 16-task optimization benchmark comparing Baseline vs
     Frozen Concept across deterministic compute budgets B in (150, 400, 1000, 2500, 6000),
     every solution independently verified by the zero-calculus algebraic kernel.
  6. Milestone 4: Formal inexpressibility (pointwise, 5-point stencil, Koszul K1/K2) +
     sound algebraic extensions (dual-number ring Q[eps]/(eps^2), border apolarity).
  7. Unified self-verifying NAGI-TKF v1-rc1 binary artifact generation and mmap verification.
"""

from __future__ import annotations

import hashlib
import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import algebra_bridge as ab
from . import core
from . import discovery_engine as de
from . import epistemic_kernel as ek
from .mmap_engine import MmapTKF


DEFAULT_BUDGET_SWEEP: Tuple[int, ...] = (150, 400, 1000, 2500, 6000)


def _merge_unique_records(groups: Sequence[Sequence[ek.KnowledgeRecord]]) -> List[ek.KnowledgeRecord]:
    seen: Dict[str, ek.KnowledgeRecord] = {}
    out: List[ek.KnowledgeRecord] = []
    for grp in groups:
        for rec in grp:
            if rec.record_id in seen:
                if seen[rec.record_id].record_sha256() != rec.record_sha256():
                    raise ek.EpistemicSecurityError(
                        f"conflicting duplicate record_id during merge: {rec.record_id!r}"
                    )
                continue
            seen[rec.record_id] = rec
            out.append(rec)
    return out


def run_full_epistemic_suite(
    base_path: pathlib.Path,
    out_path: Optional[pathlib.Path] = None,
    budget_sweep: Sequence[int] = DEFAULT_BUDGET_SWEEP,
    *,
    ab_initio_contact: bool = False,
) -> Dict[str, Any]:
    """Run all 4 Milestones + the Crucial Experiment end-to-end with native binary sealing."""
    base_bytes = core.read_bounded_regular_file(pathlib.Path(base_path), core.MAX_FILE_BYTES)
    base_doc = core.decode_tkf(base_bytes)
    edge_roles = ab.compute_canonical_l2_edge_roles(base_doc)

    # ---- Milestone 1 ----
    m1 = de.run_milestone1_missing_theorem()

    # ---- Milestone 2 ----
    m2 = de.run_milestone2_missing_question()

    # ---- Phase 1 (Visible ONLY): Concept Discovery + Native Binary FREEZE ----
    synth_res: Optional[de.ContactSynthesisResult] = None
    if ab_initio_contact:
        synth_res, frozen_pkg = de.run_ab_initio_concept_discovery()
    else:
        frozen_pkg = de.run_phase1_concept_discovery()
    frozen_ntkf_bytes = core.with_epistemic_payload(base_doc, frozen_pkg.records, edge_roles=edge_roles)
    frozen_ntkf_sha256 = hashlib.sha256(frozen_ntkf_bytes).hexdigest()

    # Reload strictly from the sealed binary container BEFORE importing hidden_eval_suite!
    reloaded_frozen = core.decode_tkf(frozen_ntkf_bytes)
    assert reloaded_frozen.verified_kb is not None
    assert reloaded_frozen.verified_kb.kb_sha256 == frozen_pkg.package_sha256
    reloaded_op = reloaded_frozen.verified_kb.op_defs[frozen_pkg.op_def.op_id]
    assert reloaded_op.structural_sha256() == frozen_pkg.op_def.structural_sha256()

    # ---- Reveal Hidden Evaluation Suite ONLY AFTER Freeze ----
    from . import hidden_eval_suite as hs

    # Milestone 3: MDL proof compression (charging 100% of definition + lemmas!)
    m3 = hs.run_hidden_mdl_compression_benchmark(frozen_pkg)

    # Crucial Experiment: Identical compute-budget sweep on 16 hidden optimization tasks
    opt_suite = hs.build_hidden_optimization_suite()
    sweep_results: List[Dict[str, Any]] = []
    certified_opt_records: List[ek.KnowledgeRecord] = []
    per_task_detail: List[Dict[str, Any]] = []

    for b_limit in budget_sweep:
        base_outs = [hs.solve_hidden_task(t, b_limit, frozen_pkg=None) for t in opt_suite]
        conc_outs = [hs.solve_hidden_task(t, b_limit, frozen_pkg=frozen_pkg) for t in opt_suite]
        base_solved = sum(1 for r in base_outs if r.verified)
        conc_solved = sum(1 for r in conc_outs if r.verified)
        sweep_results.append(
            {
                "budget": b_limit,
                "total_tasks": len(opt_suite),
                "baseline_verified": base_solved,
                "concept_verified": conc_solved,
                "delta": conc_solved - base_solved,
                "baseline_total_ops": sum(r.budget_used for r in base_outs),
                "concept_total_ops": sum(r.budget_used for r in conc_outs),
            }
        )
        if b_limit == 1000:
            certified_opt_records = [r.record for r in conc_outs if r.record is not None]
            for br, cr in zip(base_outs, conc_outs):
                per_task_detail.append(
                    {
                        "task_id": br.task_id,
                        "tier": br.tier,
                        "baseline_verified": br.verified,
                        "baseline_ops": br.budget_used,
                        "concept_verified": cr.verified,
                        "concept_ops": cr.budget_used,
                        "x_star": cr.x_star,
                        "opt_value": cr.opt_value,
                    }
                )

    if not certified_opt_records:
        conc_outs = [hs.solve_hidden_task(t, max(budget_sweep), frozen_pkg=frozen_pkg) for t in opt_suite]
        certified_opt_records = [r.record for r in conc_outs if r.record is not None]

    # Confirm post-reveal immutability of frozen Phase-1 binary digest
    assert hashlib.sha256(frozen_ntkf_bytes).hexdigest() == frozen_ntkf_sha256

    # ---- Milestone 4 ----
    m4 = de.run_milestone4_algebra_extension(frozen_pkg)

    # ---- Proof Repair & Exact Combinatorial Minimality (FINITE_HITTING_SET_CERT) ----
    repair = de.run_proof_repair_minimality_case()

    # ---- Theorem A3 Algebraic Core Verification + Honest Analytic Obligation ----
    a3_ver = de.run_a3_axioms_verification_case()

    # ---- Assemble Unified Self-Verifying NAGI-TKF v1-rc1 Compendium ----
    all_records = _merge_unique_records(
        [
            m1["records"],
            m2["records"],
            frozen_pkg.records,
            m3["concept_records"],
            certified_opt_records,
            m4["records"],
            repair["records"],
            a3_ver["records"],
        ]
    )
    unified_bytes = core.with_epistemic_payload(base_doc, all_records, edge_roles=edge_roles)
    verified_doc = core.decode_tkf(unified_bytes)
    assert verified_doc.verified_kb is not None

    if out_path is not None:
        out_p = pathlib.Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(unified_bytes)
        with MmapTKF(out_p) as mm:
            mm_kb = mm.verify_epistemic()
            assert mm_kb.kb_sha256 == verified_doc.verified_kb.kb_sha256

    out_report: Dict[str, Any] = {
        "schema": "nagi-tkf-epistemic-experiment/v1",
        "milestone_1": {
            "verified": m1["verified"],
            "kb_sha256": m1["kb_sha256"],
            "discovered_lemmas": m1["discovered_lemmas"],
            "solved_targets": m1["solved_targets"],
        },
        "milestone_2": {
            "verified": m2["verified"],
            "kb_sha256": m2["kb_sha256"],
            "linear_optimal_cost": m2["linear_optimal_cost"],
            "bloom_optimal_cost": m2["bloom_optimal_cost"],
            "bloom_sep_pair_index": m2["bloom_sep_pair_index"],
            "bloom_sep_prime": m2["bloom_sep_prime"],
        },
        "milestone_3_mdl": {
            "concept_op_id": frozen_pkg.op_def.op_id,
            "concept_structural_sha256": frozen_pkg.op_def.structural_sha256(),
            "frozen_phase1_kb_sha256": frozen_pkg.package_sha256,
            "frozen_phase1_ntkf_sha256": frozen_ntkf_sha256,
            "discovered_laws": list(frozen_pkg.discovered_law_kinds),
            "hidden_task_count": m3["hidden_task_count"],
            "baseline_total_mdl": m3["baseline_total_mdl"],
            "concept_proofs_only_mdl": m3["concept_proofs_only_mdl"],
            "upfront_definition_and_lemmas_mdl": m3["upfront_definition_and_lemmas_mdl"],
            "concept_total_mdl_including_overhead": m3["concept_total_mdl_including_overhead"],
            "net_mdl_savings": m3["net_mdl_savings"],
            "strict_compression_achieved": m3["strict_compression_achieved"],
        },
        "crucial_experiment": {
            "hidden_optimization_tasks": len(opt_suite),
            "budget_sweep": sweep_results,
            "per_task_at_B1000": per_task_detail,
        },
        "milestone_4": {
            "verified": m4["verified"],
            "kb_sha256": m4["kb_sha256"],
            "inexpressibility_proofs": m4["inexpressibility_proofs"],
            "new_algebra_extensions": m4["new_algebra_extensions"],
            "newly_solvable_tasks": m4["newly_solvable_tasks"],
        },
        "proof_repair_minimality": {
            "verified": repair["verified"],
            "kb_sha256": repair["kb_sha256"],
            "m4_exact_min": repair["m4_exact_min"],
            "m4_refutation_nodes": repair["m4_refutation_nodes"],
            "m6_design_size": repair["m6_design_size"],
            "m6_minimal_clauses": repair["m6_minimal_clauses"],
        },
        "a3_axioms_verification": {
            "verified": a3_ver["verified"],
            "kb_sha256": a3_ver["kb_sha256"],
            "verified_lemmas": a3_ver["verified_lemmas"],
            "open_obligations": a3_ver["open_obligations"],
        },
        "binary_artifact": {
            "total_bytes": len(unified_bytes),
            "file_sha256": hashlib.sha256(unified_bytes).hexdigest(),
            "root_merkle_sha256": verified_doc.root_merkle_sha256.hex(),
            "kobj_count": len(verified_doc.knowledge_records),
            "opdf_count": len(verified_doc.verified_kb.op_defs),
            "cert_count": sum(len(r.steps) for r in verified_doc.knowledge_records),
            "erol_edges": len(verified_doc.edge_roles),
            "kb_sha256": verified_doc.verified_kb.kb_sha256,
        },
    }
    if synth_res is not None:
        out_report["stage1a_contact_synthesis"] = {
            "tested_count": synth_res.tested_count,
            "without_limit_count": synth_res.without_limit_count,
            "surviving_without_limit": synth_res.surviving_without_limit,
            "counts_by_filter": list(synth_res.counts_by_filter),
            "survivor_count": len(synth_res.survivors),
            "chosen_expression": synth_res.chosen.expression if synth_res.chosen else None,
            "chosen_size": synth_res.chosen.size if synth_res.chosen else None,
        }
    return out_report
