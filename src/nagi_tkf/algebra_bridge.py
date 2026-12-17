"""Bridge connecting L0/L1 NAGI-TKF (.ntkf) containers to the L2/L3 Certified Knowledge Algebra.

Capabilities:
1. Structural L1 -> L2 semantic edge-role classifier (upgrades raw ECSR REF_DEP edges into
   SUMMARY_MENTION, PROOF_OF_TARGET, LOGICAL_PREMISE, PROOF_STEP, PREMISE_SETUP, DEFINITION_USE,
   CONTEXTUAL_REF using only document-graph signals inside the .ntkf file - zero hardcoded node IDs).
2. L1 -> L2 KnowledgeObject skeleton extractor carrying PhysicalProvenance (Identity #1) and
   structural_sha256 (Identity #2) with honest UNRESOLVED status for unformalized prose claims.
3. L0/L1 FACT spectral candidate retriever proposing top-k composable theorem pairs for L3.
4. End-to-end verified showcase grounded on real bundled monographs (OpenAI + NPT-CQA).
"""

from __future__ import annotations

import hashlib
import math
import pathlib
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from . import algebra as alg
from . import core as tc
from .mmap_engine import MmapTKF

SUMMARY_TITLE_TOKENS = frozenset({
    "intro", "introduction", "overview", "summary", "principal", "outline", "contents", "roadmap",
})

FORMAL_CLAIM_KINDS = frozenset({"THEOREM", "LEMMA", "PROPOSITION", "COROLLARY"})


def _node_label(doc: tc.TKFDocument, nid: int) -> str:
    sid = doc.nodes[nid].label_sym_id
    return doc.symbols[sid] if sid != tc.NONE_U32 else ""


def _node_title(doc: tc.TKFDocument, nid: int) -> str:
    sid = doc.nodes[nid].title_sym_id
    return doc.symbols[sid] if sid != tc.NONE_U32 else ""


def _ancestor_titles_and_labels(doc: tc.TKFDocument, nid: int) -> List[str]:
    out: List[str] = []
    cur = doc.nodes[nid].parent_id
    seen: Set[int] = set()
    while cur != tc.NONE_U32 and cur not in seen:
        seen.add(cur)
        lbl = _node_label(doc, cur).lower()
        tit = _node_title(doc, cur).lower()
        if lbl:
            out.append(lbl)
        if tit:
            out.append(tit)
        cur = doc.nodes[cur].parent_id
    return out


def _in_summary_section(doc: tc.TKFDocument, nid: int) -> bool:
    for txt in _ancestor_titles_and_labels(doc, nid):
        for tok in SUMMARY_TITLE_TOKENS:
            if tok in txt:
                return True
    return False


def classify_l2_edges(
    doc: tc.TKFDocument,
    target_label: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Upgrade L1 ECSR edges into L2 mathematical roles using pure graph-structure signals."""
    et_proves = tc.EDGE_TYPE_BY_NAME["PROVES"]
    et_ref = tc.EDGE_TYPE_BY_NAME["REF_DEP"]
    et_seq = tc.EDGE_TYPE_BY_NAME["SEQ_NEXT"]

    target_nid: Optional[int] = None
    if target_label is not None:
        for n in doc.nodes:
            if _node_label(doc, n.node_id) == target_label:
                target_nid = n.node_id
                break
        if target_nid is None:
            raise alg.AlgebraSecurityError(f"Label not found in document: {target_label!r}")

    # Precompute per-node outgoing PROVES, REF_DEP, and SEQ_NEXT sets
    proves_map: Dict[int, Set[int]] = {}
    ref_map: Dict[int, Set[int]] = {}
    seq_next: Dict[int, int] = {}
    for u in range(len(doc.nodes)):
        for k in range(doc.edges.indptr[u], doc.edges.indptr[u + 1]):
            v = doc.edges.dst[k]
            et = doc.edges.etype[k]
            if et == et_proves:
                proves_map.setdefault(u, set()).add(v)
            elif et == et_ref:
                ref_map.setdefault(u, set()).add(v)
            elif et == et_seq:
                seq_next[u] = v

    results: List[Dict[str, Any]] = []
    for u in range(len(doc.nodes)):
        u_kind = tc.NODE_KIND_NAMES[doc.nodes[u].kind]
        u_refs = ref_map.get(u, set())
        u_proves = proves_map.get(u, set())
        for k in range(doc.edges.indptr[u], doc.edges.indptr[u + 1]):
            v = doc.edges.dst[k]
            et = doc.edges.etype[k]
            if et not in (et_proves, et_ref):
                continue
            if target_nid is not None and v != target_nid:
                continue
            v_kind = tc.NODE_KIND_NAMES[doc.nodes[v].kind]

            if et == et_proves:
                role = "PROOF_OF_TARGET"
                logical = True
                rationale = "explicit PROVES edge"
            elif v in u_proves:
                # Duplicate REF_DEP alongside PROVES on the same pair
                role = "PROOF_OF_TARGET"
                logical = True
                rationale = "proof referencing the claim it proves"
            elif v_kind == "DEFINITION":
                role = "DEFINITION_USE"
                logical = True
                rationale = "references a DEFINITION node"
            elif u_kind == "PROOF":
                role = "PROOF_STEP"
                logical = True
                rationale = "PROOF of another claim invoking target inside derivation"
            elif u_kind in FORMAL_CLAIM_KINDS:
                role = "LOGICAL_PREMISE"
                logical = True
                rationale = f"formal {u_kind} depending on target"
            else:
                # Prose/paragraph reference: distinguish SUMMARY_MENTION vs PREMISE_SETUP vs CONTEXTUAL_REF
                nxt = seq_next.get(u, -1)
                nxt_kind = tc.NODE_KIND_NAMES[doc.nodes[nxt].kind] if nxt >= 0 else ""
                nxt_uses_target = nxt >= 0 and (v in ref_map.get(nxt, set()))
                if nxt_kind in FORMAL_CLAIM_KINDS.union({"PROOF"}) and nxt_uses_target:
                    role = "PREMISE_SETUP"
                    logical = True
                    rationale = f"immediately precedes {nxt_kind} node {nxt} that consumes target"
                elif _in_summary_section(doc, u) or len(u_refs) >= 4:
                    role = "SUMMARY_MENTION"
                    logical = False
                    rationale = "overview/summary section or high-fanout prose list (non-logical citation)"
                else:
                    role = "CONTEXTUAL_REF"
                    logical = False
                    rationale = "narrative cross-reference"

            results.append({
                "src": u,
                "src_kind": u_kind,
                "src_label": _node_label(doc, u),
                "dst": v,
                "dst_kind": v_kind,
                "dst_label": _node_label(doc, v),
                "l1_etype": tc.EDGE_TYPE_NAMES[et],
                "l2_role": role,
                "logical_dependency": logical,
                "rationale": rationale,
            })
    return results


def compute_canonical_l2_edge_roles(doc: tc.TKFDocument) -> Tuple[int, ...]:
    """Compute canonical L2 EROL role vector (u8[E]) parallel to ECSR using graph topology."""
    csr = doc.edges
    n_edges = len(csr.dst)
    if n_edges == 0:
        return ()
    classified = classify_l2_edges(doc)
    ref_role_map: Dict[Tuple[int, int], int] = {}
    for row in classified:
        r_id = tc.EDGE_ROLE_ENUM.get(str(row["l2_role"]), 0)
        key = (int(row["src"]), int(row["dst"]))
        if key not in ref_role_map or r_id > ref_role_map[key]:
            ref_role_map[key] = r_id

    roles: List[int] = [tc.EDGE_ROLE_ENUM["CONTEXTUAL_REF"]] * n_edges
    for src_id in range(csr.num_nodes):
        s0, s1 = csr.indptr[src_id], csr.indptr[src_id + 1]
        src_kind = tc.NODE_KIND_NAMES.get(doc.nodes[src_id].kind, "OTHER")
        for idx in range(s0, s1):
            dst_id = csr.dst[idx]
            etype_name = tc.EDGE_TYPE_NAMES.get(csr.etype[idx], "REF_DEP")
            if etype_name == "REF_DEP" and (src_id, dst_id) in ref_role_map:
                roles[idx] = ref_role_map[(src_id, dst_id)]
            elif etype_name == "PROVES":
                roles[idx] = tc.EDGE_ROLE_ENUM["PROOF_OF_TARGET"]
            elif etype_name == "DEFINES_SYM":
                roles[idx] = tc.EDGE_ROLE_ENUM["DEFINITION_USE"]
            elif src_kind == "PROOF":
                roles[idx] = tc.EDGE_ROLE_ENUM["PROOF_STEP"]
            elif src_kind in FORMAL_CLAIM_KINDS:
                roles[idx] = tc.EDGE_ROLE_ENUM["LOGICAL_PREMISE"]
            elif src_kind in ("ABSTRACT", "SECTION", "SUBSECTION", "PARAGRAPH"):
                roles[idx] = tc.EDGE_ROLE_ENUM["SUMMARY_MENTION"]
            else:
                roles[idx] = tc.EDGE_ROLE_ENUM["CONTEXTUAL_REF"]
    return tuple(roles)


def extract_l2_skeleton(
    ntkf_path: pathlib.Path,
    label: str,
) -> alg.KnowledgeObject:
    """Extract an honest UNRESOLVED L2 KnowledgeObject skeleton directly from a real .ntkf file."""
    raw = tc.read_bounded_regular_file(ntkf_path, tc.MAX_FILE_BYTES)
    file_sha = hashlib.sha256(raw).hexdigest()
    _, merkle_bytes, _ = tc.parse_and_verify_header_toc(memoryview(raw))
    doc = tc.decode_tkf(raw)

    target_node = None
    for n in doc.nodes:
        if _node_label(doc, n.node_id) == label:
            target_node = n
            break
    if target_node is None:
        raise alg.AlgebraSecurityError(f"Label {label!r} not found in {ntkf_path.name}")

    nid = target_node.node_id
    title = _node_title(doc, nid) or label
    et_ref = tc.EDGE_TYPE_BY_NAME["REF_DEP"]

    assumptions: List[alg.Statement] = []
    seen_dep: Set[str] = set()
    for k in range(doc.edges.indptr[nid], doc.edges.indptr[nid + 1]):
        if doc.edges.etype[k] == et_ref:
            dst = doc.edges.dst[k]
            dlbl = _node_label(doc, dst) or f"node:{dst}"
            if dlbl not in seen_dep:
                seen_dep.add(dlbl)
                assumptions.append(
                    alg.Statement(
                        "OPEN_OBLIGATION",
                        alg.OpenObligation(f"Unformalized premise dependency on {dlbl}", origin_label=dlbl),
                    )
                )

    rel_bounds: List[str] = []
    for i in range(len(doc.relations.head_node)):
        if doc.relations.head_node[i] == nid and not doc.relations.tail_is_node[i]:
            rname = tc.REL_TYPE_NAMES[doc.relations.rel_type[i]]
            if rname == "BOUNDS":
                rel_bounds.append(doc.symbols[doc.relations.tail_id[i]])
    if not assumptions:
        assumptions.append(
            alg.Statement(
                "OPEN_OBLIGATION",
                alg.OpenObligation(f"Unformalized hypotheses of {label} ({title})", origin_label=label),
            )
        )

    sym_args = tuple(sorted(set(rel_bounds))[:6]) or (label,)
    dom = alg.DomainContext(
        theory_id=f"ntkf:{ntkf_path.stem}",
        sorts=("Object",),
        symbols=tuple(sorted(set(sym_args) | {f"Claim_{label}"})),
    )
    concl = alg.Statement("PREDICATE", alg.Predicate(f"Claim_{label}", sym_args))
    prov = alg.PhysicalProvenance(
        file_sha256=file_sha,
        root_merkle_sha256=merkle_bytes.hex(),
        node_id=nid,
        label=label,
    )
    return alg.make_knowledge_object(
        obj_id=f"{ntkf_path.stem}::{label}",
        variables=(),
        domain=dom,
        assumptions=assumptions,
        conclusions=(concl,),
        skolem_deps=(),
        evidence=alg.Evidence(
            status=alg.EpistemicStatus.UNRESOLVED,
            unresolved_reasons=(f"Extracted L1 skeleton from {ntkf_path.name}; formal certificate not yet attached",),
            provenance=prov,
        ),
    )


def discover_composable_candidates(
    ntkf_path: pathlib.Path,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """L0/L1 FACT spectral candidate retriever: ranks formal claim pairs for L3 COMPOSE/TRANSFER."""
    raw = tc.read_bounded_regular_file(ntkf_path, tc.MAX_FILE_BYTES)
    doc = tc.decode_tkf(raw)
    ft = doc.factor
    rk = ft.rank
    if rk == 0:
        return []

    # Reconstruct rank-r latent vectors u_i = q_u[i] * s_u * sigma directly from INT8 FACT
    claims: List[Tuple[int, str, str, List[float]]] = []
    q_u = memoryview(ft.q_u).cast("b")
    for n in doc.nodes:
        kname = tc.NODE_KIND_NAMES[n.kind]
        lbl = _node_label(doc, n.node_id)
        if kname in FORMAL_CLAIM_KINDS and lbl:
            base = n.node_id * rk
            vec = [float(q_u[base + c]) * ft.s_u[c] * ft.sigma[c] for c in range(rk)]
            norm = math.sqrt(sum(x * x for x in vec))
            if norm > 1e-12:
                vec = [x / norm for x in vec]
            claims.append((n.node_id, lbl, _node_title(doc, n.node_id), vec))

    et_ref = tc.EDGE_TYPE_BY_NAME["REF_DEP"]
    direct_edges: Set[Tuple[int, int]] = set()
    for u in range(len(doc.nodes)):
        for k in range(doc.edges.indptr[u], doc.edges.indptr[u + 1]):
            if doc.edges.etype[k] == et_ref:
                direct_edges.add((u, doc.edges.dst[k]))

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for i in range(len(claims)):
        ni, li, ti, vi = claims[i]
        for j in range(i + 1, len(claims)):
            nj, lj, tj, vj = claims[j]
            cos = sum(a * b for a, b in zip(vi, vj))
            linked = (ni, nj) in direct_edges or (nj, ni) in direct_edges
            score = cos + (0.25 if linked else 0.0)
            scored.append((
                score,
                {
                    "pair": [li, lj],
                    "node_ids": [ni, nj],
                    "titles": [ti, tj],
                    "fact_cosine": round(cos, 4),
                    "direct_ecsr_link": linked,
                    "combined_score": round(score, 4),
                },
            ))
    scored.sort(key=lambda x: (-x[0], x[1]["pair"]))
    return [item for _, item in scored[:top_k]]


def run_real_corpora_algebra_demo(
    openai_ntkf: pathlib.Path,
    npt_cqa_ntkf: pathlib.Path,
) -> Dict[str, Any]:
    """Execute a complete end-to-end verified L2/L3 algebra demonstration over both bundled .ntkf files."""
    # ---- 1. OpenAI Monograph: L1 -> L2 Edge Classification + Universality Cost Delta + Skolem Cycle Guard ----
    openai_raw = tc.read_bounded_regular_file(openai_ntkf, tc.MAX_FILE_BYTES)
    openai_doc = tc.decode_tkf(openai_raw)
    thm_a3_edges = classify_l2_edges(openai_doc, target_label="thm:A3")
    by_src = {e["src"]: e["l2_role"] for e in thm_a3_edges}
    with MmapTKF(openai_ntkf) as mf:
        a3_nid = mf.label_lookup("thm:A3")
        a3_prov = alg.PhysicalProvenance(
            file_sha256=hashlib.sha256(openai_raw).hexdigest(),
            root_merkle_sha256=mf.root_merkle_sha256.hex(),
            node_id=a3_nid,
            label="thm:A3",
        )

    # Quantifier-order universality cost: forall T exists F vs exists F forall T
    spec_2x2_relaxed = alg.MinimaxSpec(
        cases=("X", "Y"),
        methods=("A", "B"),
        groups=("X", "Y"),
        loss=((Fraction(0), Fraction(2)), (Fraction(2), Fraction(0))),
    )
    k_scope_2x2 = alg.generalize_scope(
        spec_2x2_relaxed,
        strict_groups=("shared", "shared"),
        obj_id="thm:A3:scope_cost_2x2",
        provenance=a3_prov,
    )

    # Non-trivial asymmetric 3x3 exact rational game
    spec_3x3_relaxed = alg.MinimaxSpec(
        cases=("T1", "T2", "T3"),
        methods=("F1", "F2", "F3"),
        groups=("T1", "T2", "T3"),
        loss=(
            (Fraction(0), Fraction(3), Fraction(1)),
            (Fraction(2), Fraction(0), Fraction(2)),
            (Fraction(3), Fraction(1), Fraction(0)),
        ),
    )
    k_scope_3x3 = alg.generalize_scope(
        spec_3x3_relaxed,
        strict_groups=("uniform", "uniform", "uniform"),
        obj_id="thm:A3:scope_cost_3x3",
        provenance=a3_prov,
    )

    # Demonstrate Skolem/DQBF cycle guard rejecting illegal quantifier inversion in COMPOSE!
    skolem_cycle_rejected = False
    dom_q = alg.DomainContext("QuantifierScope", ("Tensor", "Method"), ("Admissible",))
    k_ok_1 = alg.make_knowledge_object(
        "K_sk1",
        (alg.VarBinding("T", "Tensor", alg.Quantifier.FORALL), alg.VarBinding("F", "Method", alg.Quantifier.EXISTS)),
        dom_q,
        (),
        (alg.Statement("PREDICATE", alg.Predicate("Admissible", ("F", "T"))),),
        (("F", "T"),),
        alg.Evidence(alg.EpistemicStatus.UNRESOLVED, unresolved_reasons=("demonstration premise",)),
    )
    try:
        # Attempting to make FORALL T depend on EXISTS F MUST raise ScopeCycleError!
        alg.verify_skolem_dag(k_ok_1.variables, (("F", "T"), ("T", "F")))
    except alg.ScopeCycleError:
        skolem_cycle_rejected = True

    # ---- 2. NPT-CQA Paper: Certified COMPOSE, TRANSFER (MMT), RELAX, REMOVE, and 3 Identities ----
    npt_raw = tc.read_bounded_regular_file(npt_cqa_ntkf, tc.MAX_FILE_BYTES)
    npt_sha = hashlib.sha256(npt_raw).hexdigest()
    _, npt_merkle, _ = tc.parse_and_verify_header_toc(memoryview(npt_raw))
    candidates = discover_composable_candidates(npt_cqa_ntkf, top_k=5)

    # Formalized exact rational linear core of thm:bank + thm:deficit (from nagi-npt-cqa.ntkf)
    dom_rdna2 = alg.DomainContext(
        theory_id="NPT_CQA_RDNA2_LDS",
        sorts=("Metric",),
        symbols=("phi_bank", "wait_cycles", "deficit", "pad_ok", "BanksEqual32", "Wave32Sync"),
    )
    # K_bank: under XOR/pad zero-conflict condition (phi_bank <= 1) and redundant guard (pad_ok <= 10),
    # proves phi_bank <= 1 (exact Farkas multiplier [1, 0])
    k_bank = alg.make_knowledge_object(
        obj_id="npt_cqa::thm:bank",
        variables=(
            alg.VarBinding("phi_bank", "Metric", alg.Quantifier.FORALL),
            alg.VarBinding("pad_ok", "Metric", alg.Quantifier.FORALL),
        ),
        domain=dom_rdna2,
        assumptions=(
            alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({"phi_bank": 1}, 1, "xor_zero_conflict")),
            alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({"pad_ok": 1}, 10, "redundant_guard")),
        ),
        conclusions=(
            alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({"phi_bank": 1}, 1, "bank_factor_unit")),
        ),
        skolem_deps=(),
        evidence=alg.Evidence(
            status=alg.EpistemicStatus.PROVED,
            certificates=(alg.Certificate("FARKAS_INEQ_CERT", {"conclusion_idx": 0, "multipliers": ["1", "0"]}),),
            provenance=alg.PhysicalProvenance(npt_sha, npt_merkle.hex(), 20, "thm:bank"),
        ),
    )

    # K_deficit: given phi_bank <= 1 and deficit - 4*phi_bank - wait_cycles <= 0 and wait_cycles <= 2,
    # proves deficit <= 6 (Farkas multipliers [4, 1, 1] -> 4*1 + 0 + 2 = 6!)
    k_deficit = alg.make_knowledge_object(
        obj_id="npt_cqa::thm:deficit",
        variables=(
            alg.VarBinding("phi_bank", "Metric", alg.Quantifier.FORALL),
            alg.VarBinding("wait_cycles", "Metric", alg.Quantifier.FORALL),
            alg.VarBinding("deficit", "Metric", alg.Quantifier.FORALL),
        ),
        domain=dom_rdna2,
        assumptions=(
            alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({"phi_bank": 1}, 1, "bank_factor_unit")),
            alg.Statement(
                "LINEAR_INEQ",
                alg.LinearIneq.from_mapping({"deficit": 1, "phi_bank": -4, "wait_cycles": -1}, 0, "pipeline_model"),
            ),
            alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({"wait_cycles": 1}, 2, "barrier_wait_cap")),
        ),
        conclusions=(
            alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({"deficit": 1}, 6, "deficit_bound")),
        ),
        skolem_deps=(),
        evidence=alg.Evidence(
            status=alg.EpistemicStatus.PROVED,
            certificates=(alg.Certificate("FARKAS_INEQ_CERT", {"conclusion_idx": 0, "multipliers": ["4", "1", "1"]}),),
            provenance=alg.PhysicalProvenance(npt_sha, npt_merkle.hex(), 26, "thm:deficit"),
        ),
    )

    # COMPOSE(k_bank, k_deficit) -> new certified theorem with composed Farkas multipliers!
    k_composed = alg.compose(k_bank, k_deficit, obj_id="npt_cqa::thm:bank_composed_deficit")
    store = {k_bank.structural_sha256: k_bank, k_deficit.structural_sha256: k_deficit}
    comp_verify = alg.verify_knowledge_object(k_composed, store=store)

    # REMOVE dead premise (index 1: redundant_guard) -> PROVED with fewer assumptions!
    k_pruned = alg.remove_assumption(k_bank, 1, obj_id="npt_cqa::thm:bank_pruned")
    # RELAX load-bearing premise wait_cycles <= 2 to wait_cycles <= 5 -> REFUTED with exact COUNTEREXAMPLE_CERT!
    k_relaxed_refuted = alg.relax(k_deficit, 2, 5, obj_id="npt_cqa::thm:deficit_relaxed_wait5")

    # TRANSFER via MMT Theory Morphism: RDNA2_LDS_32Bank -> CUDA_SM89_Shmem_32Bank
    k_bank_pred = alg.make_knowledge_object(
        obj_id="npt_cqa::thm:bank_arch",
        variables=(alg.VarBinding("stride", "LaneIndex", alg.Quantifier.FORALL),),
        domain=alg.DomainContext("RDNA2_LDS_32Bank", ("LaneIndex",), ("Banks32", "Wave32Sync", "ZeroBankConflict")),
        assumptions=(
            alg.Statement("PREDICATE", alg.Predicate("Banks32", ("stride",))),
            alg.Statement("PREDICATE", alg.Predicate("Wave32Sync", ("stride",))),
        ),
        conclusions=(alg.Statement("PREDICATE", alg.Predicate("ZeroBankConflict", ("stride",))),),
        skolem_deps=(),
        evidence=alg.Evidence(
            status=alg.EpistemicStatus.PROVED,
            certificates=(
                alg.Certificate(
                    "THEORY_AXIOM_CERT",
                    {
                        "theory_id": "RDNA2_LDS_32Bank",
                        "axiom_name": "thm_bank_arch_rdna2",
                        "conclusion_idx": 0,
                    },
                ),
            ),
            provenance=alg.PhysicalProvenance(npt_sha, npt_merkle.hex(), 20, "thm:bank"),
        ),
    )
    trusted_rdna2 = {"RDNA2_LDS_32Bank": {k_bank_pred.structural_sha256}}
    mu_rdna2_to_cuda = alg.TheoryMorphism(
        name="mu_rdna2_to_cuda_sm89",
        source_theory="RDNA2_LDS_32Bank",
        target_theory="CUDA_SM89_Shmem_32Bank",
        sort_map={"LaneIndex": "WarpLane"},
        symbol_map={
            "Banks32": "ShmemBanks32",
            "Wave32Sync": "Warp32Sync",
            "ZeroBankConflict": "ZeroShmemConflict",
        },
    )
    # 1st transfer: only ShmemBanks32 axiom known -> Warp32Sync flagged explicitly as UNRESOLVED!
    k_cuda_partial = alg.transfer(
        k_bank_pred,
        mu_rdna2_to_cuda,
        target_axioms=(alg.Statement("PREDICATE", alg.Predicate("ShmemBanks32", ("stride",))),),
        obj_id="cuda_sm89::thm:bank_partial",
        trusted_axioms=trusted_rdna2,
    )
    # 2nd transfer: both axioms supplied -> PROVED and verified against store + trusted target axioms!
    cuda_full_axioms = (
        alg.Statement("PREDICATE", alg.Predicate("ShmemBanks32", ("stride",))),
        alg.Statement("PREDICATE", alg.Predicate("Warp32Sync", ("stride",))),
    )
    k_cuda_proved = alg.transfer(
        k_bank_pred,
        mu_rdna2_to_cuda,
        target_axioms=cuda_full_axioms,
        obj_id="cuda_sm89::thm:bank_proved",
        trusted_axioms=trusted_rdna2,
    )
    alg.verify_knowledge_object(
        k_cuda_proved,
        store={k_bank_pred.structural_sha256: k_bank_pred},
        trusted_axioms=trusted_rdna2,
        trusted_target_axioms={"CUDA_SM89_Shmem_32Bank": cuda_full_axioms},
    )

    # Identity #2 (alpha-invariance) & Identity #3 (EQUIV_CERT between 2*x <= 2 and x <= 1)
    k_alpha_clone = alg.make_knowledge_object(
        obj_id="npt_cqa::thm:bank_alpha_renamed",
        variables=(
            alg.VarBinding("b_factor", "Metric", alg.Quantifier.FORALL),
            alg.VarBinding("g_flag", "Metric", alg.Quantifier.FORALL),
        ),
        domain=dom_rdna2,
        assumptions=(
            alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({"b_factor": 1}, 1)),
            alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({"g_flag": 1}, 10)),
        ),
        conclusions=(
            alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({"b_factor": 1}, 1)),
        ),
        skolem_deps=(),
        evidence=alg.Evidence(
            status=alg.EpistemicStatus.PROVED,
            certificates=(alg.Certificate("FARKAS_INEQ_CERT", {"conclusion_idx": 0, "multipliers": ["1", "0"]}),),
        ),
    )
    k_scaled = alg.make_knowledge_object(
        obj_id="npt_cqa::thm:bank_scaled_2x",
        variables=(
            alg.VarBinding("phi_bank", "Metric", alg.Quantifier.FORALL),
            alg.VarBinding("pad_ok", "Metric", alg.Quantifier.FORALL),
        ),
        domain=dom_rdna2,
        assumptions=(
            alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({"phi_bank": 2}, 2)),
            alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({"pad_ok": 1}, 10)),
        ),
        conclusions=(
            alg.Statement("LINEAR_INEQ", alg.LinearIneq.from_mapping({"phi_bank": 2}, 2)),
        ),
        skolem_deps=(),
        evidence=alg.Evidence(
            status=alg.EpistemicStatus.PROVED,
            certificates=(alg.Certificate("FARKAS_INEQ_CERT", {"conclusion_idx": 0, "multipliers": ["1", "0"]}),),
        ),
    )
    equiv_cert = alg.certify_linear_equivalence(k_bank, k_scaled)

    return {
        "openai_case_study": {
            "thm_a3_node_id": a3_nid,
            "incoming_edges_total": len(thm_a3_edges),
            "key_node_roles": {
                "node_46": by_src.get(46),
                "node_52": by_src.get(52),
                "node_58": by_src.get(58),
                "node_622": by_src.get(622),
                "node_623": by_src.get(623),
                "node_624": by_src.get(624),
            },
            "universality_cost_2x2": {
                "status": k_scope_2x2.evidence.status.value,
                "relaxed_value": alg.fmt_rational(k_scope_2x2.conclusions[0].payload.relaxed_value),
                "strict_value": alg.fmt_rational(k_scope_2x2.conclusions[0].payload.value),
                "delta": alg.fmt_rational(k_scope_2x2.conclusions[0].payload.delta),
            },
            "universality_cost_3x3": {
                "status": k_scope_3x3.evidence.status.value,
                "relaxed_value": alg.fmt_rational(k_scope_3x3.conclusions[0].payload.relaxed_value),
                "strict_value": alg.fmt_rational(k_scope_3x3.conclusions[0].payload.value),
                "delta": alg.fmt_rational(k_scope_3x3.conclusions[0].payload.delta),
            },
            "skolem_cycle_rejected_fail_closed": skolem_cycle_rejected,
        },
        "npt_cqa_case_study": {
            "fact_spectral_composable_candidates": candidates,
            "compose_verified": comp_verify,
            "compose_farkas_multipliers": [
                c.data["multipliers"] for c in k_composed.evidence.certificates if c.kind == "FARKAS_INEQ_CERT"
            ][0],
            "remove_dead_premise": {
                "status": k_pruned.evidence.status.value,
                "assumptions_before": len(k_bank.assumptions),
                "assumptions_after": len(k_pruned.assumptions),
            },
            "relax_load_bearing_premise": {
                "status": k_relaxed_refuted.evidence.status.value,
                "counterexample": k_relaxed_refuted.evidence.certificates[0].data["assignment"],
            },
            "mmt_transfer_rdna2_to_cuda": {
                "partial_status": k_cuda_partial.evidence.status.value,
                "partial_unresolved_reasons": list(k_cuda_partial.evidence.unresolved_reasons),
                "full_status": k_cuda_proved.evidence.status.value,
            },
            "three_identities": {
                "alpha_renamed_structural_hash_equal": k_bank.structural_sha256 == k_alpha_clone.structural_sha256,
                "scaled_form_structural_hash_distinct": k_bank.structural_sha256 != k_scaled.structural_sha256,
                "equivalence_cert_verified": equiv_cert.kind == "EQUIV_CERT",
            },
        },
    }
