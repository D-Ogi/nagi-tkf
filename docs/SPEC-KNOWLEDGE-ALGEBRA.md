# NAGI-TKF Certified Knowledge Algebra (L2/L3/L4 Specification)

Status: `v1-rc1` mathematical semantics and algebraic verification layer (`src/nagi_tkf/algebra.py`, `src/nagi_tkf/algebra_bridge.py`, `src/nagi_tkf/tensor_knowledge_bridge.py`, `src/nagi_tkf/epistemic_kernel.py`).

---

## 1. Five-Layer Architecture (Separating Mathematics from Physical Storage)

Physical memory layouts (`mmap`, 64-byte alignment, 4 KiB OS pages, SHA-256 digests) are engineering transport mechanisms. A durable knowledge representation cleanly separates physical realization from mathematical semantics:

| Layer | Name | Responsibility | Implementation |
|---|---|---|---|
| **L0** | Physical Representation | Zero-copy `mmap`, 64B-aligned SoA arrays, Merkle TOC, 4 KiB `.ntkp` shards | `core.py`, `mmap_engine.py`, `pack.py` |
| **L1** | Document & Tensor Structure | `SYMT`, `LIDX`, `NODE`, `MAST`, `ECSR`/`RCSR`, `HYPE`, `RELT`, `FACT`, `FEAT` | `core.py`, `latex_compiler.py`, `tensor_factor.py` |
| **L2** | Mathematical Semantics | Typed `EROL` edge roles, elementary objects $K = (V, D, A, C, R, E)$, declarative `OPDF`, 3 identities | `algebra.py`, `algebra_bridge.py`, `epistemic_kernel.py` |
| **L3** | Certified Operations | `COMPOSE`, `TRANSFER`, `RELAX`, `REMOVE`, `GENERALIZE`, `VERIFY`, `TensorKnowledgeStore` | `algebra.py`, `tensor_knowledge_bridge.py`, `epistemic_kernel.py` |
| **L4** | Discovery & Verification Loop | GPU `FACT` retrieval + autonomous proposal/synthesis + independent zero-trust verification | `tensor_knowledge_bridge.py`, `discovery_engine.py`, `crucial_experiment.py` |

**Synergy across layers:**
- L2/L3 alone faces $O(M^2)$ combinatorial explosion across large corpora when searching for composable theorem pairs or cross-domain theory morphisms.
- L0/L1 alone is a zero-trust container and spectral retriever, not a reasoning calculus.
- Together: L0/L1 (`MmapTKF` + `FACT`) narrows large corpora to top-$k$ candidate theorem pairs in sub-millisecond time; an automated proposer constructs substitutions, theory morphisms, lemmas, operators, or witnesses; the small deterministic L3 verifier checks every step independently and seals certified objects natively inside `KOBJ`/`OPDF`/`CERT`.

---

## 2. Elementary Knowledge Object $K = (V, D, A, C, R, E)$

An elementary knowledge object is an immutable 6-tuple $K = (V, D, A, C, R, E)$:

1. **$V$ (Typed Quantified Variables):** Ordered sequence `(name, sort, quantifier)` with `quantifier` in `{FORALL, EXISTS, PARAM}`.
2. **$D$ (Domain and Theory Context):** Named theory signature `(theory_id, sorts, symbols, domain_constraints)`.
3. **$A$ (Assumptions and Open Obligations):** Ordered tuple of typed statements (`LINEAR_INEQ` over exact `fractions.Fraction`, symbolic `PREDICATE`, finite rational `MINIMAX_SPEC`, or explicit `OPEN_OBLIGATION` that no operator may silently drop).
4. **$C$ (Conclusions):** Ordered tuple of typed statements (`LINEAR_INEQ`, `PREDICATE`, or `MINIMAX_BOUND`).
5. **$R$ (Allowed Dependencies / Skolem-DQBF Scope Relation):** Directed edges `(existential_var, universal_var)` required to form a DAG (`ScopeCycleError` on cycle). Distinguishes $\forall T\,\exists F$ ($R = \{(F, T)\}$) from $\exists F\,\forall T$ ($R = \emptyset$).
6. **$E$ (Evidence, Provenance, and Certificates):** Three-valued `EpistemicStatus` (`PROVED`, `UNRESOLVED`, `REFUTED`). Absence of proof is never conflated with refutation (`UNRESOLVED != REFUTED`).

---

## 3. Three Distinct Identities

1. **Physical Identity (`physical_sha256`):** Cryptographic SHA-256 of serialized `.ntkf` bytes and L0/L1 provenance `(file_sha256, root_merkle_sha256, node_id, label)`.
2. **Structural Identity (`structural_sha256`):** Canonical SHA-256 after de Bruijn alpha-canonicalization (invariant under bound-variable renaming, strictly sensitive to quantifier order and Skolem scope $R$).
3. **Mathematical Equivalence (`EQUIV_CERT`):** Explicit independently verified bidirectional derivation certificate (`K1 => K2` and `K2 => K1`), never approximated by hashing.

---

## 4. Semantic Edge Typing (`EROL`)

Every forward `ECSR` edge carries a canonical L2 role byte in `EROL`:

| Enum | L2 Edge Role | Mathematical Meaning | Logical Dependency? |
|---:|---|---|---|
| `0` | `CONTEXTUAL_REF` | Narrative cross-reference outside overview lists and proof setups | No |
| `1` | `SUMMARY_MENTION` | Overview/introduction pointer or high-fanout prose summary | No |
| `2` | `DEFINITION_USE` | Reference to a `DEFINITION` / notation node or `DEFINES_SYM` edge | Yes (signature/type) |
| `3` | `PREMISE_SETUP` | Technical prose immediately setting up a claim/proof consuming target | Context / Scope setup |
| `4` | `LOGICAL_PREMISE` | Formal claim (`THEOREM`/`LEMMA`/`PROPOSITION`/`COROLLARY`) depending on target | Yes (premise) |
| `5` | `PROOF_STEP` | Proof of another claim invoking target inside its derivation | Yes (proof step) |
| `6` | `PROOF_OF_TARGET` | Proof body explicitly proving the target claim (`PROVES` edge) | Yes (justification) |

---

## 5. Six Algebraic Operators (L3) and `TensorKnowledgeStore`

### 5.1 Symbolic and Linear Algebra Operators (`src/nagi_tkf/algebra.py`)
- **`VERIFY(K)`:** Zero-trust deterministic exact-rational verifier checking `structural_sha256`, Skolem DAG acyclicity, full conclusion coverage, `FARKAS_INEQ_CERT`, `MINIMAX_SCOPE_CERT`, `THEORY_AXIOM_CERT`, store-verified `COMPOSE_CUT_CERT` and `TRANSFER_MORPHISM_CERT`, `COUNTEREXAMPLE_CERT`, and `EQUIV_CERT`.
- **`COMPOSE(K1, K2, subst)`:** Cut / Modus Ponens with Skolem acyclicity checking and obligation monotonicity.
- **`TRANSFER(K, morphism, target_axioms)`:** MMT-style theory morphism preserving truth and tracking undischarged obligations.
- **`RELAX(K, idx, weaker)` and `REMOVE(K, idx)`:** Premise weakening and ablation emitting re-verified `PROVED`, `REFUTED` (`COUNTEREXAMPLE_CERT`), or `UNRESOLVED`.
- **`GENERALIZE(K, strict_groups)`:** Computes exact universality gap $\Delta = v(R_{\text{strict}}) - v(R_{\text{relaxed}}) \ge 0$ via primal/dual `MINIMAX_SCOPE_CERT`.

### 5.2 Certified Tensor Knowledge Store and L4 Loop (`src/nagi_tkf/tensor_knowledge_bridge.py`)
- **`TensorKnowledgeStore`:** Content-addressed, recursively immutable (`MappingProxyType` / `tuple`), strictly zero-float store supporting exact order-3/order-4 (`ExactTensor`) and general order-$n$ (`SparseOrderNTensor`) tensors plus 16 independently scratch-verified fact kinds (`CP_RANK_UB`, `BORDER_RANK_UB`, `KOSZUL_BORDER_RANK_LB`, `BIPARTITE_BORDER_RANK_LB`, `BORDER_APOLARITY_LB`, `PRIME_EDGE_DELETION`, `CUMULANT_CANCELLATION`, `BLOOM_DISAMBIGUATION`, `PARTITION_PIGEONHOLE_LB`, `TWO_SITE_SHARPNESS`, `PAIRWISE_REFLECTION_OBSTRUCTION`, `TRILATERATION_UB`, `RESTRICTION`, `NON_DEGENERATION`, `HN_IQS_LOSS`, `TRIANGLE_MATMUL_LOSS`).
- **Constructive inference rules:** `compose_restrictions`, `transfer_cp_upper_bound`, `transfer_border_cp_upper_bound`, and same-order `deduce_non_degeneration`.
- **Automated L4 discovery loop (`run_l4_discovery_loop`):** Iteratively composes transitive restrictions, transfers upper bounds, deduces cross-family non-degenerations (e.g., $CW_4 \not\trianglerighteq V_3$ combining border-rank upper bound `6` with $(1,1,1)$-border apolarity lower bound `7`), and emits explicit `UNRESOLVED_OBLIGATION` records whenever lower bounds do not strictly exceed upper bounds.

---

## 6. Relation to Prior Art

This layer builds explicitly on established mathematical foundations: MMT theory graphs and morphisms (Rabe and Kohlhase), DQBF/Henkin quantifier dependency graphs, von Neumann minimax and Farkas linear duality, and proof-carrying code / minimal trusted-kernel verification. The engineering contribution is integrating these exact-rational algebraic and epistemic verification layers natively inside a zero-copy 64-byte aligned binary tensor container (`NAGI-TKF v1-rc1`).
