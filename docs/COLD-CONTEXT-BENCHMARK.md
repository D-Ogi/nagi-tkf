# Cold-Context AI Comprehension Benchmark (`NAGI-TKF v1-rc1`)

## Objective

Measure whether an AI agent with **zero prior knowledge** of a 12,282-line mathematical research monograph can accurately verify provenance, reconstruct core theorem equations, trace deferred proofs and multi-hop dependency cones, and query symbol distributions using **only** a compiled `.ntkf` binary container and `tkf.py` - without ever accessing the source LaTeX, PDF, or README files.

## Target Corpus

- **Bundled `SEMANTIC_TENSOR` container:** `examples/openai-sac-atg.ntkf` (`575,436` bytes uncompressed with pinned Page-0 `BOOT` embedded; `572,556` bytes with `BOOT` omitted; 0 raw prose tokens, canonical `EROL` L2 roles + verified `KOBJ`/`CERT` anchors - over 2.2x smaller than the 1.30 MB compressed PDF)
- **Source corpus encoded:**
  - `main.tex` (`571,409` bytes, 12,282 lines, `100.0%` non-whitespace coverage, `0` unresolved references)
  - `README.md` (`1,757` bytes, `100.0%` coverage)
  - `lean-385.md` (`1,968` bytes, `100.0%` coverage)
  - `paper.pdf` (`1,300,293` bytes, cryptographic SHA-256 provenance)
- **Graph & Math-AST tensors:** `865` nodes, `3,159` symbols (`SEMANTIC_TENSOR`; `5,320` in `VERBATIM`), `7,123` compiled Math-AST expressions (`49,127` `MAST` opcode nodes, max depth `7`), `2,573` CSR edges (with canonical `EROL` L2 roles), `100` hyperedges (`85` `PROOF_BUNDLE`, `15` `SECTION_CLUSTER`), `9,105` `SMTX` entries, `6,724` `RELT` propositions, `865 x 12` finite `FEAT` matrix.

## Protocol

1. A fresh evaluation context with zero prior exposure to the paper was restricted exclusively to running `tkf.py` subcommands against the compiled `.ntkf` binary (tested in `VERBATIM` mode for full prose/equation reconstruction and in `SEMANTIC_TENSOR` mode for spectral + structural retrieval).
2. Direct file reads of `main.tex`, `paper.pdf`, `README.md`, or any external summary were forbidden.
3. Six verifiable questions were scored against ground truth:
   - **Q1 (Integrity & Coverage):** Verify Merkle root, total nodes, compiled Math-AST count, non-whitespace coverage %, and unresolved reference count.
   - **Q2 (Central Theorem & Equation Reconstruction):** Identify the #1 theorem by PageRank, its `PROVES` edge target, and reconstruct its exact mathematical statement and equations from `MAST` (+ `TOKS` in `VERBATIM`).
   - **Q3 (Deferred Proof & Dependency Cone):** Trace the 3-hop dependency cone and deferred proof of `thm:N1` (*Jet windows*).
   - **Q4 (Sparse Symbol Slicing):** Extract exact corpus-wide occurrence counts and heaviest theorem/proof concentrations for `\lambda` and `\omega` from `SMTX`.
   - **Q5 (N-ary Proof Hypergraph):** Inspect `PROOF_BUNDLE` hyperedge roles (`CLAIM`, `PROOF`, `DEPENDS_ON`, `CITES`) for `thm:A3`.
   - **Q6 (Bound Provenance & Non-Hallucination Check):** Enumerate all bound `ARTS` artifacts and determine from `artifact:lean-385.md` whether this paper's main theorems are formalized in Lean 4.

## Results

| Metric | Result |
|---|---|
| Questions answered accurately | **6 / 6 (100%)** |
| Core queries required (known flags) | **11-14 CLI calls** |
| Total structured output consumed | **~55-65 KB JSON (~15k tokens)** |
| Raw source corpus avoided | **571 KB LaTeX + 1.30 MB PDF** (~9x-10x smaller context) |
| Cryptographic verification | `VERIFIED`, `canonical_roundtrip_bit_exact: true` |

### Key Verified Reconstructions (Strictly From Binary Tensors)
- **Q2 (`thm:A3`, id `13`, PageRank `2.8179`, `in_deg_ref = 20`, proved by node `52`):** Correctly reconstructed `eq:A-scale` ($P_\lambda(T;\mathbf{x}) = \lambda P_1(T;\mathbf{x}/\lambda)$) and `eq:A-height` ($P_\lambda(T) \le H(T)$ and $\sum_p \mathbb{E}_{\lambda,p}[H(T) - P_\lambda(T)] \le \lambda h_\infty(T)$) directly from binary `MAST` opcode streams.
- **Q3 (`thm:N1`, id `740`):** Located its deferred proof 65 nodes downstream (`id: 805`), computed its exact 3-hop cone (`42` nodes across `THEOREM`, `LEMMA`, `PROPOSITION`, `COROLLARY`, `DEFINITION`, `EQUATION`, `PROOF`, `SUBSECTION`) and unbounded transitive cone (`106` nodes).
- **Q4 (`SMTX` slices):** `\lambda` (`59` nodes, `205` occurrences, peaking at `thm:A3` and its proof with `14` each); `\omega` (`55` nodes, `96` occurrences).
- **Q5 (`HYPE` `he_id: 0`):** Head `thm:A3` (`6` members: `CLAIM` `13`, `PROOF` `52`, `DEPENDS_ON` `def:A-price` + `eq:A-entries`, `CITES` `cite:Adelic` + `cite:Prokhorov`).
- **Q6 (`ARTS` + `artifact:lean-385.md`):** Correctly verified that Lean 4 formalizes Beal's conjecture / Fermat's Last Theorem from the first paper of Family 385 and explicitly does *not* cover the main theorems of this monograph.

## Ergonomic Capabilities Validated

1. **`PROVES` metadata on `PROOF` summaries:** `tkf.py` attaches `"proves": {"id", "kind", "label"}` directly to `PROOF` summaries, eliminating extra lookup round-trips.
2. **Zero inner-label aliasing on `PROOF` nodes:** Inner `\label{eq:...}` / `\label{fig:...}` labels inside `proof` environments remain resolvable via `REF_DEP` without overriding the `PROOF` node's primary label.
3. **Explicit truncation metadata & compact `--text` view:** List/cone/node/AST commands emit `"total"`, `"shown"`, `"truncated"`, and `node --text` renders compact detokenized text with `<MATH#id>` placeholders (~4x smaller JSON than token arrays).
4. **Hyperedge sorting & batched node queries:** `hyperedges --sort-by member_count` and multi-target `node id1 id2 ...`.
