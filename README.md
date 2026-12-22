# NAGI-TKF (`v1-rc1`)

`NAGI-TKF` (Nagi Tensor-Knowledge Format) is an **external, cumulative, independently verifiable epistemic memory** for AI systems, built as a zero-copy `mmap`, zero-trust binary tensor-hypergraph and proof-carrying knowledge container. Instead of letting knowledge decay across sessions in raw prose logs (PDF, Markdown, LaTeX, HTML), `NAGI-TKF` stores facts, definitions, hypotheses, refutations, declarative operators, and step-by-step proofs in 20 uncompressed, 64-byte aligned binary sections (`BOOT..CERT`) with a 0-entropy pinned Page-0 format descriptor (`BOOT`), sparse dependency graphs (`ECSR`/`RCSR`), exact math ASTs (`MAST`), typed propositions (`RELT`), NPT-CQA INT8 spectral manifolds (`FACT`), typed L2 edge roles (`EROL`), knowledge objects (`KOBJ`), declarative operators (`OPDF`), and independently verifiable proof certificates (`CERT`).

## In Practice: Open-Source AMD GPU Driver Engineering

`NAGI-TKF` is used in practice alongside the open-source Windows 11 AMD GPU driver [D-Ogi/amdgpu-wddm](https://github.com/D-Ogi/amdgpu-wddm) (`gfx1013` / BC-250, PlayStation 5 Oberon, and newer AMD GPUs):

- **Cumulative hardware and driver memory (`examples/amdgpu-wddm-facts.ntkf`):** `tools/facts_yaml_to_ntkf.py` compiles the driver's live evidence-backed facts graph (`8` subsystem areas, `987` facts: `818` measured, `149` confirmed, `15` hypothesis, `5` refuted; `460` typed `uses`/`supports`/`supersedes`/`refutes` edges covering `gfx1013` silicon, WDDM, KMD, DPM, DCN display, RADV, vkd3d-proton, DXVK, and HLK) into a compact `982,784 B` `SEMANTIC_TENSOR` (`TOKS = 0`, zero prose-token dump, zero claim truncation) zero-copy, verify-before-parse `.ntkf` container with pinned Page-0 `BOOT`, `5` exact-rational `KOBJ` records (`54` structured benchmark quantities in `nagi-tkf/quantities/1`, zero floats), `10,226` `RELT` propositions, and NPT-CQA INT8 spectral indexing.
- **Microsecond cone and exact-quantity queries without context drift:** agents and engineers across sessions query exact prerequisite and refutation cones (`mmap-cone`), structured exact-rational measurements (`quantities --metric tg64 --subject Qwen3.6`), or semantic concepts (`semantic-query`) directly from the authenticated container instead of re-reading hundreds of kilobytes of prose or reviving already-refuted hardware hypotheses.
- **Multilinear profiling and verification discipline:** the same zero-trust, multilinear tensor methodology backs multi-factor driver performance analysis and verifiable engineering claims.

## Core Design and Security Properties

- **Zero executable surface and 0-entropy pinned Page-0 `BOOT`:** no scripts, macros, reflection, XML/YAML, symlinks, or host paths; pure Python stdlib reference implementation (zero third-party runtime dependencies). Optional self-description lives strictly in `section[0]` (`BOOT`, offset `1216`, `0 B` omitted or exact `2,877 B` pinned [schema/nagi-tkf-v1-rc1.boot.json](schema/nagi-tkf-v1-rc1.boot.json) fitting with Header + TOC inside OS Page 0 `[0..4096)`), carrying 0 bits of attacker-controlled prompt-injection entropy.
- **Zero compression (1.0x) by default:** no decompression bombs in baseline `.ntkf`/`.ntkp`; compactness comes from omitting raw prose in the default `SEMANTIC_TENSOR` profile and exact dynamic $k$-bit packing on cold streams (optional minimal-boot `NTKC v1` compressed transport `.ntkc` is strictly opt-in behind `--allow-compressed`).
- **Verify-before-parse and Lazy Verify-on-Touch:** 80-byte Merkle-authenticated header + 20-section TOC (`1,200 B`, fitting in OS Page 0 together with `BOOT`) + per-section SHA-256 + strict 64-byte zero-fill alignment; `MmapTKF` verifies only touched sections.
- **Self-extending epistemic kernel and clean-room Rust verifier:** domain-agnostic, zero-float, zero-solver proof checker (`src/nagi_tkf/epistemic_kernel.py`, zero `tensor_*.py` imports) recording assumptions, acyclic `uses` DAGs, declarative `OPDF` operators, and conclusion-bound proof steps across all 13 `STEP_RULE_LIST` rules replayed from scratch on every decode, cross-verified against an independent pure-`std` Rust verifier ([verifier-rs/](verifier-rs/), `#![forbid(unsafe_code)]`, zero external crates) built strictly from [SPEC-NAGI-TKF-v1.md](SPEC-NAGI-TKF-v1.md) and validated on the frozen [conformance/](conformance/) suite.
- **Native Lean sources, byte-exact:** `compile --lean-source` takes Lean 4 files as artifacts. Declarations become nodes with labels and dependency edges. In the `VERBATIM` profile the artifact has the `EXACT_TEXT` flag: its tokens carry every space, indent and line end, and both verifiers check the text against the SHA-256 of the file (section 4.4 of [SPEC-NAGI-TKF-v1.md](SPEC-NAGI-TKF-v1.md)). `export-exact` writes each source into a new directory as one file with the name of its module (`A.B.lean` for `A/B.lean`). The kernel does not read Lean, so the verifiers refuse each claim that a Lean node proves something or is proved (section 4.5). A verifier from before this flag refuses such a container.
- **Zero-copy `mmap` and `.ntkp` packs:** 64B-aligned SoA arrays map directly to `memoryview` / `np.frombuffer` / GPU SSBOs with 0 bytes copied; `.ntkp` packs documents on 4 KiB OS page boundaries for multi-process page sharing.

Quickstart:
```bash
python tkf.py verify examples/openai-sac-atg.ntkf
python tkf.py verify examples/nagi-npt-cqa.ntkf
python tkf.py verify examples/nagi-tkf-discoveries.ntkf
python tkf.py verify examples/amdgpu-wddm-facts.ntkf
python tkf.py verify examples/lean41.ntkf
python tkf.py quantities examples/amdgpu-wddm-facts.ntkf --subject "Qwen3.6" --metric tg64
python tkf.py semantic-query examples/amdgpu-wddm-facts.ntkf "gfx1013 dpm vram" --top 5
python tkf.py mmap-cone examples/amdgpu-wddm-facts.ntkf fact:M934 --max-depth 3
python tkf.py semantic-query examples/openai-sac-atg.ntkf witt --top 5
python tkf.py mmap-cone examples/openai-sac-atg.ntkf thm:A3 --max-depth 3
python -m unittest discover -s tests -v

# Independent clean-room Rust verifier (pure std, zero external crates)
cd verifier-rs && cargo test --release
./target/release/nagi-tkf-verifier --conformance ../conformance/manifest.json
./target/release/nagi-tkf-verifier ../examples/amdgpu-wddm-facts.ntkf
```

Lean sources (paths relative to `--lean-root`; `Demo/Basic.lean` becomes the module `Demo.Basic`):
```bash
python tkf.py compile --ref-dir paper --main main.tex --no-lean --no-pdf --profile verbatim --embed-boot \
  --lean-root lean --lean-source Demo/Basic.lean --lean-source Main.lean --out paper.ntkf
python tkf.py node paper.ntkf lean:Demo.Basic:Demo.double --text
python tkf.py export-exact paper.ntkf --out exported
```
`node --text` shows the whole node: a Lean node with its exact text, a prose node with normal spaces and with its formulas as LaTeX. `--max-tokens N` limits the output.

The node boundaries, labels (`lean:<module>:<full name>`) and edges come from a lexical reading of the source, not from Lean. A command must start in column 0. A name that is local to a declaration, or that can mean two declarations, gets no edge. A source with bidi or control characters other than LF, CR and TAB is refused.

License: PolyForm Noncommercial License 1.0.0 ([LICENSE.md](LICENSE.md)). Formal wire and epistemic specification: [SPEC-NAGI-TKF-v1.md](SPEC-NAGI-TKF-v1.md). Security model: [SECURITY.md](SECURITY.md).

---

## Bundled Self-Verifying Example Containers (`examples/`)

Every `.ntkf` file in `examples/` is a native 20-section `NAGI-TKF v1-rc1` container with pinned Page-0 `BOOT` embedded, in `SEMANTIC_TENSOR` (`TOKS = 0`) except the `VERBATIM` container `lean41.ntkf`, verified bit-exact by `python tkf.py verify` and `nagi-tkf-verifier`; opt-in `.ntkc` compact transport examples require explicit `--allow-compressed` in `python tkf.py compact verify` and `nagi-tkf-verifier --compact --allow-compressed`:

| File | Size | Nodes / Edges | Epistemic Payload (`KOBJ` / `OPDF` / `CERT`) | Contents |
|---|---:|---:|---:|---|
| [examples/openai-sac-atg.ntkf](examples/openai-sac-atg.ntkf) | `575,436 B` | `865` / `2,573` | `2` / `0` / `1` | OpenAI 12,282-line adelic tensor geometry monograph (`100.0%` coverage, `0` unresolved refs, `EROL` roles; Apache-2.0, see [THIRD-PARTY.md](THIRD-PARTY.md)) |
| [examples/nagi-npt-cqa.ntkf](examples/nagi-npt-cqa.ntkf) | `112,863 B` | `77` / `184` | `2` / `0` / `1` | NPT-CQA non-power-of-two conflict-free quantization paper (`100.0%` coverage, `EROL` roles) |
| [examples/nagi-tkf-discoveries.ntkf](examples/nagi-tkf-discoveries.ntkf) | `300,350 B` | `66` / `165` | `90` / `3` / `123` | Full Theorems A-Z compendium (`docs/NAGI-TKF-COMPENDIUM.tex` + `docs/EPISTEMIC-DISCOVERY-REPORT.md`), all 4 epistemic milestones, declarative operators, Crucial Derivative Experiment, `FINITE_HITTING_SET_CERT` proof repair, and Theorem A3 algebraic core verification |
| [examples/amdgpu-wddm-facts.ntkf](examples/amdgpu-wddm-facts.ntkf) | `982,784 B` | `996` / `1,455` | `5` / `0` / `0` | Compact `SEMANTIC_TENSOR` (`TOKS = 0`) hardware and driver epistemic memory compiled from [D-Ogi/amdgpu-wddm](https://github.com/D-Ogi/amdgpu-wddm) (`8` YAML areas, `987` facts: `818` measured, `149` confirmed, `15` hypothesis, `5` refuted; `0` truncated claims, `54` structured exact-rational benchmark quantities in `nagi-tkf/quantities/1`, `460` typed `uses`/`supports`/`supersedes`/`refutes` edges, `10,226` `RELT` propositions, `384`-concept rank-24 INT8 `FACT` manifold, generated by [tools/facts_yaml_to_ntkf.py](tools/facts_yaml_to_ntkf.py)) |
| [examples/lean41.ntkf](examples/lean41.ntkf) | `1,858,304 B` | `2,772` / `8,574` | `0` / `0` / `0` | `VERBATIM` container with `41` published Lean 4 statement files, each with a description in words, and `21` Lean files with the central definitions behind the proofs, explained field by field (`python tkf.py node examples/lean41.ntkf code:arith --text`). The `62` files are `EXACT_TEXT` artifacts (`python tkf.py export-exact examples/lean41.ntkf --out DIR` writes them back byte for byte). The container also has the graph of their declarations and one record for each of the `56` proof files. The proofs are not included, and NAGI-TKF proves none of the statements. Apache-2.0, see [THIRD-PARTY.md](THIRD-PARTY.md) |
| [examples/mistral-422b-rank1-q4-patch.ntkc](examples/mistral-422b-rank1-q4-patch.ntkc) | `2,602 B` | `5,632 x 1,536` | opt-in `NTKC-v1` (`RANS_O0`, `--allow-compressed`) | Lossless bit-exact rank-1 Q4 SVD weight patch (`layers.42.routed_expert_up_proj`, Mistral 422B local test fix): `12 B` minimal micro-boot (`NTKC1:Q4SVD`) + 12-bit Order-0 rANS (`215 B` smaller than `2,817 B` QR v40 `zlib`, `13.75x` smaller than `35,774 B` QR PNG, bit-exact SafeTensors round-trip) |

---

## For AI Agents, LLMs, and ML Systems

### 1. Dual-Profile Contract and Exact vs Spectral Retrieval

`header[10]` selects `profile`: `0 = SEMANTIC_TENSOR` (default) or `1 = VERBATIM`. In `SEMANTIC_TENSOR`, `TOKS` MUST have `count == 0` (fail-closed) and `SYMT` retains structural labels, titles, math AST symbols, `RELT` targets, and `FACT` concepts; `VERBATIM` keeps the full $k$-bit packed token stream (`TOKS`).

- **100% Exact (never approximated):** `NODE` tree, `LIDX` label map, `ECSR`/`RCSR` directed dependency graphs, `EROL` L2 edge roles, `HYPE` proof hyperedges, `MATH`/`MAST` formula ASTs, `RELT` typed propositions, `ARTS`/`COVG` provenance, and `KOBJ`/`OPDF`/`CERT` exact-rational proofs.
- **Spectral + Exact Outlier Residual (`FACT`):** models normalized node-concept incidence $X \in \mathbb{R}^{N \times C}$ via NPT-CQA Theorem 5 per-component symmetric INT8 factors plus sorted `i16` sparse outliers:
  $$\widehat{X} = (Q_U \cdot \mathrm{diag}(s_U))\,\mathrm{diag}(\sigma)\,(Q_V \cdot \mathrm{diag}(s_V))^T + \mathrm{res\_scale} \cdot S_{\text{sparse}}$$
  For GPU semantic search over $M$ documents, pre-absorb query weights into $q_{\text{eff}} = s_U \odot \sigma \odot (V^T q) \in \mathbb{R}^r$ and contract $Q_U[M \times r] \cdot q_{\text{eff}}$ directly on the 64B-aligned `int8` buffer.

Measured zero-copy and scale benchmarks (RTX 4090 / Windows 11, 0 bytes copied):
- **Zero-copy `MmapTKF` + `np.frombuffer`:** `FEAT`, `FACT.q_u`, and `EROL` pointers reside directly inside the OS `mmap` range (`offset % 64 == 0`, read-only, `0` bytes copied).
- **100-doc `.ntkp` shard (`54.3 MB`, 4 KiB page-aligned):** cold `open_doc` + `cone_zero_copy("sec:N")` takes **0.485 ms** vs **118.27 ms** full `decode_tkf()` (**244.1x speedup**), touching only `{SYMT, LIDX, ECSR, RCSR}`; warm `mmap` cone takes **6.49 us**.
- **4 concurrent processes sharing one `.ntkp`:** **362,298** aggregate graph-cone queries/sec; ~**24.3 MB** shared OS pages per worker (`USS 23.5 MB` vs `RSS 47.8 MB`).
- **1,000,000-doc x rank-32 INT8 `FACT` contraction on RTX 4090 (`30.52 MiB` VRAM, CPU FP64 verified `max_abs_err = 1.55e-4`):** `B=1` single query **0.272 ms** (`3,681` QPS); `B=256` Tensor Core GEMM **0.650 ms** (**393,676 QPS**, `393.7 B` docs/s, `885.8 GB/s`).
- **Cold-context comprehension benchmark:** [docs/COLD-CONTEXT-BENCHMARK.md](docs/COLD-CONTEXT-BENCHMARK.md) (`6/6` accurate theorem/equation/cone reconstructions strictly from binary tensors).

### 2. Non-Obvious Security Invariants for Untrusted Ingestion

1. **Lazy Verify-on-Touch still enforces zero-slack and pinned `BOOT`:** `MmapTKF` verifies the `1,200 B` header+TOC Merkle digest and pinned `BOOT` TOC digest on open, verifies both the pre-section `[prev_end, offset)` `0x00` padding and section SHA-256 on first touch, and `verify_epistemic()` checks all 20 inter-section zero pads and pinned `BOOT` bytes before replaying `KOBJ`/`OPDF`/`CERT`. Never read raw `mmap` bytes without calling `section_view(tag)`.
2. **Release views before closing `MmapTKF` / `MmapPack`:** on Windows, active `memoryview` or `np.frombuffer` handles keep the OS file mapping pinned; release views (or use context managers) before `.close()`.
3. **Canonical wire rejection:** non-minimal $k$-bit widths (`k != max(v).bit_length()`), non-zero trailing bits, non-zero 64B/4KiB alignment pad bytes, non-finite `FACT`/`FEAT` floats, any float literal inside `KOBJ`/`OPDF`/`CERT`, `TOKS.count > 0` in `SEMANTIC_TENSOR`, or `RCSR != transpose(ECSR)` are hard security errors (`TKFSecurityError`), never silently normalized.

### 3. Minimal-Token Cold-Context Query Choreography

1. `tkf.py stats <f>` or `tkf.py recon-error <f>` - inspect topology, profile, `EROL`, `KOBJ`/`OPDF`/`CERT`, and `FACT` coverage.
2. `tkf.py semantic-query <f> <concept> --top 5` - locate relevant nodes and latent related concepts without reading prose.
3. `tkf.py mmap-cone <f> <label> --max-depth 3` - extract the minimal prerequisite + proof cone touching only `{SYMT, LIDX, ECSR, RCSR}`.
4. `tkf.py node <f> <id>` and `tkf.py ast <f> <expr_id>` - inspect exact formulas and proof links only for nodes in the cone.

---

## Certified Research Program (Theorems A-Z)

All 26 certified theorems (Theorems A-T in multilinear tensor geometry, Theorems U-X in autonomous epistemic discovery, Theorem Y in combinatorial proof repair and convex-hull width minimax, and Theorem Z in exact zero-float verification of the algebraic core of Adelic Price Theorem A3) are backed by pure-stdlib, zero-float, zero-solver exact verifiers in `src/nagi_tkf/`, documented in human-readable Markdown/LaTeX, sealed inside [examples/nagi-tkf-discoveries.ntkf](examples/nagi-tkf-discoveries.ntkf), and cross-verified by the independent clean-room Rust verifier in [verifier-rs/](verifier-rs/):

- **Knowledge Algebra (L2/L3/L4):** [docs/SPEC-KNOWLEDGE-ALGEBRA.md](docs/SPEC-KNOWLEDGE-ALGEBRA.md) (`algebra.py`, `algebra_bridge.py`, `tensor_knowledge_bridge.py`) - quantifier-scope minimax duality, Farkas/MMT operations, `TensorKnowledgeStore`, and automated L4 discovery loop (`run_l4_discovery_loop`).
- **Demand-Aware Projection, Scoped Hypotheses, and Reversible Exploration:** [docs/GAIN-AND-EXPLORATION.md](docs/GAIN-AND-EXPLORATION.md) (`gain.py`, `gain_catalog.py`, `hypothesis.py`, `exploration.py`, `expl_agent.py`, `expl_algebra.py`) - dual topological Claim/Proof identities, anti-slop `KOBJ` projection with publication diff gate and detached receipt replay, cross-document claim cataloging, zero-float finite conditional hypothesis evaluation (`NTKF-HYP/1`), and bounded reversible exploration trials (`NTKF-TRIAL-LEDGER/1`) directly on native 20-section `v1-rc1` containers.
- **Multilinear Tensor Geometry, Width Minimax, and Theorem A3 Algebraic Core (Theorems A-T, Y-Z):** [docs/TENSOR-GEOMETRY-DISCOVERIES.md](docs/TENSOR-GEOMETRY-DISCOVERIES.md) (`tensor_geometry.py`, `tensor_deformations.py`, `tensor_triangle.py`, `tensor_higher.py`, `tensor_knowledge_bridge.py`, `tensor_universal.py`, `tensor_tradeoffs.py`) - Koszul flattenings, characteristic jumps, peeling determinants, triangle rigidity, order-4 reshaped Koszul, $(1,\dots,1)$-border apolarity on universal metric tensors $U_n, V_n$, exact integer Smith Normal Form, complexity frontier, pairwise-edge dichotomy, hardened convex-hull subset-width minimax (`m=2,3,4` exact + `m=6` `2-(6,3,2)` design), weighted `W_n` vertex SNF, and zero-float algebraic verification of `def:A-price`/`thm:A3`/`lem:A-convex`/`cor:A-first` (CAR exterior identity, integer Hadamard-AM-GM matrix adelic height, $p$-adic restriction monotonicity, and Crofton support-width convexity). Note that $U_n$ and $V_n$ are universal metric-reconstruction tensors, not a binary knowledge serializer (optional companion tool requiring `mpmath >= 1.2`: [tools/metric_universal.py](tools/metric_universal.py)).
- **Epistemic Discovery, Proof Repair, Theorem A3 Lemmas, and the Crucial Derivative Experiment (Theorems U-Z):** [docs/EPISTEMIC-DISCOVERY-REPORT.md](docs/EPISTEMIC-DISCOVERY-REPORT.md) (`epistemic_kernel.py`, `discovery_engine.py`, strictly isolated `hidden_eval_suite.py`, `crucial_experiment.py`) - missing-theorem synthesis, symbolic-adversary measurement optimality, two-stage ab-initio contact synthesis + de Bruijn higher-order concept invention (`op:c_e401448e`) with universal 2-jet locality soundness (rejecting non-local finite stencils such as 6-point central differences), net MDL proof compression (`939` vs `1,176`, `-20.15%` after 100% upfront overhead), blind pre-reveal optimization transfer (`B=400`: `8->14/16`, `B=1000`: `11->16/16`, `B=6000`: `16/16` at `4.02x` fewer ops), formal inexpressibility + sound algebraic extensions (`op:dual_ring_ext`, `op:border_apolarity_111`), symmetry-free `FINITE_HITTING_SET_CERT` proof repair (`m=4` exact minimum `5 < 6`, `m=6` `2-(6,3,2)` design, explicit `obl:repair_crofton_four_color_bridge`), and native Theorem A3 `POLY_EQ`/`LIMIT_EVAL` lemmas with explicit `obl:a3_prokhorov_global_existence`.
- **Conformance Suite and Clean-Room Rust Verifier:** [conformance/](conformance/) (`3` valid `.ntkf` covering omitted/embedded `BOOT`, all 13 rules and a byte-exact Lean artifact, `1` valid `.ntkp`, `40` hostile invalid vectors including tampered `BOOT` attacks, forged non-local stencil / jet-pole proofs and false `EXACT_TEXT` or proof claims about Lean, `4` bundled examples in `conformance/manifest.json`) and [verifier-rs/](verifier-rs/) (zero-dependency pure-`std` Rust verifier built strictly from [SPEC-NAGI-TKF-v1.md](SPEC-NAGI-TKF-v1.md) and [schema/nagi-tkf-v1-rc1.boot.json](schema/nagi-tkf-v1-rc1.boot.json)).
- **Unified LaTeX Monograph:** [docs/NAGI-TKF-COMPENDIUM.tex](docs/NAGI-TKF-COMPENDIUM.tex) (Theorems A-Z).

```bash
python tkf.py algebra-edges examples/openai-sac-atg.ntkf --target thm:A3
python tkf.py algebra-candidates examples/nagi-npt-cqa.ntkf --top 5
python tkf.py algebra-demo
python tkf.py tensor-geometry
python tkf.py tensor-deformations
python tkf.py tensor-triangle
python tkf.py tensor-higher
python tkf.py tensor-bridge
python tkf.py tensor-universal
python tkf.py tensor-tradeoffs
python tkf.py l4-discover
python tkf.py epistemic-experiment --base examples/nagi-tkf-discoveries.ntkf
python tkf.py gain catalog examples/openai-sac-atg.ntkf examples/nagi-npt-cqa.ntkf --limit 10
python tkf.py expl plan examples/nagi-npt-cqa.ntkf --past DDMDPDDD --horizon 12 --salt 217
python tkf.py compact verify examples/mistral-422b-rank1-q4-patch.ntkc --allow-compressed
```
