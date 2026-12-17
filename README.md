# NAGI-TKF (`v1-rc1`)

`NAGI-TKF` (Nagi Tensor-Knowledge Format) is an AI-native, zero-copy `mmap`, zero-trust binary tensor-hypergraph and proof-carrying knowledge container. It replaces human-facing prose documents (PDF, Markdown, LaTeX, HTML) with 19 uncompressed, 64-byte aligned binary sections encoding sparse graphs, exact math ASTs, typed propositions, NPT-CQA INT8 spectral manifolds, typed L2 edge roles (`EROL`), knowledge objects (`KOBJ`), declarative operators (`OPDF`), and independently verifiable step-by-step proofs (`CERT`).

- **Zero executable surface:** no scripts, macros, reflection, XML/YAML, symlinks, or host paths; pure Python stdlib reference implementation (zero third-party runtime dependencies).
- **Zero compression (1.0x):** no decompression bombs; compactness comes from omitting raw prose in the default `SEMANTIC_TENSOR` profile and exact dynamic $k$-bit packing on cold streams.
- **Verify-before-parse and Lazy Verify-on-Touch:** 80-byte Merkle-authenticated header + 19-section TOC (`1,144 B`, fitting in one 4 KiB OS page) + per-section SHA-256 + strict 64-byte zero-fill alignment; `MmapTKF` verifies only touched sections.
- **Self-extending epistemic kernel:** domain-agnostic, zero-float, zero-solver proof checker (`src/nagi_tkf/epistemic_kernel.py`) recording assumptions, acyclic `uses` DAGs, declarative `OPDF` operators, and conclusion-bound proof steps replayed from scratch on every decode.
- **Zero-copy `mmap` and `.ntkp` packs:** 64B-aligned SoA arrays map directly to `memoryview` / `np.frombuffer` / GPU SSBOs with 0 bytes copied; `.ntkp` packs documents on 4 KiB OS page boundaries for multi-process page sharing.

Quickstart:
```bash
python tkf.py verify examples/openai-sac-atg.ntkf
python tkf.py verify examples/nagi-npt-cqa.ntkf
python tkf.py verify examples/nagi-tkf-discoveries.ntkf
python tkf.py semantic-query examples/openai-sac-atg.ntkf witt --top 5
python tkf.py mmap-cone examples/openai-sac-atg.ntkf thm:A3 --max-depth 3
python -m unittest discover -s tests -v
```

License: PolyForm Noncommercial License 1.0.0 ([LICENSE.md](LICENSE.md)). Formal wire and epistemic specification: [SPEC-NAGI-TKF-v1.md](SPEC-NAGI-TKF-v1.md). Security model: [SECURITY.md](SECURITY.md).

---

## Bundled Self-Verifying Example Containers (`examples/`)

Every file in `examples/` is a native 19-section `NAGI-TKF v1-rc1` (`SEMANTIC_TENSOR`) binary verified bit-exact by `python tkf.py verify`:

| File | Size | Nodes / Edges | Epistemic Payload (`KOBJ` / `OPDF` / `CERT`) | Contents |
|---|---:|---:|---:|---|
| [examples/openai-sac-atg.ntkf](examples/openai-sac-atg.ntkf) | `572,492 B` | `865` / `2,573` | `2` / `0` / `1` | OpenAI 12,282-line adelic tensor geometry monograph (`100.0%` coverage, `0` unresolved refs, `EROL` roles; Apache-2.0, see [THIRD-PARTY.md](THIRD-PARTY.md)) |
| [examples/nagi-npt-cqa.ntkf](examples/nagi-npt-cqa.ntkf) | `109,919 B` | `77` / `184` | `2` / `0` / `1` | NPT-CQA non-power-of-two conflict-free quantization paper (`100.0%` coverage, `EROL` roles) |
| [examples/nagi-tkf-discoveries.ntkf](examples/nagi-tkf-discoveries.ntkf) | `220,894 B` | `62` / `155` | `80` / `3` / `114` | Full Theorems A-X compendium (`docs/NAGI-TKF-COMPENDIUM.tex` + `docs/EPISTEMIC-DISCOVERY-REPORT.md`), all 4 epistemic milestones, declarative operators, and Crucial Derivative Experiment proofs |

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

1. **Lazy Verify-on-Touch still enforces zero-slack:** `MmapTKF` verifies the `1,144 B` header+TOC Merkle digest on open, verifies both the pre-section `[prev_end, offset)` `0x00` padding and section SHA-256 on first touch, and `verify_epistemic()` checks all 19 inter-section zero pads before replaying `KOBJ`/`OPDF`/`CERT`. Never read raw `mmap` bytes without calling `section_view(tag)`.
2. **Release views before closing `MmapTKF` / `MmapPack`:** on Windows, active `memoryview` or `np.frombuffer` handles keep the OS file mapping pinned; release views (or use context managers) before `.close()`.
3. **Canonical wire rejection:** non-minimal $k$-bit widths (`k != max(v).bit_length()`), non-zero trailing bits, non-zero 64B/4KiB alignment pad bytes, non-finite `FACT`/`FEAT` floats, any float literal inside `KOBJ`/`OPDF`/`CERT`, `TOKS.count > 0` in `SEMANTIC_TENSOR`, or `RCSR != transpose(ECSR)` are hard security errors (`TKFSecurityError`), never silently normalized.

### 3. Minimal-Token Cold-Context Query Choreography

1. `tkf.py stats <f>` or `tkf.py recon-error <f>` - inspect topology, profile, `EROL`, `KOBJ`/`OPDF`/`CERT`, and `FACT` coverage.
2. `tkf.py semantic-query <f> <concept> --top 5` - locate relevant nodes and latent related concepts without reading prose.
3. `tkf.py mmap-cone <f> <label> --max-depth 3` - extract the minimal prerequisite + proof cone touching only `{SYMT, LIDX, ECSR, RCSR}`.
4. `tkf.py node <f> <id>` and `tkf.py ast <f> <expr_id>` - inspect exact formulas and proof links only for nodes in the cone.

---

## Certified Research Program (Theorems A-X)

All 24 certified theorems (Theorems A-T in multilinear tensor geometry and Theorems U-X in autonomous epistemic discovery) are backed by pure-stdlib, zero-float, zero-solver exact verifiers in `src/nagi_tkf/`, documented in human-readable Markdown/LaTeX, and sealed inside [examples/nagi-tkf-discoveries.ntkf](examples/nagi-tkf-discoveries.ntkf):

- **Knowledge Algebra (L2/L3/L4):** [docs/SPEC-KNOWLEDGE-ALGEBRA.md](docs/SPEC-KNOWLEDGE-ALGEBRA.md) (`algebra.py`, `algebra_bridge.py`, `tensor_knowledge_bridge.py`) - quantifier-scope minimax duality, Farkas/MMT operations, `TensorKnowledgeStore`, and automated L4 discovery loop (`run_l4_discovery_loop`).
- **Multilinear Tensor Geometry (Theorems A-T):** [docs/TENSOR-GEOMETRY-DISCOVERIES.md](docs/TENSOR-GEOMETRY-DISCOVERIES.md) (`tensor_geometry.py`, `tensor_deformations.py`, `tensor_triangle.py`, `tensor_higher.py`, `tensor_knowledge_bridge.py`, `tensor_universal.py`, `tensor_tradeoffs.py`) - Koszul flattenings, characteristic jumps, peeling determinants, triangle rigidity, order-4 reshaped Koszul, $(1,\dots,1)$-border apolarity on universal metric tensors $U_n, V_n$, exact integer Smith Normal Form, complexity frontier, and pairwise-edge dichotomy. Note that $U_n$ and $V_n$ are universal metric-reconstruction tensors, not a binary knowledge serializer (optional companion tool requiring `mpmath >= 1.2`: [tools/metric_universal.py](tools/metric_universal.py)).
- **Epistemic Discovery and the Crucial Derivative Experiment (Theorems U-X):** [docs/EPISTEMIC-DISCOVERY-REPORT.md](docs/EPISTEMIC-DISCOVERY-REPORT.md) (`epistemic_kernel.py`, `discovery_engine.py`, strictly isolated `hidden_eval_suite.py`, `crucial_experiment.py`) - missing-theorem synthesis, symbolic-adversary measurement optimality, de Bruijn higher-order concept invention (`op:c_e401448e`) with net MDL proof compression (`939` vs `1,176`, `-20.15%` after 100% upfront overhead), blind pre-reveal optimization transfer (`B=400`: `8->14/16`, `B=1000`: `11->16/16`, `B=6000`: `16/16` at `4.02x` fewer ops), and formal inexpressibility + sound algebraic extensions (`op:dual_ring_ext`, `op:border_apolarity_111`).
- **Unified LaTeX Monograph:** [docs/NAGI-TKF-COMPENDIUM.tex](docs/NAGI-TKF-COMPENDIUM.tex) (Theorems A-X).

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
```
