# NAGI-TKF v1-rc1 - Nagi Tensor-Knowledge Format (Binary, Security, and Epistemic Kernel Specification)

Status: `v1-rc1` (`magic = b"NAGITKF\x01"`, `minor_version = 1`, 19 canonical 64-byte aligned zero-copy sections + `.ntkp` 4 KiB page-aligned multi-document pack container)
Purpose: A strictly AI-native, zero-copy `mmap`, zero-trust binary tensor-hypergraph and proof-carrying knowledge container. Designed to encode complete scientific monographs, proof graphs, AST-compiled formulas, typed propositions, NPT-CQA quantized low-rank semantic manifolds, typed L2 edge roles, declarative operator definitions, and independently verifiable step-by-step proofs into uncompressed, 64-byte cache-line/SIMD-aligned binary sections queryable directly by agents and GPUs.

---

## 1. Threat Model and Non-Negotiable Security Properties

Conventional document and interchange formats fail security audits via five vulnerability classes: active code/macro execution (PDF JS, Office macros, pickle, YAML tags), unbounded parser recursion or entity expansion (XML DTD/XXE, deeply nested JSON/S-expr), decompression bombs (ZIP/gzip/FlateDecode), polyglot/trailing-byte/padding smuggling, and Unicode/terminal spoofing (Trojan Source bidi overrides, ANSI control escapes).

`NAGI-TKF v1-rc1` eliminates all five classes by construction:

1. **Zero Executable Surface:** No scripts, macros, VM bytecode, reflection, `pickle`, `eval`, XML, YAML, external URIs, symlinks, or host filesystem paths. Artifact names are restricted to `^[A-Za-z0-9._-]{1,128}$` with `..` forbidden. Readers MUST reject symlinks and non-regular files (`O_NOFOLLOW` + `fstat`) and cap reads to `MAX_FILE_BYTES` before allocation.
2. **Zero Compression (1.0x Expansion Ratio):** Every section is stored uncompressed (`section.flags == 0`). Decompression bombs are impossible. Compactness comes from two explicit profiles (`SEMANTIC_TENSOR` default omits the raw prose word stream `TOKS`, replacing prose with `RELT` + INT8 `FACT` spectral manifolds + sparse outliers) and exact dynamic $k$-bit fixed-width packing on cold/bit-packed streams (`TOKS`, `MAST`, `RELT`).
3. **Verify-Before-Parse Cryptography and Lazy Verify-on-Touch (`MmapTKF`):**
   - The 80-byte fixed header commits `root_merkle_sha256 = SHA-256(header[0:48] || toc_bytes)`.
   - Every TOC entry commits `section.sha256 = SHA-256(section_payload)`.
   - Full decode (`decode_tkf`) validates file size, header bounds, `root_merkle_sha256`, 64-byte alignment + zero-fill padding, and every section `sha256` BEFORE decoding any payload bytes, and replays `epistemic_kernel.verify_knowledge_base()` from scratch on `KOBJ`/`OPDF`/`CERT`.
   - Zero-copy `MmapTKF` verifies the 80-byte header + 19-entry TOC (`1,144 B`, fitting inside 1 OS 4 KiB page) on open, and verifies each section's pre-section zero-fill padding + `SHA-256` on first touch (**Lazy Verify-on-Touch**). `verify_epistemic()` enforces zero-fill padding across all 19 inter-section gaps before replaying `KOBJ`/`OPDF`/`CERT`.
4. **64-Byte Alignment and Zero-Fill Padding Invariant (Zero Slack / Zero Polyglot):**
   - Every TOC section offset MUST satisfy `offset == align_up(prev_end, 64)` (`prev_end = header_and_toc_bytes` for section 0).
   - Every padding byte in `[prev_end, offset)` AND every internal 64-byte alignment pad inside `SYMT`, `LIDX`, `ECSR`, `RCSR`, `SMTX`, `FACT`, `FEAT`, `EROL`, `KOBJ`, `OPDF`, and `CERT` MUST be `0x00` (verified fail-closed).
   - The final section MUST end at `offset + byte_len == total_file_bytes == actual_os_file_size` (zero trailing bytes).
   - Every bit-packed stream (`pack_kbit` / `unpack_kbit`) enforces:
     - `0 <= k <= 32`, exact payload byte length `(count * k + 7) // 8`;
     - Canonical minimal bit-width (`k == 0` iff `count == 0` or `max(values) == 0`, else `k == max(values).bit_length()`);
     - Unused trailing bits in the final byte MUST be `0` (zero bit-level smuggling).
   - All reserved fields and undefined flag bits MUST be `0`.
5. **Hard Pre-Allocation Bounds and Iterative-Only Decoding:**
   - Every count and byte length is checked against hard compile-time caps BEFORE allocating.
   - All binary decoders, validators, and AST compilers are strictly iterative (zero recursion, linear-time $O(n)$ scanning -> zero ReDoS).
   - Limits: `MAX_FILE_BYTES = 16 MiB` (`.ntkf`), `MAX_PACK_BYTES = 2 GiB` (`.ntkp`), `MAX_SECTIONS = 24`, `MAX_ARTIFACTS = 64`, `MAX_STRINGS = 262_144`, `MAX_STRING_BYTES = 131_072`, `MAX_SYMT_POOL_BYTES = 8 MiB`, `MAX_NODES = 65_536`, `MAX_TOKENS = 1_048_576`, `MAX_MATH_EXPRS = 131_072`, `MAX_AST_NODES = 1_048_576`, `MAX_AST_DEPTH = 64`, `MAX_EDGES = 524_288`, `MAX_HYPEREDGES = 65_536`, `MAX_HYPEREDGE_MEMBERS = 524_288`, `MAX_SMTX_NNZ = 1_048_576`, `MAX_RELATIONS = 262_144`, `MAX_FACT_CONCEPTS = 4_096`, `MAX_FACT_RANK = 64`, `MAX_FACT_RESIDUAL = 131_072`, `MAX_KOBJS = 512`, `MAX_OPDFS = 128`, `MAX_CERTS = 4_096`, `MAX_EPISTEMIC_BLOB_BYTES = 4 MiB`.
6. **Canonicality, Structural Acyclicity, Zero-Float Proof Discipline, and Text Hygiene:**
   - `SYMT` entries MUST be valid UTF-8, strictly ascending in raw UTF-8 byte order (forcing uniqueness), with zero C0 controls (`U+0000..U+001F`), zero C1/DEL controls (`U+007F..U+009F`), and zero Unicode bidi override controls (`U+061C`, `U+200E`, `U+200F`, `U+202A..U+202E`, `U+2066..U+2069`).
   - All `float32` values in `FEAT` and `FACT` MUST be finite (`isfinite(x)` - no `NaN`, no `+/-Inf`).
   - `KOBJ`, `OPDF`, and `CERT` payloads MUST be strictly float-free canonical JSON (IEEE-754 floats, decimal literals, `NaN`, `Infinity`, and `bool` in integer slots are rejected fail-closed).
   - `NODE.parent_id` MUST form an acyclic forest; `MAST` MUST form single-root preorder trees (`depth <= 64`); `RCSR` MUST equal the exact canonical transpose of `ECSR`; `LIDX` MUST equal the exact sorted `(label_sym_id, node_id)` map of all labeled `NODE`s; `KOBJ` uses-DAG CSR targets MUST satisfy `target < row_index` (topological acyclicity on wire).

---

## 2. Binary Layout (Little-Endian)

### 2.1 Fixed Header (80 bytes)

| Offset | Size | Type | Field | Invariant |
|---:|---:|---|---|---|
| 0 | 8 | `char[8]` | `magic` | Exact `b"NAGITKF\x01"` |
| 8 | 2 | `u16` | `minor_version` | `1` (`v1-rc1`) |
| 10 | 1 | `u8` | `profile` | `0 = SEMANTIC_TENSOR` (default), `1 = VERBATIM` |
| 11 | 1 | `u8` | `flags` | `0` |
| 12 | 2 | `u16` | `section_count` | `19` (canonical `v1-rc1`) |
| 14 | 2 | `u16` | `reserved0` | `0` |
| 16 | 8 | `u64` | `total_file_bytes` | `== len(file)` and `<= MAX_FILE_BYTES` |
| 24 | 4 | `u32` | `header_and_toc_bytes` | `== 80 + section_count * 56` (`1,144`) |
| 28 | 4 | `u32` | `reserved1` | `0` |
| 32 | 16 | `u8[16]` | `reserved2` | all `0x00` |
| 48 | 32 | `u8[32]` | `root_merkle_sha256` | `SHA-256(header[0:48] || toc_bytes)` |

### 2.2 Section TOC (`19 * 56 = 1,064` bytes)

Canonical fixed order:
1-15: `ARTS`, `SYMT`, `LIDX`, `NODE`, `TOKS`, `MATH`, `MAST`, `ECSR`, `RCSR`, `HYPE`, `SMTX`, `RELT`, `FACT`, `FEAT`, `COVG`
16-19: `EROL`, `KOBJ`, `OPDF`, `CERT`

Each entry: `(tag: char[4], flags: u32 = 0, offset: u64 [64B aligned], byte_len: u64, sha256: u8[32])`.

### 2.3 Canonical Sections (19 Zero-Copy, Bit-Packed, and Epistemic Tables)

**Hot Zero-Copy 64B-Aligned Columnar SoA Sections** (each starts with a 64-byte zero-padded header; every array starts on a 64-byte boundary for zero-copy `memoryview`, `np.frombuffer`, and GPU SSBO ingestion):

1. **`SYMT`**: `[u32 count, u32 pool_len, u8[56]=0]`, `u32[count+1] offsets`, pad64, `u8[pool_len] utf8_pool`. Enables $O(\log S)$ binary search directly over `mmap`.
2. **`LIDX`**: `[u32 count, u8[60]=0]`, `u32[count] label_sym_id` (strictly ascending), pad64, `u32[count] node_id`. Enables $O(\log L)$ label jump without touching `NODE`.
3. **`ECSR`**: `[u32 num_nodes, u32 nnz, u8[56]=0]`, `u32[num_nodes+1] indptr`, pad64, `u32[nnz] dst`, pad64, `u8[nnz] etype`, pad64, `u16[nnz] weight`. Forward directed CSR dependency graph (`weight >= 1`).
4. **`RCSR`**: Identical layout to `ECSR` storing `(indptr, src, etype, weight)` - the exact canonical transpose of `ECSR`. Enables zero-copy `rdeps` and bidirectional proof-cone traversal touching only `{SYMT, LIDX, ECSR, RCSR}`.
5. **`SMTX`**: `[u32 num_nodes, u32 num_syms, u32 nnz, u8 sym_w(2|4), u8 freq_w(2|4), u8[50]=0]`, `u32[num_nodes+1] indptr`, pad64, `u16|u32[nnz] sym_id`, pad64, `u16|u32[nnz] freq`. Independent canonical minimal native widths (`sym_w = 2` iff `max(sym_id, default=0) <= 0xFFFF`; `freq_w = 2` iff `max(freq, default=0) <= 0xFFFF`).
6. **`FACT`** (Low-Rank Spectral Tensor Manifold + Sparse Outlier Residual):
   - 64-byte header: `[u32 num_nodes, u32 num_concepts, u32 rank, u32 num_res, f32 res_scale, f32 energy_retained_pct, f32 frob_rel_err, u8[36]=0]`.
   - 64B-aligned SoA arrays: `u32[C] concept_sym_ids` (strictly ascending), `f32[r] sigma`, `f32[r] s_u`, `f32[r] s_v`, `i8[N * r] q_u`, `i8[C * r] q_v`, `u32[R] res_node`, `u32[R] res_concept`, `i16[R] res_q16`.
   - Reconstruction model (NPT-CQA Theorem 5 symmetric INT8 quantization + exact sparse outlier residual):
     $$\widehat{X} = (Q_U \cdot \mathrm{diag}(s_U))\,\mathrm{diag}(\sigma)\,(Q_V \cdot \mathrm{diag}(s_V))^T + \mathrm{res\_scale} \cdot S_{\text{sparse}}$$
7. **`FEAT`**: `[u32 num_nodes, u32 dims(12), u8[56]=0]`, `f32[num_nodes * 12]`. Dense finite structural and spectral node features.

**Structured Metadata and Dynamic $k$-Bit Packed Sections:**

8. **`ARTS`** (`u32 count` + `count * 52B`): source artifact SHA-256 provenance records.
9. **`NODE`** (`u32 count` + `count * 32B`): structural AST tree nodes (`node_id`, `depth`, `tok_offset`, `math_offset` derived deterministically).
10. **`TOKS`** (`u32 count, u8 k_bits, u8[3]=0` + `pack_kbit(vals, k_bits)`):
    - In `PROFILE_SEMANTIC_TENSOR` (`profile == 0`): `count` MUST be `0` (`k_bits == 0`, 8 bytes total).
    - In `PROFILE_VERBATIM` (`profile == 1`): `val = (eid << 1) | 1` for math ref, `(sym_id << 1)` for symbol ref, packed at exact minimal `k_bits`.
11. **`MATH`** (`u32 n_math, u32 n_labels, u8 row_mode(0|1), u8[3]=0` + rows + sparse labels): compiled math expression index.
12. **`MAST`** (`u32 n_mast, u8 k_op, u8 k_pr, u8 k_sym, u8 res=0` + `pack_kbit(opcode, k_op)` + `pack_kbit(parent_rel_enc, k_pr)` + `pack_kbit(sym_enc, k_sym)`): exact math ASTs (`parent_rel_enc = 0` for root else `parent_rel + 1`; `sym_enc = 0` for NONE else `sym_id + 1`).
13. **`HYPE`**: higher-order n-ary proof and concept hyperedges; unique `(member, role)` per hyperedge.
14. **`RELT`** (Typed Semantic Propositions): `[u32 count, u8 k_h, u8 k_r, u8 k_t, u8 k_s, u8 k_w, u8[3]=0]` + 5 dynamic $k$-bit streams for strictly sorted deduplicated `(head_node, rel_type, tail_id, scope_node, weight)` tuples (`PROVES`, `DEFINES`, `BOUNDS`, `USES`, `CITES`, `CONTAINS_TERM`, `EQUALS_EXPR`, `RELATED_CONCEPT`, `weight >= 1`).
15. **`COVG`**: per-artifact byte/non-whitespace coverage and unresolved reference counts.

**Native 64B-Aligned Epistemic Sections (L2 Roles, Knowledge Objects, Declarative Operators, Proof Certificates):**

16. **`EROL`** (L2 Edge Role Table):
    - 64-byte header `<II56s`: `(edge_count, reserved=0, zero_pad_56)`.
    - Payload: `u8[edge_count]` parallel to `ECSR`.
    - Invariants: `edge_count == len(edges.dst)`, every role byte in `0..6` (`0=CONTEXTUAL_REF`, `1=SUMMARY_MENTION`, `2=DEFINITION_USE`, `3=PREMISE_SETUP`, `4=LOGICAL_PREMISE`, `5=PROOF_STEP`, `6=PROOF_OF_TARGET`).
17. **`KOBJ`** (Epistemic Knowledge Object Directory):
    - 64-byte header `<IIII48s`: `(kobj_count, uses_edge_count, blob_bytes, reserved=0, zero_pad_48)`.
    - Row table (`kobj_count * 80` bytes), zero-padded to 64B: per row `<BBHI32s32sII`: `kind_id: u8` (`0=AXIOM`, `1=DEFINITION`, `2=OPERATOR_DEF`, `3=LEMMA`, `4=THEOREM`, `5=SOLUTION`, `6=MEASUREMENT_DESIGN`, `7=IMPOSSIBILITY`, `8=OBLIGATION`), `has_opdef: u8` (`0|1`), `step_count: u16`, `mdl_cost: u32`, `structural_sha256: 32B`, `record_sha256: 32B`, `blob_offset: u32`, `blob_len: u32`.
    - Uses-DAG CSR (`u32[kobj_count + 1]` + `u32[uses_edge_count]`, bounded by `uses_edge_count <= kobj_count^2`), zero-padded to 64B: every target index MUST satisfy `target < row_index`.
    - Payload blobs: canonical float-free UTF-8 JSON with exact required key set `{"record_id", "kind", "title", "assumptions", "uses", "statement", "metadata"}` (no smuggled `steps` or `operator_def` keys).
18. **`OPDF`** (Declarative Operator Definition Table):
    - 64-byte header `<III52s`: `(opdf_count, blob_bytes, reserved=0, zero_pad_52)`.
    - Row table (`opdf_count * 48` bytes), zero-padded to 64B: per row `<BBHI32sII`: `op_kind_id: u8` (`0=MACRO_SCHEMA`, `1=ALGEBRA_EXTENSION`), `arity: u8` (`1..8`), `mdl_cost: u16`, `owner_kobj_idx: u32` (strictly increasing, matching `KOBJ.has_opdef == 1`), `structural_sha256: 32B`, `blob_offset: u32`, `blob_len: u32`.
    - Payload blobs: canonical float-free UTF-8 JSON `OperatorDef` AST or algebraic extension spec.
19. **`CERT`** (Independent Proof and Witness Certificate Table):
    - 64-byte header `<III52s`: `(cert_count, blob_bytes, reserved=0, zero_pad_52)`.
    - Row table (`cert_count * 48` bytes), zero-padded to 64B: per row `<BBHI32sII`: `rule_id: u8` (`0..11` matching `STEP_RULE_LIST`), `reserved: u8 = 0`, `step_index: u16` (contiguous `0..step_count-1` per owner), `owner_kobj_idx: u32` (non-decreasing), `cert_sha256: 32B` (`SHA-256` of raw step blob), `blob_offset: u32`, `blob_len: u32`.
    - Payload blobs: canonical float-free UTF-8 JSON witness payloads.

---

## 3. Domain-Agnostic Epistemic Proof Kernel (`src/nagi_tkf/epistemic_kernel.py`)

Every `decode_tkf()` or `MmapTKF.verify_epistemic()` call reconstructs the full `KnowledgeRecord` DAG from `KOBJ`/`OPDF`/`CERT` and replays `epistemic_kernel.verify_knowledge_base()` from scratch:

1. **Zero-float exact arithmetic:** multivariate sparse polynomials $\mathbb{Q}[x_1, \dots, x_k]$ and rational functions $\mathbb{Q}(x_1, \dots, x_k)$ backed strictly by `fractions.Fraction`, rejecting IEEE-754 floats, decimal strings, `bool`, and integers exceeding `MAX_RATIONAL_BITS = 4096`.
2. **Exact algebraic limit evaluator (zero calculus rules):** evaluates $\lim_{v \to t} N/D$ purely by shifted-variable valuation $v = t + u$, exact factor cancellation of $u^a$, and exact evaluation at $u = 0$.
3. **Hygienic declarative `OPDEF` expansion:** capture-avoiding macro substitution with bounded fuel (`MAX_OP_EXPAND_FUEL = 64`), plus sound algebraic extensions (`DUAL_RING_Q_EPS2`, `TENSOR_BORDER_APOLARITY`) requiring verified soundness proofs before admission.
4. **Strict provenance and conclusion binding:** every `op:` call MUST trace to a transitive `uses` ancestor; every `LEMMA`, `THEOREM`, `SOLUTION`, `MEASUREMENT_DESIGN`, and `IMPOSSIBILITY` record MUST establish its claimed `statement` through verified `steps` (preventing dummy-step forgery).
5. **Zero-calculus independent extremum verification:** `LOCAL_EXTREMUM_CERT` verifies $f(x^* + h) - f(x^*) = \pm h^{2k} Q(h)$ ($k \ge 1$, exact rational $Q(0) > 0$) and domain constraints with `op_defs={}`; `GLOBAL_SOS_CERT` verifies exact Sum-of-Squares decompositions.

---

## 4. Multi-Document Pack Container (`.ntkp`)

For multi-document corpora, `.ntkp` packs immutable `.ntkf` documents at **4096-byte OS page alignment** for zero-copy `mmap` sharing across concurrent OS processes (`MmapPack`).

- **Header (80 bytes):** `magic = b"NAGITKP\x01"`, `minor = 1`, `flags = 0`, `doc_count: u32`, `total_bytes: u64`, `catalog_offset: u64 (80)`, `catalog_bytes: u64 (doc_count * 64)`, `reserved: u8[8] = 0`, `catalog_merkle_sha256 = SHA-256(header[0:48] || catalog_bytes)`.
- **Catalog (`doc_count * 64B`):** `(doc_id: u64, offset_4k: u64, byte_len: u64, doc_merkle_sha256: u8[32], reserved: u8[8] = 0)`.
- **Page Alignment and Zero-Fill:** Every `offset_4k == align_up(prev_end, 4096)`; inter-document padding bytes MUST be `0x00` (verified lazily on `open_doc(doc_id)`). `open_doc(doc_id)` verifies the document's `root_merkle_sha256 == catalog[doc_id].doc_merkle_sha256` and returns a zero-copy `MmapTKF` backed by the pack's single OS mapping.
