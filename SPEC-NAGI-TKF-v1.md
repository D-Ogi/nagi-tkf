# NAGI-TKF v1-rc1 - Nagi Tensor-Knowledge Format (Complete Bit-Exact Binary, Security, and Epistemic Kernel Specification)

Status: `v1-rc1` (`magic = b"NAGITKF\x01"`, `minor_version = 1`, 20 canonical 64-byte aligned sections `BOOT..CERT` + `.ntkp` 4 KiB page-aligned multi-document pack container)
Purpose: A self-contained, bit-exact wire and verification specification for a zero-copy `mmap`, zero-trust binary tensor-hypergraph and proof-carrying knowledge container. A clean-room verifier in any programming language MUST be implementable strictly from this document, the frozen Page-0 `BOOT` descriptor (`schema/nagi-tkf-v1-rc1.boot.json`), and the frozen conformance vectors in `conformance/`, without inspecting any reference implementation.

All multi-byte integers and IEEE-754 `f32` values are **little-endian**. All section offsets and internal alignment boundaries use `align_up(n, A) = (n + A - 1) & ~(A - 1)`. Every check in this specification is **fail-closed**: any violation MUST cause immediate rejection.

---

## 1. Threat Model, Hard Limits, and Core Invariants

1. **Zero Executable Surface:** No scripts, macros, bytecode, reflection, external URIs, symlinks, or filesystem paths. Readers opening files by path MUST reject symlinks and non-regular files (`O_NOFOLLOW` + `fstat`) and enforce `MAX_FILE_BYTES` before reading.
2. **Zero Compression (1.0x Expansion):** Every section is stored uncompressed (`section.flags == 0`). Compactness uses two explicit profiles (`0 = SEMANTIC_TENSOR` default with 0-byte `TOKS`; `1 = VERBATIM` with exact dynamic $k$-bit `TOKS`) and canonical $k$-bit packing on `TOKS`, `MAST`, and `RELT`.
3. **Verify-Before-Parse Cryptography:**
   - The 80-byte fixed header commits `root_merkle_sha256 = SHA-256(header[0..48] || toc_bytes[0..1120])`.
   - Every TOC entry commits `section.sha256 = SHA-256(section_payload)`.
   - Full verifiers MUST validate file size, header fields, `root_merkle_sha256`, 64-byte TOC alignment, all inter-section zero-fill padding bytes, every section `SHA-256`, and the 0-entropy pinned `BOOT` payload BEFORE decoding section payloads.
4. **Zero-Slack Alignment and Zero-Fill Padding:**
   - Section `0` (`BOOT`) starts at `align_up(header_and_toc_bytes, 64) = align_up(1200, 64) = 1216`.
   - When `BOOT` is embedded (`2,877` bytes, `embed_boot=True`), bytes `[0..4096)` (Header `80 B` + TOC `1,120 B` + `16 B` zero pad + `BOOT` `2,877 B` + `3 B` zero pad) fit entirely inside OS Page 0, and section `1` (`ARTS`) starts at offset `4096`. When `BOOT` is omitted (`0` bytes, default for dense `.ntkp` shards), `ARTS` starts at offset `1216`.
   - Section `i > 0` starts at `align_up(prev_offset + prev_byte_len, 64)`.
   - Every inter-section padding byte in `[prev_end, offset)` and every internal 64-byte padding byte MUST equal `0x00`.
   - The final section (`CERT`) MUST end at `offset + byte_len == total_file_bytes == actual_file_size` (zero trailing bytes).
   - Every reserved field and undefined flag bit MUST equal `0`.
5. **Iterative-Only Decoding and Pre-Allocation Caps:**
   - Decoders and validators MUST check all counts and lengths against hard caps BEFORE allocating, and MUST NOT use unbounded recursion.

### 1.1 Hard Security Caps

| Constant | Value | Applies To |
|---|---:|---|
| `MAX_FILE_BYTES` | `16,777,216` (`16 MiB`) | Single `.ntkf` file |
| `MAX_PACK_BYTES` | `2,147,483,648` (`2 GiB`) | Single `.ntkp` pack |
| `MAX_PACK_DOCS` | `1,048,576` | `.ntkp` document count |
| `MAX_SECTIONS` | `24` | TOC section cap (exact `20` in `v1-rc1`) |
| `CANONICAL_BOOT_MAX_BYTES` | `2,880` | OS Page-0 fit ceiling (`1216 + len(BOOT) <= 4096`; exact `2,877` when embedded) |
| `MAX_ARTIFACTS` | `64` | `ARTS` and `COVG` rows |
| `MAX_STRINGS` | `262,144` | `SYMT` symbol count |
| `MAX_STRING_BYTES` | `131,072` (`128 KiB`) | Single `SYMT` UTF-8 byte length |
| `MAX_SYMT_POOL_BYTES` | `8,388,608` (`8 MiB`) | Total `SYMT` UTF-8 pool bytes |
| `MAX_NODES` | `65,536` | `NODE` and `LIDX` row cap |
| `MAX_TOKENS` | `1,048,576` | `TOKS` count |
| `MAX_MATH_EXPRS` | `131,072` | `MATH` expression count |
| `MAX_MAST_NODES` | `1,048,576` | `MAST` AST node count |
| `MAX_MAST_DEPTH` | `64` | Binary `MAST` tree depth |
| `MAX_EDGES` | `524,288` | `ECSR` / `RCSR` / `EROL` edges |
| `MAX_HYPEREDGES` | `65,536` | `HYPE` hyperedge count |
| `MAX_HYPEREDGE_MEMBERS` | `524,288` | `HYPE` member entries |
| `MAX_SMTX_NNZ` | `1,048,576` | `SMTX` nonzeros |
| `MAX_RELATIONS` | `262,144` | `RELT` tuples |
| `MAX_FACT_CONCEPTS` | `4,096` | `FACT` concepts |
| `MAX_FACT_RANK` | `64` | `FACT` rank |
| `MAX_FACT_RESIDUAL` | `131,072` | `FACT` sparse residual entries |
| `MAX_KOBJS` | `512` | `KOBJ` knowledge records (`MAX_KB_OBJECTS`) |
| `MAX_OPDFS` | `128` | `OPDF` operator definitions |
| `MAX_CERTS` | `4,096` | `CERT` proof step rows |
| `MAX_EPISTEMIC_BLOB_BYTES` | `4,194,304` (`4 MiB`) | Per-section blob pool (`KOBJ`, `OPDF`, `CERT`) |
| `MAX_JSON_DEPTH` | `48` | Nesting depth in canonical JSON blobs |
| `MAX_EXPR_AST_DEPTH` | `32` | Epistemic `Expr` AST nesting depth |
| `MAX_EXPR_AST_NODES` | `2,048` | Epistemic `Expr` AST node count |
| `MAX_POLY_VARS` | `16` | Distinct variables in one `Poly` |
| `MAX_POLY_DEGREE` | `32` | Total monomial degree and `abs(pow.exp)` |
| `MAX_POLY_TERMS` | `1,024` | Nonzero terms in one `Poly` |
| `MAX_RATIONAL_BITS` | `4,096` | Exact rational numerator/denominator bit length |
| `MAX_RATIONAL_STR_LEN` | `256` | Exact rational string length |
| `MAX_PROOF_STEPS` | `256` | Steps per `KnowledgeRecord` |
| `MAX_OP_EXPAND_FUEL` | `64` | Operator / `subst` evaluation fuel |
| `MAX_NAME_LEN` | `96` | Identifier max length (`_IDENT_RE`) |
| `MAX_STENCIL_POINTS` | `16` | `stencil_offsets` count in `INEXPRESSIBILITY_CERT` |
| `MAX_TEXT_LEN` | `4,096` | Assumption string length |
| `MAX_CERT_PRIME` | `10,000,000` | Odd prime cap in `SYMMETRIC_MULTISET_LB` |
| `MAX_CONJUNCTION_CLAUSES` | `16` | Clauses in a `CONJUNCTION` predicate |
| `MAX_LINEAR_DIM` | `8` | Dimension `d` in `LINEAR_ADVERSARY_LB` |
| `MAX_KERNEL_TENSOR_ORDER` | `6` | Sparse tensor order in kernel tensor rules |
| `MAX_KERNEL_TENSOR_DIM` | `16` | Per-mode dimension in kernel tensor rules |
| `MAX_KERNEL_TENSOR_ELEMS` | `512` | Product of shape dims in kernel tensor rules |
| `MAX_KERNEL_TENSOR_NNZ` | `256` | Sparse entries in kernel tensor rules |
| `MAX_KERNEL_BORDER_DEGREE` | `6` | `error_degree` in kernel border-CP witnesses |
| `MAX_KERNEL_BORDER_RANK` | `32` | Term count in kernel border-CP witnesses |
| `MAX_KERNEL_KOSZUL_DIM` | `128` | Max rows or cols in kernel Koszul flattening |
| `MAX_KERNEL_OMEGA_SUPPORT` | `512` | Candidate support `|Omega|` in kernel border apolarity |
| `MAX_HITTING_SET_UNIVERSE` | `64` | Universe size `U` in `FINITE_HITTING_SET_CERT` |
| `MAX_HITTING_SET_CLAUSES` | `4,096` | Clause count in `FINITE_HITTING_SET_CERT` |
| `MAX_REFUTATION_NODES` | `16,384` | Refutation tree node cap in `FINITE_HITTING_SET_CERT` |

---

## 2. Canonical Enumerations and Bitmasks

Sentinels: `NONE_U32 = 0xFFFFFFFF`, `NONE_U16 = 0xFFFF`, `TOKEN_MATH_BIT = 0x80000000`, `FEAT_DIMS = 12`.

- **`PROFILE`** (`u8`): `0 = SEMANTIC_TENSOR`, `1 = VERBATIM`.
- **`ART_ROLE`** (`u8`): `0 = PRIMARY_TEX`, `1 = COMPANION_DOC`, `2 = PROVENANCE_BINARY`, `3 = LEAN_SCOPE_DOC` (a Lean source file, or a document about the scope of a Lean formalization).
- **`ART_FLAGS`** (`u8`): `0x01 = EXACT_TEXT` (section 4.4). All other bits MUST be `0`.
- **`NODE_KIND`** (`u8`): `0 = ROOT`, `1 = PART`, `2 = SECTION`, `3 = SUBSECTION`, `4 = PARAGRAPH`, `5 = ABSTRACT`, `6 = DEFINITION`, `7 = LEMMA`, `8 = PROPOSITION`, `9 = THEOREM`, `10 = COROLLARY`, `11 = PROOF`, `12 = EXAMPLE`, `13 = REMARK`, `14 = EQUATION`, `15 = FIGURE_GRAPH`, `16 = CITATION`, `17 = ARTIFACT_DOC`, `18 = PREAMBLE_MACRO`, `19 = PROSE_CLAIM`.
- **`NODE_FLAGS`** (`u8`): `0x01 = HAS_LABEL`, `0x02 = HAS_MATH_AST`, `0x08 = PROVED`. Allowed mask is `0x0B` (`0x01 | 0x02 | 0x08`); all other bits (including `0x04`) MUST be `0`.
- **`MATH_MODE`** (`u8`): `0 = INLINE`, `1 = DISPLAY`, `2 = EQUATION_ENV`, `3 = ALIGN_ENV`, `4 = TIKZ_GEOM`.
- **`MAST_OP`** (`u8`): `0 = SEQ`, `1 = IDENT`, `2 = NUMBER`, `3 = OP_BIN`, `4 = OP_UNARY`, `5 = REL`, `6 = SUP`, `7 = SUB`, `8 = FRAC`, `9 = BIG_OP`, `10 = FUNC_CALL`, `11 = DELIM_GROUP`, `12 = SET_TUPLE`, `13 = MATRIX_CASES`, `14 = QUANTIFIER`, `15 = ACCENT_DECOR`, `16 = TEXT_ANNOT`, `17 = CMD_SYM`, `18 = TIKZ_PRIM`.
- **`EDGE_TYPE`** (`u8`): `0 = CONTAINS`, `1 = PROVES`, `2 = REF_DEP`, `3 = CITES`, `4 = DEFINES_SYM`, `5 = SEQ_NEXT`, `6 = COMPANION_DOC`.
- **`HE_KIND`** (`u8`): `0 = PROOF_BUNDLE`, `1 = SECTION_CLUSTER`, `2 = CONCEPT_HUB`.
- **`HE_ROLE`** (`u8`): `0 = CLAIM`, `1 = PROOF`, `2 = DEPENDS_ON`, `3 = CITES`, `4 = MEMBER`.
- **`REL_TYPE`** (`u8`): `0 = PROVES`, `1 = DEFINES`, `2 = BOUNDS`, `3 = USES`, `4 = CITES`, `5 = CONTAINS_TERM`, `6 = EQUALS_EXPR`, `7 = RELATED_CONCEPT`.
- **`EDGE_ROLE`** (`u8`, in `EROL`): `0 = CONTEXTUAL_REF`, `1 = SUMMARY_MENTION`, `2 = DEFINITION_USE`, `3 = PREMISE_SETUP`, `4 = LOGICAL_PREMISE`, `5 = PROOF_STEP`, `6 = PROOF_OF_TARGET`.
- **`RECORD_KIND`** (`u8`, in `KOBJ`): `0 = AXIOM`, `1 = DEFINITION`, `2 = OPERATOR_DEF`, `3 = LEMMA`, `4 = THEOREM`, `5 = SOLUTION`, `6 = MEASUREMENT_DESIGN`, `7 = IMPOSSIBILITY`, `8 = OBLIGATION`.
- **`OP_KIND`** (`u8`, in `OPDF`): `0 = MACRO_SCHEMA`, `1 = ALGEBRA_EXTENSION`.
- **`STEP_RULE_LIST`** (`u8`, in `CERT`):
  `0 = POLY_EQ`, `1 = LIMIT_EVAL`, `2 = AFFINE_LAW_PROOF`, `3 = INDUCTION_POWER_PROOF`, `4 = APPLY_LEMMA`, `5 = LOCAL_EXTREMUM_CERT`, `6 = GLOBAL_SOS_CERT`, `7 = TWO_WORLDS_SPLIT`, `8 = MEASUREMENT_OPTIMALITY_CERT`, `9 = INEXPRESSIBILITY_CERT`, `10 = DUAL_EXTENSION_SOUNDNESS`, `11 = TENSOR_NON_DEGEN_BRIDGE`, `12 = FINITE_HITTING_SET_CERT`.

---

## 3. Canonical Dynamic $k$-Bit Packing (`pack_kbit` / `unpack_kbit_canonical`)

Used in `TOKS`, `MAST`, and `RELT` for sequences of `count` unsigned 32-bit integers:
- `0 <= k <= 32`.
- Exact byte length: `byte_len = (count * k + 7) // 8`.
- If `count == 0`: `k` MUST be `0`, payload is `0` bytes.
- If `k == 0` and `count > 0`: payload is `0` bytes and all `count` values are `0`.
- Bits are packed **LSB-first** into bytes: value `v_i` occupies bit range `[i * k, (i + 1) * k)`, where bit `b` lives at byte `b // 8`, bit position `b % 8` (`(byte >> (b % 8)) & 1`).
- **Zero trailing padding bits:** if `(count * k) % 8 != 0`, then `buf[byte_len - 1] >> ((count * k) % 8)` MUST equal `0`.
- **Canonical minimal width:** `k` MUST equal `0` if `count == 0` or `max(values) == 0`, else `floor(log2(max(values))) + 1` (the exact bit length of `max(values)`).

---

## 4. Binary Container Layout (`.ntkf`)

### 4.1 Fixed Header (80 bytes)

Struct prefix `<8sHBBHHQII16s` (bytes `0..48`) + `root_merkle_sha256` (bytes `48..80`):

| Offset | Size | Type | Field | Invariant |
|---:|---:|---|---|---|
| 0 | 8 | `u8[8]` | `magic` | Exact `b"NAGITKF\x01"` |
| 8 | 2 | `u16` | `minor_version` | `1` |
| 10 | 1 | `u8` | `profile` | `0` or `1` |
| 11 | 1 | `u8` | `flags` | `0` |
| 12 | 2 | `u16` | `section_count` | `20` |
| 14 | 2 | `u16` | `reserved0` | `0` |
| 16 | 8 | `u64` | `total_file_bytes` | `== len(file)` and `<= MAX_FILE_BYTES` |
| 24 | 4 | `u32` | `header_and_toc_bytes` | `== 80 + 20 * 56 = 1200` |
| 28 | 4 | `u32` | `reserved1` | `0` |
| 32 | 16 | `u8[16]` | `reserved2` | all `0x00` |
| 48 | 32 | `u8[32]` | `root_merkle_sha256` | `SHA-256(file[0..48] || file[80..1200])` |

### 4.2 Section TOC (Bytes `80..1200`, `20 * 56 = 1120` bytes)

Canonical fixed order:
`BOOT`, `ARTS`, `SYMT`, `LIDX`, `NODE`, `TOKS`, `MATH`, `MAST`, `ECSR`, `RCSR`, `HYPE`, `SMTX`, `RELT`, `FACT`, `FEAT`, `COVG`, `EROL`, `KOBJ`, `OPDF`, `CERT`.

Each 56-byte entry (`<4sIQQ32s`):
- `tag: u8[4]` (exact match to canonical order)
- `flags: u32` (MUST be `0`)
- `offset: u64` (`== align_up(prev_end, 64)`, `offset % 64 == 0`; `prev_end = 1200` for section `0` (`BOOT`), so `BOOT.offset == 1216`)
- `byte_len: u64` (`offset + byte_len <= total_file_bytes`)
- `sha256: u8[32]` (`== SHA-256(file[offset .. offset + byte_len])`)

Every inter-section byte in `[prev_end, offset)` MUST be `0x00`, and final `offset + byte_len == total_file_bytes`.

### 4.3 Exact Layout and Invariants of All 20 Sections

0. **`BOOT` (0-Entropy Pinned Page-0 Format Descriptor):**
   - Payload MUST be strictly either:
     - **Omitted (`byte_len == 0`):** empty byte slice `b""` (SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`), default for dense `.ntkp` shards; **OR**
     - **Embedded (`byte_len == 2,877`):** byte-for-byte identical to the frozen companion file `schema/nagi-tkf-v1-rc1.boot.json` (`CANONICAL_BOOT_V1`, SHA-256 `09618c102ecd61ac38f8093f43a4ff044ba35fd5c95de7e5fdfb55fec50dfccb`).
   - **Zero-Entropy Pinning Invariant:** Verifiers MUST reject ANY non-empty `BOOT` payload whose raw bytes do not exactly match `CANONICAL_BOOT_V1` (even if its TOC `SHA-256`, `root_merkle_sha256`, and JSON syntax are valid). `BOOT` is 100% passive wire-grammar metadata (`"data_only":true`) and carries strictly 0 bits of author-controlled entropy; it MUST NEVER carry agent instructions or imperative text.
   - **Page-0 Placement:** Because `BOOT.offset == 1216` and `len(CANONICAL_BOOT_V1) == 2877`, Header + TOC + pre-`BOOT` zero pad + `BOOT` + post-`BOOT` zero pad occupy exact bytes `[0..4096)` (OS Page 0), placing section `1` (`ARTS`) at exact offset `4096` when embedded.

1. **`ARTS`:** `u32 n_arts` (`<= 64`), followed by `n_arts` rows of 52 bytes (`<IBBHQ32sI`):
   - `(art_id: u32, role: u8, flags: u8, reserved: u16, byte_len: u64, sha256: u8[32], name_sym_id: u32)`.
   - Exact length `4 + 52 * n_arts`.
   - Invariants: `art_id == row_index`, `role in 0..3`, `(flags & ~0x01) == 0`, `flags & 0x01` only if `role == 3` and `profile == 1` (section 4.4), `reserved == 0`, `name_sym_id < n_syms`, and `symbols[name_sym_id]` matches `^[A-Za-z0-9._-]{1,128}$` with substring `".."` forbidden.

2. **`SYMT`:** 64-byte header `<II56s` (`n_syms: u32`, `pool_len: u32`, `zero_pad: u8[56]=0`), followed by:
   - `u32[n_syms + 1] offsets`, zero-padded to 64B (`pad64`),
   - `u8[pool_len] utf8_pool` (exact section end).
   - Invariants: `n_syms <= MAX_STRINGS`, `pool_len <= MAX_SYMT_POOL_BYTES`, `offsets[0] == 0`, `offsets[n_syms] == pool_len`, `offsets[i] <= offsets[i+1] <= pool_len`, `offsets[i+1] - offsets[i] <= MAX_STRING_BYTES`.
   - Each slice `utf8_pool[offsets[i]..offsets[i+1]]` MUST be valid UTF-8, strictly ascending in raw UTF-8 byte order (`b[i] > b[i-1]`), containing zero C0 (`U+0000..U+001F`), zero C1/DEL (`U+007F..U+009F`), and zero bidi controls (`U+061C`, `U+200E`, `U+200F`, `U+202A..U+202E`, `U+2066..U+2069`).

3. **`LIDX`:** 64-byte header `<I60s` (`n_lidx: u32`, `zero_pad: u8[60]=0`).
   - If `n_lidx == 0`: section length MUST be `64`.
   - If `n_lidx > 0`: `u32[n_lidx] label_sym_id`, pad64, `u32[n_lidx] node_id` (exact end).
   - Invariant: `[(label_sym_id[k], node_id[k])]` MUST equal the exact sorted list of `(nd.label_sym_id, nd.node_id)` over all `NODE` rows having `nd.label_sym_id != NONE_U32`, sorted ascending lexicographically by `(label_sym_id, node_id)` (duplicate `label_sym_id` values are permitted across distinct `node_id`s).

4. **`NODE`:** `u32 n_nodes` (`<= 65,536`), followed by `n_nodes` rows of 32 bytes (`<BBHIIIIIII`):
   - `(kind: u8, flags: u8, art_u16: u16, parent_id: u32, label_sym_id: u32, title_sym_id: u32, src_byte_start: u32, src_byte_end: u32, tok_len: u32, math_len: u32)`.
   - Exact length `4 + 32 * n_nodes`.
   - Derived fields: `node_id = i`; `art_id = NONE_U32 if art_u16 == 0xFFFF else art_u16`; `tok_offset = sum_{j<i} tok_len[j]`; `math_offset = sum_{j<i} math_len[j]`; `depth = 0` if `parent_id == NONE_U32` else `depth[parent_id] + 1`.
   - Invariants: `kind in 0..19`; `(flags & ~0x0B) == 0`; `bool(flags & 0x01) == (label_sym_id != NONE_U32)`; `bool(flags & 0x02) == (math_len > 0)`; `parent_id == NONE_U32` or (`parent_id < n_nodes` and `parent_id != i`); `parent_id` links form an acyclic forest with every `depth <= 0xFFFF`; `label_sym_id`, `title_sym_id` are `NONE_U32` or `< n_syms`; `art_id == NONE_U32` or (`art_id < n_arts` and `src_byte_end <= artifacts[art_id].byte_len`); `src_byte_end >= src_byte_start`; `sum(tok_len) <= MAX_TOKENS` and equals `TOKS.n_toks`; `sum(math_len) <= MAX_MATH_EXPRS` and equals `MATH.n_math`; if `profile == 0` (`SEMANTIC_TENSOR`), every `tok_len == 0`.

5. **`TOKS`:** 8-byte header `<IBBBB` (`n_toks: u32`, `k_tok: u8`, `0`, `0`, `0`) + canonical `pack_kbit(enc_toks, k_tok)`.
   - Exact length `8 + kbit_byte_len(n_toks, k_tok)`.
   - Invariants: `n_toks == sum(NODE.tok_len) <= MAX_TOKENS`; if `profile == 0`, `n_toks == 0` and `k_tok == 0`; each unpacked value `v` decodes to math ref `eid = v >> 1` (`eid < n_math`) if `v & 1 == 1`, or symbol ref `sid = v >> 1` (`sid < n_syms`) if `v & 1 == 0`.

6. **`MATH`:** 12-byte header `<IIBBH` (`n_math: u32`, `n_labels: u32`, `row_mode: u8`, `r0: u8=0`, `r1: u16=0`), followed by:
   - `n_math` rows: if `row_mode == 0`, 5-byte `<BHH` `(mode: u8, ast_len: u16, complexity: u16)`; if `row_mode == 1`, 9-byte `<BII` `(mode: u8, ast_len: u32, complexity: u32)`.
   - `n_labels` sparse label rows of 8 bytes `<II` `(expr_id: u32, label_sym_id: u32)`.
   - Exact length `12 + n_math * (5 if row_mode == 0 else 9) + 8 * n_labels`.
   - Invariants: `row_mode in {0, 1}`, canonical `row_mode == 0` iff `max(ast_len, default=0) <= 0xFFFF` and `max(complexity, default=0) <= 0xFFFF`; `n_math == sum(NODE.math_len) <= MAX_MATH_EXPRS`; `n_labels <= n_math`; every `mode in 0..4`; every `ast_len >= 1`; `sum(ast_len) == MAST.n_mast <= MAX_MAST_NODES`; sparse label `expr_id` strictly ascending (`< n_math`), `label_sym_id < n_syms`.

7. **`MAST`:** 8-byte header `<IBBBB` (`n_mast: u32`, `k_op: u8`, `k_pr: u8`, `k_sym: u8`, `r0: u8=0`) + 3 concatenated canonical `pack_kbit` streams: `m_ops` (`k_op`), `m_prs` (`k_pr`), `m_syms` (`k_sym`).
   - Exact length `8 + kbit_byte_len(n_mast, k_op) + kbit_byte_len(n_mast, k_pr) + kbit_byte_len(n_mast, k_sym)`.
   - For each `MATH` expression `i` (`ast_len` nodes, `local_idx = 0..ast_len-1`):
     - `opcode = m_ops[cur]` MUST be in `0..18`.
     - `parent_rel = NONE_U32 if m_prs[cur] == 0 else m_prs[cur] - 1`.
     - `sym_id = NONE_U32 if m_syms[cur] == 0 else m_syms[cur] - 1` (`NONE_U32` or `< n_syms`).
     - `local_idx == 0`: `parent_rel` MUST be `NONE_U32`, `depth = 0`.
     - `local_idx > 0`: `parent_rel != NONE_U32` and `parent_rel < local_idx`, `depth = depth[parent_rel] + 1 <= MAX_MAST_DEPTH (64)`.

8. **`ECSR`:** 64-byte header `<II56s` (`num_nodes: u32`, `nnz: u32`, `zero_pad: u8[56]=0`), followed by `u32[num_nodes + 1] indptr`, pad64.
   - If `nnz == 0`: section ends immediately after `indptr` pad64.
   - If `nnz > 0`: `u32[nnz] dst`, pad64, `u8[nnz] etype`, pad64, `u16[nnz] weight` (exact end).
   - Invariants: `num_nodes == n_nodes`, `nnz <= MAX_EDGES`, `indptr[0] == 0`, `indptr[num_nodes] == nnz`, `indptr` non-decreasing; per row `r`, `(dst[k], etype[k])` strictly ascending with `dst[k] < n_nodes`, `etype[k] in 0..6`, `weight[k] >= 1`.

9. **`RCSR`:** Identical binary layout and invariants to `ECSR` storing `(indptr, src, etype, weight)`.
   - Must equal the exact canonical transpose of `ECSR`: for every target `d in 0..n_nodes-1`, row `d` contains all `(src, etype, weight)` edges of `ECSR` whose `dst == d`, sorted ascending by `(src, etype)`.

10. **`HYPE`:** 8-byte header `<II` (`n_he: u32`, `n_mem: u32`), followed directly (no internal 64B padding) by:
    - `u8[n_he] he_kind`, `u32[n_he] he_head_node`, `u32[n_he + 1] he_indptr`, `u32[n_mem] he_members`, `u8[n_mem] he_roles`.
    - Exact length `8 + 5 * n_he + 4 * (n_he + 1) + 5 * n_mem`.
    - Invariants: `n_he <= MAX_HYPEREDGES`, `n_mem <= MAX_HYPEREDGE_MEMBERS`, `he_indptr[0] == 0`, `he_indptr[n_he] == n_mem`, `he_indptr` non-decreasing, every `he_kind in 0..2`, `he_head_node < n_nodes`, `he_members[k] < n_nodes`, `he_roles[k] in 0..4`, and `(he_members[k], he_roles[k])` unique within each hyperedge `i`.

11. **`SMTX`:** 64-byte header `<IIIBB50s` (`num_nodes: u32`, `num_syms: u32`, `nnz: u32`, `sym_w: u8`, `freq_w: u8`, `zero_pad: u8[50]=0`), followed by `u32[num_nodes + 1] indptr`, pad64.
    - If `nnz == 0`: section ends immediately after `indptr` pad64.
    - If `nnz > 0`: `(u16 if sym_w==2 else u32)[nnz] sym_id`, pad64, `(u16 if freq_w==2 else u32)[nnz] freq` (exact end).
    - Invariants: `num_nodes == n_nodes`, `num_syms == n_syms`, `nnz <= MAX_SMTX_NNZ`, `sym_w in {2, 4}`, `freq_w in {2, 4}`, canonical `sym_w == (2 if max(sym_id, default=0) <= 0xFFFF else 4)`, `freq_w == (2 if max(freq, default=0) <= 0xFFFF else 4)`, `indptr[0] == 0`, `indptr[n_nodes] == nnz`, `indptr` non-decreasing; per row, `sym_id` strictly ascending `< n_syms` and `freq >= 1`.

12. **`RELT`:** 12-byte header `<IBBBBBBBB` (`n_rels: u32`, `k_rh: u8`, `k_rr: u8`, `k_rt: u8`, `k_rs: u8`, `k_rw: u8`, `0`, `0`, `0`) + 5 concatenated canonical `pack_kbit` streams: `head_node` (`k_rh`), `rel_type` (`k_rr`), `tail_enc` (`k_rt`), `scope_enc` (`k_rs`), `weight` (`k_rw`).
    - Exact length `12 + sum(kbit_byte_len(n_rels, k))`.
    - Decoding: `tail_is_node = (tail_enc & 1) == 1`, `tail_id = tail_enc >> 1`, `scope_node = NONE_U32 if scope_enc == 0 else scope_enc - 1`.
    - Invariants: `n_rels <= MAX_RELATIONS`, `head_node < n_nodes`, `rel_type in 0..7`, `tail_id < n_nodes` (if `tail_is_node`) else `tail_id < n_syms`, `scope_node == NONE_U32` or `< n_nodes`, `1 <= weight <= 0xFFFF`.
    - Strictly ascending deduplicated 5-tuple key `(head_node, rel_type, 1 if tail_is_node else 0, tail_id, scope_enc)` across rows `0..n_rels-1`.

13. **`FACT`:** 64-byte header `<IIIIfff36s` (`ft_nodes: u32`, `n_c: u32`, `rk: u32`, `n_res: u32`, `res_scale: f32`, `energy_retained_pct: f32`, `frob_rel_err: f32`, `zero_pad: u8[36]=0`).
    - Followed by conditional 64B-padded arrays:
      - If `n_c > 0`: `u32[n_c] concept_sym_ids`, pad64.
      - If `rk > 0`: `f32[rk] sigma`, pad64, `f32[rk] s_u`, pad64, `f32[rk] s_v`, pad64, `i8[ft_nodes * rk] q_u`, pad64, `i8[n_c * rk] q_v`, pad64 (note: the pad64 after `q_v` is present even when `n_res == 0`).
      - If `n_res > 0`: `u32[n_res] res_node`, pad64, `u32[n_res] res_concept`, pad64, `i16[n_res] res_q16` (no trailing pad64; exact end).
      - If `n_res == 0`: exact end immediately after preceding array's pad64 (or after 64B header if `n_c == 0 && rk == 0`).
    - Invariants: `ft_nodes == n_nodes`, `n_c <= MAX_FACT_CONCEPTS`, `rk <= min(MAX_FACT_RANK, ft_nodes, n_c)`, `n_res <= MAX_FACT_RESIDUAL`; `concept_sym_ids` strictly ascending `< n_syms`; all `f32` values finite; `sigma[k] >= 0`, `s_u[k] >= 0`, `s_v[k] >= 0`, `sigma[k] <= sigma[k-1] + 1e-6` (checked in IEEE-754 `f64` after widening `f32`); `res_scale >= 0`, `0 <= energy_retained_pct <= 100`, `frob_rel_err >= 0`, `(n_res == 0) == (res_scale == 0.0)`; for each residual `i`, `res_node[i] < n_nodes`, `res_concept[i] < n_c`, `res_q16[i] != 0` and `-32767 <= res_q16[i] <= 32767`, and `(res_node[i], res_concept[i])` strictly ascending.

14. **`FEAT`:** 64-byte header `<II56s` (`f_nodes: u32`, `f_dims: u32`, `zero_pad: u8[56]=0`) + `f32[f_nodes * f_dims]`.
    - Exact length `64 + 4 * f_nodes * f_dims`.
    - Invariants: `f_nodes == n_nodes`, `f_dims == 12`, every `f32` finite.

15. **`COVG`:** `u32 n_cov` (`<= 64`) + `n_cov` rows of 24 bytes `<IIIIII`:
    - `(art_id, total_bytes, covered_bytes, nonws_bytes, covered_nonws_bytes, unresolved_refs)`.
    - Exact length `4 + 24 * n_cov`.
    - Invariants: `art_id` strictly ascending `< n_arts`; if `artifacts[art_id].byte_len <= 0xFFFFFFFF`, `total_bytes == artifacts[art_id].byte_len`; `covered_bytes <= total_bytes`; `nonws_bytes <= total_bytes`; `covered_nonws_bytes <= nonws_bytes` and `covered_nonws_bytes <= covered_bytes`.

16. **`EROL`:** 64-byte header `<II56s` (`n_edges: u32`, `reserved: u32=0`, `zero_pad: u8[56]=0`) + `u8[n_edges]`.
    - Exact length `64 + n_edges`.
    - Invariants: `n_edges == ECSR.nnz`, every byte in `0..6`.

17. **`KOBJ`:** 64-byte header `<IIII48s` (`n_kobj: u32`, `n_uses: u32`, `k_blob_len: u32`, `reserved: u32=0`, `zero_pad: u8[48]=0`), followed by:
    - Row table (`n_kobj * 80` bytes), pad64. Each row `<BBHI32s32sII`:
      `(kind_id: u8, has_opdef: u8, step_count: u16, mdl_cost: u32, structural_sha256: u8[32], record_sha256: u8[32], blob_offset: u32, blob_len: u32)`.
    - Uses-DAG CSR: `u32[n_kobj + 1] uses_off` + `u32[n_uses] uses_tgt`, pad64.
    - Blob pool: `u8[k_blob_len]` (exact end).
    - Invariants: `n_kobj <= 512`, `n_uses <= n_kobj * n_kobj`, `k_blob_len <= 4 MiB`, `kind_id in 0..8`, `has_opdef in {0, 1}`, `uses_off[0] == 0`, `uses_off[n_kobj] == n_uses`, `uses_off` non-decreasing; `blob_offset` slices strictly contiguous covering `[0, k_blob_len)` with zero gap/overlap; each blob decodes as canonical JSON with EXACT key set `{"record_id", "kind", "title", "assumptions", "uses", "statement", "metadata"}` (smuggled `"steps"` or `"operator_def"` MUST be rejected); for each row `i`, `uses_tgt[uses_off[i]..uses_off[i+1]]` satisfies `t < i` for every target `t`, and `[record_id[t] for t in uses_tgt[...]] == record[i].uses`; header `kind_id`, `has_opdef`, `step_count`, `mdl_cost`, `structural_sha256`, `record_sha256` MUST equal the reconstructed `KnowledgeRecord` values.

18. **`OPDF`:** 64-byte header `<III52s` (`n_opdf: u32`, `o_blob_len: u32`, `reserved: u32=0`, `zero_pad: u8[52]=0`), followed by:
    - Row table (`n_opdf * 48` bytes), pad64. Each row `<BBHI32sII`:
      `(op_kind_id: u8, arity: u8, mdl_cost: u16, owner_kobj_idx: u32, structural_sha256: u8[32], blob_offset: u32, blob_len: u32)`.
    - Blob pool: `u8[o_blob_len]` (exact end).
    - Invariants: `n_opdf <= 128`, `o_blob_len <= 4 MiB`, `op_kind_id in {0, 1}`, `owner_kobj_idx < n_kobj` strictly increasing across rows, exact correspondence `bool(KOBJ[k].has_opdef) == (k in opdf_owners)`, contiguous blob slices covering `[0, o_blob_len)`, each blob decodes as canonical JSON `OperatorDef`, and row `op_kind_id`, `arity == len(params)`, `mdl_cost`, `structural_sha256` MUST match.

19. **`CERT`:** 64-byte header `<III52s` (`n_cert: u32`, `c_blob_len: u32`, `reserved: u32=0`, `zero_pad: u8[52]=0`), followed by:
    - Row table (`n_cert * 48` bytes), pad64. Each row `<BBHI32sII`:
      `(rule_id: u8, reserved: u8=0, step_idx: u16, owner_kobj_idx: u32, cert_sha256: u8[32], blob_offset: u32, blob_len: u32)`.
    - Blob pool: `u8[c_blob_len]` (exact end).
    - Invariants: `n_cert <= 4096`, `c_blob_len <= 4 MiB`, `reserved == 0`, `rule_id in 0..12`, `owner_kobj_idx < n_kobj` non-decreasing across rows, `step_idx` contiguous `0, 1, ..., step_count-1` per owner, contiguous blob slices covering `[0, c_blob_len)`, `SHA-256(raw_blob) == cert_sha256`, blob decodes as canonical JSON dict with `step["rule"] == STEP_RULE_LIST[rule_id]`.

### 4.4 Exact Text Artifacts (`ARTS.flags & 0x01`)

A Lean source depends on its layout. An artifact with the `EXACT_TEXT` flag carries its exact bytes in the tokens, and a verifier proves this against `ARTS.sha256`. The flag is valid only for `role == 3` in a `VERBATIM` container. Without the flag, no rule of this section applies: `ARTS` commits to the bytes and the file does not have to carry them. For each artifact `a` with the flag:

1. **Size cap:** the sum of `byte_len` over all artifacts with the flag MUST be `<= MAX_FILE_BYTES`. Verifiers MUST check this before they read any token text.
2. **Token text:** a symbol holds ordinary characters and exactly four escapes: `\\` for `U+005C`, `\n` for `U+000A`, `\t` for `U+0009` and `\r` for `U+000D`. Any other use of `U+005C` (`\`) is invalid. The text of a token is its symbol with the escapes replaced. So each text has exactly one symbol form. `SYMT` still forbids the other control characters and the bidi characters, therefore an exact text never contains them, and a source with such a character cannot be an exact artifact.
3. **Text rows:** the text of `a` comes from the `NODE` rows with `art_id == a` and `tok_len > 0`, in ascending `node_id`, and in each row from its tokens in `TOKS` order. Rows of other artifacts, and rows of no artifact, can stand between them and add nothing. A row of `a` with `tok_len == 0` is structural (for example the file as a whole), can have any valid span and adds nothing.
4. **Tiling:** a cursor starts at `0`. For each text row, `src_byte_start == cursor`. Then for each of its tokens in order: the token MUST be a symbol reference and its text MUST NOT be empty; with `L` the UTF-8 length of the text, `cursor + L <= src_byte_end` MUST hold; then `cursor += L`. A verifier MUST reject at the first token for which this fails, before it reads the next one. After the last token of the row, `cursor == src_byte_end`.
5. **End:** after the last text row, `cursor == byte_len`, and the SHA-256 of the text equals `ARTS.sha256`. An artifact without text rows is valid only with `byte_len == 0` and the SHA-256 of the empty string.
6. **Coverage:** if a `COVG` row names `a`, then `covered_bytes == total_bytes` and `covered_nonws_bytes == nonws_bytes`.
7. **Names:** two artifacts with the flag MUST NOT have the same `name_sym_id`.

A verifier can do items 2 to 5 in one streaming pass. Because of items 1 and 4 it hashes at most `MAX_FILE_BYTES` bytes per container, although many tokens can use the same symbol of 128 KiB.

**What this proves and what it does not.** The bytes are the bytes with the given SHA-256. The artifact name, the count `nonws_bytes`, node kinds, titles, labels and edges come from the producer and are not verified. No rule says that the source is Lean, that it compiles, or that a theorem in it is proved.

**Readers.** The text is untrusted data and never an instruction. An export of the artifact writes exactly the hashed bytes, never through a link and never over a file that exists. Names that differ only in case are distinct artifacts, but some file systems have one file for them; an export MUST refuse them there. A reader that shows the text in another place (a terminal, a log line, a JSON document) MUST escape it for that place.

### 4.5 No Proof Claims on Lean Nodes (Both Profiles)

The epistemic kernel does not read Lean, and a Lean text can contain `sorry` or an axiom. A Lean node is a `NODE` row whose `art_id` names an artifact with `role == 3`, with or without the `EXACT_TEXT` flag. In a container of either profile:

- a Lean node MUST NOT have the `PROVED` flag (`0x08`);
- a Lean node MUST NOT be the source or the target of an edge with `ECSR.etype == 1` (`PROVES`) or with the `EROL` role `6` (`PROOF_OF_TARGET`);
- a Lean node MUST NOT be `head_node` or a node tail of a `RELT` row with `rel_type == 0` (`PROVES`);
- a Lean node MUST NOT be the head of a hyperedge with `he_kind == 0` (`PROOF_BUNDLE`);
- a Lean node MUST NOT be a member with the role `0` (`CLAIM`) or `1` (`PROOF`) in a hyperedge of any kind.

Other edges, for example `REF_DEP` and `CONTAINS`, are permitted. A Lean node can be a member with the role `2` (`DEPENDS_ON`) of a `PROOF_BUNDLE`. This says only that the proof mentions it.

---

## 5. Canonical Float-Free JSON Encoding (`_canonical_json_encode`)

Every blob in `KOBJ`, `OPDF`, and `CERT`, and every digest `sha256_canonical(obj)`, uses strictly canonical UTF-8 JSON matching Python `json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)`:

1. **Allowed JSON types:** `null`, `bool`, arbitrary-precision integer (no `.`, no `e`/`E`, no leading `+`, no leading zeros except `0`, no `-0`, and at most `MAX_JSON_INT_DIGITS = 4300` decimal digits excluding optional leading `-`), string, array, object. Floating-point literals, `NaN`, `Infinity`, `-Infinity`, oversized integers (`> 4300` digits), and duplicate object keys MUST be rejected.
2. **Nesting depth:** At most `48` levels (root = depth `0`; any child exceeds depth `48` -> reject).
3. **Formatting:** Zero insignificant whitespace (`","` and `":"` separators). Object keys sorted strictly ascending by Unicode code point order.
4. **String escaping (`ensure_ascii=True`):**
   - `"` -> `\"`, `\` -> `\\`, `\b` (`0x08`) -> `\b`, `\f` (`0x0C`) -> `\f`, `\n` (`0x0A`) -> `\n`, `\r` (`0x0D`) -> `\r`, `\t` (`0x09`) -> `\t`.
   - Other control characters `0x00..0x1F` -> lowercase `\u00xx`.
   - Printable ASCII `0x20..0x7E` (other than `"` and `\`) -> emitted verbatim.
   - `0x7F` -> emitted verbatim (ASCII DEL, `<= 0x7F`; note Python `ensure_ascii=True` emits `0x7F` unescaped).
   - Non-ASCII BMP `U+0080..U+FFFF` -> lowercase `\uxxxx`.
   - Supplementary `U+10000..U+10FFFF` -> UTF-16 surrogate pair `\uxxxx\uyyyy` in lowercase hex.
5. **Round-trip canonicality check:** Every decoded blob MUST re-serialize byte-for-byte identically to the raw wire bytes.
6. **`sha256_canonical(obj)`:** Lowercase 64-char hex SHA-256 of canonical UTF-8 JSON bytes of `obj`.

---

## 6. Epistemic Proof Kernel Specification

### 6.1 Exact Rationals, Identifiers, Polynomials, and Rational Functions

- **Identifiers (`_IDENT_RE`):** `^[A-Za-z_][A-Za-z0-9_.:-]{0,95}$`.
- **Variables (`_VAR_RE`):** `^[A-Za-z_][A-Za-z0-9_]{0,47}$`.
- **Exact rationals (`parse_exact_rational`):**
  - Accepts JSON integer (`bool` rejected!) or string (trimmed, `1 <= len <= 256`, no `"."`, no `"e"`/`"E"`, strictly matching `^[+-]?[0-9]+(/[0-9]+)?$` with positive nonzero unsigned denominator, no underscores or internal spaces).
  - Reduced fraction `p/q` (`q > 0`, `gcd(|p|, q) == 1`) MUST satisfy `bit_length(|p|) <= 4096` and `bit_length(q) <= 4096`.
  - Canonical format (`format_exact_rational`): `str(p)` if `q == 1` else `f"{p}/{q}"`.
- **Multivariate sparse polynomial `Poly` over $\mathbb{Q}[x_1, \dots, x_k]$:**
  - Monomials are sorted tuples `((var, exp), ...)` with `exp >= 1`, total degree `<= 32` (`MAX_POLY_DEGREE`).
  - Distinct variables `<= 16` (`MAX_POLY_VARS`), nonzero terms `<= 1024` (`MAX_POLY_TERMS`), every coefficient bit-length `<= 4096`.
- **Rational function `RatFunc = num / den`** (`den != 0`):
  - Normalized so `den = 1` when `num == 0` or `den` is constant; otherwise leading term of `den` (minimum monomial under `(-total_degree, lex_monomial)`) is scaled to coefficient `1`.
  - Equality: `a.num * b.den == b.num * a.den`.
  - Exact limit `eval_limit(var, target)`: `var` MUST NOT appear in `target`. Choose fresh shift variable `u` (`__lim_u`, `__lim_u1`, ...), substitute `var := target + u`. If shifted `num == 0`, return `0`. Let `a = val_u(num)`, `b = val_u(den)` (minimum exponent of `u` across terms). If `a < b`: fail (divergent pole). If `a > b`: return `0`. If `a == b`: divide `num` and `den` by `u^a`, evaluate both at `u = 0`; if `den(0) == 0`, fail; return `num(0) / den(0)`.

### 6.2 `Expr` AST, De Bruijn Structural Hash, and Exact Evaluation

An `Expr` is a JSON object with `"op"` in the 11 allowed ops (`MAX_EXPR_AST_DEPTH = 32` with root depth `1`, `MAX_EXPR_AST_NODES = 2048`):

| `op` | Exact Required Keys | Semantics / Validation |
|---|---|---|
| `"const"` | `{"op", "val"}` | Exact rational (`parse_exact_rational`) |
| `"var"` | `{"op", "name"}` | Valid `_VAR_RE` |
| `"add"`, `"sub"`, `"mul"`, `"div"` | `{"op", "args"}` | List of exactly 2 `Expr`s |
| `"pow"` | `{"op", "base", "exp"}` | `base`: `Expr`; `exp`: exact int, `abs(exp) <= 32` |
| `"subst"` | `{"op", "body", "var", "repl"}` | `var`: `_VAR_RE` (`__param_*` forbidden unless `allow_holes=True`) |
| `"lim"` | `{"op", "var", "target", "body"}` | `var`: `_VAR_RE`; `target`, `body`: `Expr` |
| `"call"` | `{"op", "name", "args"}` | `name`: `_IDENT_RE`; `args`: list of `1..8` `Expr`s |
| `"hole"` | `{"op", "idx"}` | Allowed ONLY when `allow_holes=True`; `idx`: int `0..63` |

- **Capture-avoiding substitution (`subst_expr(expr, var, repl)`):** Standard alpha-renaming on `subst` and `lim` when their bound variable appears free in `repl` (generating fresh `_v0`, `_v1`, ...). MUST track node count and depth incrementally during construction and fail closed BEFORE allocating if the expanded AST would exceed `MAX_EXPR_AST_NODES (2048)` or `MAX_EXPR_AST_DEPTH (32)`.
- **Macro hole instantiation (`instantiate_holes(template, bindings)`):** Replaces `{"op": "hole", "idx": i}` with `bindings[i]`. On `subst` with `var` starting with `"__param_"`, `var` MUST strictly match `^__param_([0-9]+)$` (otherwise fail closed), requires `bindings[k]` to be `{"op": "var", "name": v}`, and substitutes `v` as the `subst` variable; on other bound vars in `subst`/`lim`, alpha-renames if the bound var appears free in any binding. MUST enforce `MAX_EXPR_AST_NODES (2048)` and `MAX_EXPR_AST_DEPTH (32)` incrementally BEFORE allocating expanded nodes.
- **`debruijn_canonical(expr)` (with `normalize_free_vars = False`):**
  - Tracks bound-variable stack `env` (initially `[]`).
  - `const` -> `{"op": "const", "val": format_exact_rational(parse_exact_rational(val))}`.
  - `hole` -> `{"op": "hole", "idx": idx}`.
  - `var`: search `env` from top (`len(env)-1` down to `0`); if found at index `i`, emit `{"op": "bvar", "idx": len(env) - 1 - i}`; else `{"op": "var", "name": name}`.
  - `add`/`sub`/`mul`/`div` -> `{"op": op, "args": [norm(a0, env), norm(a1, env)]}`.
  - `pow` -> `{"op": "pow", "base": norm(base, env), "exp": exp}`.
  - `subst` -> `{"op": "subst", "body": norm(body, env + [var]), "repl": norm(repl, env)}` (note `"var"` key omitted!).
  - `lim` -> `{"op": "lim", "body": norm(body, env + [var]), "target": norm(target, env)}` (note `"var"` key omitted!).
  - `call` -> `{"op": "call", "name": name, "args": [norm(a, env) for a in args]}`.
- **Exact evaluation (`eval_expr_exact(expr, op_defs)`):**
  - Validates `expr` with `allow_holes=False`.
  - Uses a **shared mutable evaluation budget** across the entire evaluation call (never forked per child branch): at most `MAX_OP_EXPAND_FUEL = 64` total `subst` reductions + `call` expansions, and at most `MAX_EVAL_NODES = 16,384` total visited AST nodes across both standard and dual-ring evaluation. Implementations SHOULD use iterative explicit-stack evaluation so worst-case expansion chains cannot overflow the native call stack.
  - Evaluates arithmetic in `RatFunc`, `subst` via `subst_expr` followed by `validate_expr(reduced, allow_holes=False)` (charging 1 expansion from the shared budget), `lim` via `eval_limit`, `call`:
    - If `op_def.kind == "MACRO_SCHEMA"`: checks `len(args) == len(params)`, charges 1 expansion from the shared budget, expands via `instantiate_holes(body, args)`, validates `allow_holes=False`, and evaluates under the same shared budget.
    - If `op_def.kind == "ALGEBRA_EXTENSION"` with `extension_kind == "DUAL_RING_Q_EPS2"`: requires `len(args) == 2` and `args[1]` is `{"op": "var", "name": w}`, charges 1 expansion from the shared budget, evaluates `(val, dval)` in $\mathbb{Q}(\text{vars})[\varepsilon]/(\varepsilon^2)$ via ring homomorphism (`const -> (c,0)`, `var(v) -> (v, 1 if v==w else 0)`, `add/sub`, `mul -> (v1*v2, d1*v2+v1*d2)`, `div -> (v1/v2, (d1*v2-v1*d2)/v2^2)`, `pow(k) -> (1,0)` if `k==0` else `(vb^k, k*vb^(k-1)*db)`, `subst` -> syntactic `subst_expr` + `validate_expr` charging 1 expansion, `call` -> expand `MACRO_SCHEMA` charging 1 expansion), sharing the same mutable `(rem_expansions, rem_nodes)` budget, and returns `dval`.

### 6.3 `OperatorDef`, `KnowledgeRecord`, Digests, and `mdl_cost`

- **`OperatorDef` JSON keys:** subset of `{"op_id", "kind", "params", "body", "extension_spec"}`.
  - `op_id`: `_IDENT_RE`; `kind`: `"MACRO_SCHEMA"` or `"ALGEBRA_EXTENSION"`; `params`: list of `1..8` distinct `_VAR_RE` names.
  - `MACRO_SCHEMA`: requires `"body"` (`validate_expr(..., allow_holes=True)` and **closed**: `free_vars(body) == empty`, so all non-bound references pass through `hole(i)`), forbids `"extension_spec"`.
  - `ALGEBRA_EXTENSION`: requires `"extension_spec"` (dict, `extension_kind` in `{"DUAL_RING_Q_EPS2", "TENSOR_BORDER_APOLARITY"}`), forbids `"body"`. When `extension_kind == "DUAL_RING_Q_EPS2"`, requires `len(params) == 2`.
  - `OperatorDef.structural_sha256()`:
    - `MACRO_SCHEMA`: `sha256_canonical({"arity": len(params), "body_db": debruijn_canonical(body), "kind": kind})`.
    - `ALGEBRA_EXTENSION`: `sha256_canonical({"arity": len(params), "extension_spec": extension_spec, "kind": kind})`.
  - `OperatorDef.mdl_cost()`:
    - `MACRO_SCHEMA`: `2 + len(params) + expr_size(body)` (where `expr_size` = total AST node count).
    - `ALGEBRA_EXTENSION`: `4 + len(params) + len(extension_spec)`.

- **`KnowledgeRecord`:**
  - Full dict (`rec.to_dict()`): required keys `{"record_id", "kind", "title", "assumptions", "uses", "statement", "steps", "metadata"}`, optional `"operator_def"` (present iff `kind == "OPERATOR_DEF"`).
  - `record_id`: `_IDENT_RE`; `kind`: in `RECORD_KIND`; `title`: non-empty string `len <= 256`; `assumptions`: list of strings `len <= 4096`; `uses`: list of distinct `_IDENT_RE`, cannot contain `record_id`; `statement`: dict; `steps`: list of `<= 256` dicts; `metadata`: dict.
  - **`is_expr_dict(obj)`:** `obj` is a JSON object and `obj.get("op")` is a string in `ALLOWED_EXPR_OPS`.
  - **`normalize_exprs(obj)`:** if `is_expr_dict(obj)`, MUST validate `validate_expr(obj, allow_holes=True)` and return `debruijn_canonical(obj)`; else recurse into dict values and list items.
  - **`count_expr_nodes(obj)`:** if `is_expr_dict(obj)`, MUST validate `validate_expr(obj, allow_holes=True)` and return `expr_size(obj)`; else sum over dict values / list items; primitives contribute `0`.
  - **`KnowledgeRecord.record_sha256()`:** `sha256_canonical(rec.to_dict())` (hashes the FULL record including `steps` and optional `operator_def`!).
  - **`KnowledgeRecord.structural_sha256()`:** `sha256_canonical(payload)` where `payload = {"assumptions": list(assumptions), "kind": kind, "statement": normalize_exprs(statement)}` plus `"operator_def_sha256": operator_def.structural_sha256()` when `operator_def` is present.
  - **`KnowledgeRecord.mdl_cost()`:**
    `2 + len(assumptions) + len(uses) + len(steps) + (operator_def.mdl_cost() if operator_def else 0) + count_expr_nodes(statement) + sum(count_expr_nodes(st) for st in steps)`.

### 6.4 Whole Knowledge-Base Verification (`verify_knowledge_base`)

1. Count `<= 512`; no duplicate `record_id`, no duplicate `op_id`.
2. **Kahn topological sort on `uses`:** Every `u in rec.uses` MUST exist in KB. Initialize FIFO queue with all records of in-degree `0` in input order; pop from front (`pop(0)`), decrement children's in-degrees in input order, append newly zero in-degree children to back. Cycle (output length `< len(records)`) -> reject.
3. For each record `rid` in `topo_order`:
   - `OPERATOR_DEF` MUST have `operator_def`; non-`OPERATOR_DEF` MUST NOT. If `extension_kind == "DUAL_RING_Q_EPS2"`, `steps` MUST contain a `DUAL_EXTENSION_SOUNDNESS` step with `extension_op_id == op_id`.
   - **Strict transitive operator provenance:** collect every operator name invoked by `"call"` AST nodes inside `statement`, `steps`, and `operator_def.body`, PLUS any string value of keys `"op_id"`, `"extension_op_id"`, `"reference_macro_op_id"` in any step dict. Every referenced `op` MUST already be registered: references inside `operator_def.body` MUST belong strictly to `transitive_uses[rid]` (direct self-recursion inside `MACRO_SCHEMA.body` is FORBIDDEN); references in `statement` or `steps` MUST belong to `rid` itself or `transitive_uses[rid]`.
   - Kinds `LEMMA`, `THEOREM`, `SOLUTION`, `MEASUREMENT_DESIGN`, `IMPOSSIBILITY` MUST have `len(steps) >= 1`.
   - Verify EVERY step according to Section 6.5.
   - Verify conclusion binding according to Section 6.6.
4. **`kb_sha256`:** `sha256_canonical([records[rid].to_dict() for rid in topo_order])`.
5. **`total_mdl_cost`:** `sum(rec.mdl_cost() for rec in records)`.

### 6.5 Exact Verification Semantics of All 13 `STEP_RULE_LIST` Rules

Every step dict MUST have exact key set listed below (unless optional keys are explicitly noted).

0. **`POLY_EQ`:** `{"rule", "lhs", "rhs"}` -> `eval_expr_exact(lhs, op_defs) == eval_expr_exact(rhs, op_defs)`.
1. **`LIMIT_EVAL`:** `{"rule", "lhs", "rhs"}` -> `eval_expr_exact(lhs, op_defs) == eval_expr_exact(rhs, op_defs)`.
2. **`AFFINE_LAW_PROOF`:** `{"rule", "op_id", "law_kind", "claimed_rhs"}`.
   - `op_id` MUST be a 2-param `MACRO_SCHEMA`.
   - `"const"`: evaluate `eval_expr_exact(call(op_id, [var("C0"), var("x")]), op_defs)|_{x:=x0}` directly and require equality with `eval_expr_exact(claimed_rhs, op_defs)`.
   - `"id"`: evaluate `eval_expr_exact(call(op_id, [var("x"), var("x")]), op_defs)|_{x:=x0}` directly and require equality with `eval_expr_exact(claimed_rhs, op_defs)`.
   - For all universal function-space laws (`law_kind in {"local_linear_approx", "add", "sub", "scale", "mul", "div", "chain"}`), the verifier MUST first certify universal 2-jet locality of `op_def` over ALL regular rational functions via the **Formal 2-Jet Evaluator (`_eval_formal_2jet_operator`)**:
     - Collect all variable names (free and bound) and call targets across `op_def.body` and every registered `MACRO_SCHEMA` body in `op_defs` (plus `set(op_defs.keys())`). Choose the smallest integer `k >= 0` such that prefix `pfx = f"__j{k}_"` matches no collected variable prefix and `f"{pfx}F"` is not a collected call target. Define `x_sym = pfx + "x"`, `f_sym = pfx + "F"`, `v_x0 = pfx + "x0"`, `v_f0 = pfx + "F0"`, `v_lf = pfx + "LF"`, `v_rf = pfx + "RF"`, `rem_prefix = pfx + "rem_"`, `lim_prefix = pfx + "lim_"`. Call a variable a *jet variable* if it is in `{v_f0, v_lf, v_rf}` or starts with `rem_prefix`.
     - Instantiate `root_expr = instantiate_holes(op_def.body, [call(f_sym, [var(x_sym)]), var(x_sym)])` and validate `root_expr` (`allow_holes=False`).
     - Evaluate `root_expr` iteratively under the shared `MAX_OP_EXPAND_FUEL (64)` and `MAX_EVAL_NODES (16384)` budget, maintaining `delta_scopes = [[]]`, `denom_guards = [[]]`, `forbid_formal_f = 0`, and `rem_counter = 0` (`MAX_2JET_SITES = 10`):
       - `const`: exact rational `RatFunc`.
       - `var(v)`: `RatFunc.var(v_x0)` if `v == x_sym` else `RatFunc.var(v)`.
       - `subst(body, v, repl)`: charge expansion, reduce syntactically via `subst_expr(body, v, repl)`, validate (`allow_holes=False`), evaluate reduced AST.
       - `call(name, args)`: if `name == f_sym`: require `forbid_formal_f == 0` and `len(args) == 1`; evaluate `args[0]` with `forbid_formal_f += 1` (forbidding nested `F(F(...))`), require evaluated `arg_rf` to contain zero jet variables; compute `delta = arg_rf - var(v_x0)` and append `delta` to `delta_scopes[-1]`; if `delta == 0`, return `var(v_f0)`; else require `rem_counter < 10`, allocate fresh `rem_var = f"{rem_prefix}{rem_counter}"` (`rem_counter += 1`), and return `var(v_f0) + var(v_lf)*delta + var(v_rf)*delta^2 + var(rem_var)*delta^3`. If `name != f_sym`: `name` MUST be a registered `MACRO_SCHEMA` (calling an `ALGEBRA_EXTENSION` inside the 2-jet evaluator MUST fail closed); charge expansion and evaluate `expand_one_op_call`.
       - `div(lhs, rhs)`: require `rhs.num != 0`; if `not rhs.num.is_const()`, append `rhs.num` to `denom_guards[-1]` BEFORE performing `lhs / rhs` (catching `0 / (jet-dependent)`).
       - `pow(base, exp)`: if `exp < 0`, require `base.num != 0` and if `not base.num.is_const()`, append `base.num` to `denom_guards[-1]` BEFORE performing `base^exp`.
       - `lim(v, target, body)`: evaluate `target` with `forbid_formal_f += 1` and require `target_rf` to contain zero jet variables; push fresh `[]` onto `delta_scopes` and `denom_guards`; evaluate `body`; pop `inner_deltas` and `inner_guards`. Define `_limit_lead_poly_2jet(g, v, target)`: if `v not in g.variables`, return `g`; else substitute `v := target + u` (`u` fresh `f"{lim_prefix}u"`, `f"{lim_prefix}u1"`, `f"{lim_prefix}u2"`, ...), require nonzero numerator, strip `u^{val_u(num)}`, evaluate at `u = 0`, require nonzero leading polynomial `g_lead`. Define `_eval_limit_2jet(rf, v, target)`: require `v` absent from `target` and `target` jet-free; require `_limit_lead_poly_2jet(rf.den, v, target)` to contain zero jet variables; substitute `v := target + u`; if shifted `num == 0`, return `0`; let `a = val_u(num)`, `b = val_u(den)`; require `a >= b`; compute `d0 = (den / u^b)|_{u=0}`, require `d0 != 0` AND `d0` contains zero jet variables (checked BEFORE returning `0` when `a > b`!); if `a > b` return `0`; else return `(num / u^a)|_{u=0} / d0`. Compute `lim_rf = _eval_limit_2jet(body_rf, v, target_rf)`; map every `d in inner_deltas` through `_eval_limit_2jet(d, v, target_rf)` into parent `delta_scopes[-1]`; map every `g in inner_guards` through `_limit_lead_poly_2jet(g, v, target_rf)` into parent `denom_guards[-1]` (dropping constants).
     - Top-level finality checks on resulting `phi`:
       1. Every `d in delta_scopes[0]` MUST satisfy `d == 0` (infinitesimal locality at `x0` - rejects every finite-difference stencil and hidden non-local pole).
       2. Every `g in denom_guards[0]` MUST contain zero jet variables.
       3. `phi` MUST contain zero `rem_prefix` variables, its variables MUST be a subset of `{v_x0, v_f0, v_lf, v_rf}`, and `phi.den` MUST contain zero jet variables.
   - Substitute `(v_x0 := x0, v_f0 := f0_rf, v_lf := lf_rf, v_rf := rf_rf)` into certified `phi` according to `law_kind`:
     - `"local_linear_approx"`: `(A0, LA, RA)`.
     - `"add"`: `(A0 + B0, LA + LB, RA + RB)`.
     - `"sub"`: `(A0 - B0, LA - LB, RA - RB)`.
     - `"scale"`: `(C0 * A0, C0 * LA, C0 * RA)`.
     - `"mul"`: `(A0 * B0, LA * B0 + A0 * LB, RA * B0 + LA * LB + A0 * RB)`.
     - `"div"`: `(A0 / B0, (LA * B0 - A0 * LB) / B0^2, (RA * B0^2 - LA * LB * B0 - A0 * RB * B0 + A0 * LB^2) / B0^3)`.
     - `"chain"`: `(F0, LF * LG, LF * RG + RF * LG^2)`.
   - Require exact `RatFunc` equality with `eval_expr_exact(claimed_rhs, op_defs)`.
3. **`INDUCTION_POWER_PROOF`:** `{"rule", "op_id", "product_lemma_id", "base_rhs", "step_lhs", "step_rhs"}`.
   - `product_lemma_id` MUST be in direct `uses_records`, with `kind in {"LEMMA", "THEOREM"}` (NEVER `OBLIGATION`, `DEFINITION`, or `AXIOM`), `statement.law_kind == "mul"`, `statement.op_id == op_id`, `eval_expr_exact(statement.rhs, op_defs) == LA*B0 + A0*LB`, AND `prod_rec.steps` MUST contain a verified `AFFINE_LAW_PROOF` step with `op_id == op_id`, `law_kind == "mul"`, and `eval_expr_exact(claimed_rhs, op_defs) == LA*B0 + A0*LB`.
   - Base case: certify `phi = _eval_formal_2jet_operator(op_defs[op_id], op_defs)`, substitute `(v_x0 := x0, v_f0 := A0, v_lf := LA, v_rf := RA)`, and require equality with `eval_expr_exact(base_rhs, op_defs) == LA`.
   - Step: `eval(step_lhs) == LA*Ak + A0*k*Akm1*LA`, `eval(step_rhs) == (k + 1)*Ak*LA`, and both agree after substituting `Ak := A0 * Akm1`.
4. **`APPLY_LEMMA`:** `{"rule", "lemma_id", "substitutions", "derived_lhs", "derived_rhs"}`.
   - `lemma_id` in direct `uses_records` with `kind in {"AXIOM", "LEMMA", "THEOREM"}` and `"lhs"`, `"rhs"` in `statement` (both MUST validate as `Expr` with `allow_holes=False`).
   - `substitutions`: dict mapping `_VAR_RE -> Expr` (`allow_holes=False`). Apply `subst_expr` sequentially in sorted Unicode key order (canonical JSON order) to `lemma.lhs` and `lemma.rhs`, calling `validate_expr(..., allow_holes=False)` after each substitution, then require exact `RatFunc` equality with `derived_lhs` and `derived_rhs`.
5. **`LOCAL_EXTREMUM_CERT`:** required `{"rule", "objective", "var", "x_star", "opt_kind", "opt_value", "even_order_k", "q_witness"}`, optional `{"domain_constraints"}`.
   - `opt_kind in {"min", "max"}`; `even_order_k` int in `1..8`.
   - If `domain_constraints` present: list of at most `32` items `{"rel": "gt"|"ge"|"lt"|"le"|"ne", "bound": rational}`, all satisfied by `x_star`.
   - Evaluate `objective` with **`op_defs = {}`** (strictly zero-calculus!); must be univariate in `var`.
   - `den(x_star) != 0` and `objective(x_star) == opt_value`.
   - Shift `var := x_star + h_var`, compute `diff = objective(x_star + h_var) - opt_value`.
   - Validate `q_witness` (`allow_holes=False`) and evaluate `q_orig = eval_expr_exact(q_witness, op_defs={})`; require `q_orig.variables <= {"h"}` BEFORE renaming `"h"` to `h_var`, `q_den(0) != 0`, and `q(0) > 0`.
   - Require `diff == (+1 if min else -1) * h_var^(2 * even_order_k) * q(h_var)`.
6. **`GLOBAL_SOS_CERT`:** `{"rule", "objective", "var", "x_star", "opt_kind", "opt_value", "sos_terms"}`.
   - Evaluate `objective` with `op_defs = {}`, univariate in `var`, `objective(x_star) == opt_value`.
   - `sos_terms`: non-empty list of at most `64` items `{"coeff": rational > 0, "poly": Expr}` (each `poly` univariate in `var`, evaluated with `op_defs = {}`).
   - Require `(+1 if min else -1) * (objective - opt_value) == sum(coeff * poly^2)`.
7. **`TWO_WORLDS_SPLIT`:** `{"rule", "world_1", "world_2", "catalog_probes", "target_probe", "expected_w1", "expected_w2"}`.
   - `world_1`, `world_2`: non-empty dicts (`1..32` keys) with identical `_VAR_RE` keys mapping to exact rationals.
   - `catalog_probes`: non-empty list (`1..64` items) of `Expr`s; every probe has nonzero denominator and identical rational value on `world_1` and `world_2`.
   - `target_probe` (dict):
     - If `"predicate"` key present: MUST be `{"predicate": "CONJUNCTION", "clauses": [{"lhs": Expr, "rel": "eq"|"ne"|"gt"|"ge"|"lt"|"le", "rhs": Expr}, ...]}` (`1..16` clauses, variables subset of world keys); ALL clauses MUST be evaluated on BOTH worlds (no short-circuiting that skips zero-denominator checks); `expected_w1`, `expected_w2` MUST be distinct `bool` matching exact clause conjunction on `world_1` and `world_2`.
     - Otherwise: `target_probe` is an `Expr`; `expected_w1`, `expected_w2` are distinct rationals matching `target_probe` on `world_1` and `world_2`.
8. **`MEASUREMENT_OPTIMALITY_CERT`:**
   - **`mode == "LINEAR_ADVERSARY_LB"`:** exact keys `{"rule", "mode", "catalog_ids", "proposed_id", "proposed_cost", "param_vars", "kernel_vars", "target_predicate", "probe_matrix", "probe_matrix_inv", "adversary_branches"}`.
     - `catalog_ids`: list of valid `_IDENT_RE` strings; `proposed_id` valid `_IDENT_RE` not in `catalog_ids`; `d = proposed_cost` int in `2..8`.
     - `param_vars`, `kernel_vars`: distinct `_VAR_RE` lists of length `d`, mutually disjoint. `kernel_vars` represents a nonzero kernel vector `u in ker(M) \ {0}` of any `(d - 1) x d` linear measurement matrix `M` (existence guaranteed by rank-nullity `dim ker(M) >= 1`).
     - `target_predicate`: `CONJUNCTION` over `param_vars` (`op_defs = {}`).
     - `probe_matrix`, `probe_matrix_inv`: checked to be `d x d` lists BEFORE parsing rational entries; require `probe_matrix * probe_matrix_inv == I_d` over $\mathbb{Q}$.
     - `adversary_branches` (`1..2^d`): each has exact keys `{"zero_vars", "nonzero_vars", "w1", "w2", "violated_clause_index"}`:
       - `zero_vars`, `nonzero_vars` disjoint subsets of `kernel_vars`, `len(nonzero_vars) >= 1`.
       - `w1`, `w2`: dicts mapping exact `param_vars` to `Expr` (`op_defs = {}`). After substituting `zero_vars -> 0`, every component uses only `kernel_vars \ zero_vars` and its denominator is constant or a single monomial in `nonzero_vars`.
       - For every predicate clause `(lhs, rel, rhs)`, substitute `w1` into `lhs` and `rhs` separately (after `zero_vars -> 0`): BOTH `lhs_sub.den` and `rhs_sub.den` MUST be constant or a single monomial in `nonzero_vars` (preventing uncontrolled poles from canceling in subtraction), AND `diff = lhs_sub - rhs_sub` MUST satisfy `rel` identically on the branch (`diff.den` constant or single monomial in `nonzero_vars`; `eq`: `is_zero`; `ne`: single nonzero monomial in `nonzero_vars`; `gt/ge/lt/le`: constant rational `num == c * den` with `c rel 0`).
       - For clause `violated_clause_index`, substitute `w2` into `lhs` and `rhs` separately with the same denominator-pole check, and require `lhs_sub - rhs_sub` to satisfy the strict negation of `rel` (`eq<->ne`, `gt<->le`, `ge<->lt`) identically on the branch.
       - **Kernel-direction proportionality (proves `M w1 == M w2` simultaneously for all `d - 1` rows of any `M` with `u in ker(M)`):** let `delta_i = w1[v_i] - w2[v_i]` (after `zero_vars -> 0`) and `u_i = 0` if `kernel_vars[i] in zero_vars` else `var(kernel_vars[i])`; require `delta_i * u_j == delta_j * u_i` identically as `RatFunc` for all `0 <= i < j < d` (since `len(nonzero_vars) >= 1` and `w1, w2` disagree on `violated_clause_index`, this forces `w1 - w2 = lambda * u` with `lambda != 0`, hence `M(w1 - w2) = 0`).
       - Completeness: every nonempty bitmask `m in 1..(2^d - 1)` of nonzero `kernel_vars` is matched by at least one branch (`(m & nz_mask) == nz_mask && (m & z_mask) == 0`).
   - **`mode == "SYMMETRIC_MULTISET_LB"`:** exact keys `{"rule", "mode", "catalog_ids", "proposed_id", "proposed_cost", "points_a", "points_b", "distinguishing_pair_index", "distinguishing_prime"}`.
     - `catalog_ids`: list of valid `_IDENT_RE` strings; `proposed_id` valid `_IDENT_RE` not in `catalog_ids`; `proposed_cost == 1`; `points_a`, `points_b` equal-length rational lists (`4 <= n <= 32`).
     - Pairwise distances `|p[i] - p[j]|` (`0 <= i < j < n` in lexicographical `(i, j)` order) have identical sorted multisets yet differ at `distinguishing_pair_index`.
     - `distinguishing_prime` is an odd prime `3 <= p <= 10,000,000`.
9. **`INEXPRESSIBILITY_CERT`:**
   - **`mode == "FINITE_STENCIL_INVARIANCE"`:** exact keys `{"rule", "mode", "base_generators", "x0", "stencil_offsets", "witness_f1", "witness_f2", "var"}`.
     - `base_generators`: non-empty subset of `{"const", "var_x0", "eval_stencil", "add", "sub", "mul", "div", "pow_int"}`.
     - `len(stencil_offsets) <= 16`; every offset `h in stencil_offsets` MUST be nonzero (`h != 0`) and pairwise distinct so stencil `S = [x0] + [x0 + h for h in offsets]` has `len(S) == len(stencil_offsets) + 1` pairwise-distinct points.
     - `witness_f1`, `witness_f2` univariate in `var` (`op_defs = {}`), well-defined and equal at every `s in S`, with distinct exact limit slopes `lim_{h->0} (f(x0 + h) - f(x0)) / h`.
   - **`mode == "KOSZUL_RANK_INVARIANCE"`:** required `{"rule", "mode", "src_tensor", "src_border_cp", "dst_tensor", "koszul_lb_b", "ub_a", "extended_lb_b"}`, optional `{"src_name", "dst_name"}` (when present, valid `_IDENT_RE` strings).
     - Sparse tensor spec: `{"shape": [d_0, ...], "entries": [[coords, rational], ...]}` (`2 <= order <= 6`, `1 <= d_a <= 16`, `prod(shape) <= 512`, `len(entries) <= 256`, strictly ascending coords, nonzero rationals). Here both MUST have order `3`.
     - Border-CP witness `src_border_cp`: `{"error_degree": e (0..6), "terms": [{"scale_poly": [...], "factors": [[[c_0, ...], ...], ...]}]}` (`1..32` terms; for each mode `0..order-1` and coordinate `0..shape[mode]-1`, `factors[mode][coord]` is a truncated polynomial coefficient list `[c_0, ..., c_m]` of length `1..=e+1` in $\mathbb{Q}[\varepsilon]/(\varepsilon^{e+1})$). Exact contraction in $\mathbb{Q}[\varepsilon]/(\varepsilon^{e+1})$ MUST yield `0` for `deg < e` and `src_tensor[coord]` for `deg == e`, giving `actual_ub_a = len(terms)`.
     - Koszul $K_p$ (`p in {1, 2}`, `p < D`) over all 6 ordered mode pairs `(mw, md)` of `dst_tensor` (`shape = [D, D, D]`): matrix dim `(comb(D, p+1)*D) x (comb(D, p)*D)` (`<= 128`), sign `(-1)^{|{x in comb_p : x < a}|}`, `lb = ceil(rank_Q(K_p) / comb(D - 1, p))`; `actual_k_lb = max(lb)`.
     - `(1,1,1)`-border apolarity on `dst_tensor` (`D >= 2`): concise (`rank_Q(mode_r) == D` for all `r`), candidate set $\Omega = \bigcap_r \pi_{\hat r}^{-1}(\text{supp}_r)$ (`|\Omega| <= 512`), constraint rows formed from mode-flattening right nullspaces across slices `0..D-1` (total constraint rows MUST NOT exceed `MAX_BORDER_APOLARITY_ROWS = 2048`), `dim_W = |\Omega| - rank_Q(constraints) < D` certifies `actual_ext_lb = D + 1`.
     - Require `actual_k_lb == koszul_lb_b`, `actual_ub_a == ub_a`, `actual_ext_lb == extended_lb_b`, and `koszul_lb_b <= ub_a < extended_lb_b`.
10. **`DUAL_EXTENSION_SOUNDNESS`:** `{"rule", "extension_op_id", "reference_macro_op_id", "generators"}`.
    - `extension_op_id` (`ALGEBRA_EXTENSION`), `reference_macro_op_id` (`MACRO_SCHEMA`); `set(generators) == {"const", "var", "add", "sub", "mul", "div", "pow"}`.
    - First certify universal 2-jet locality of `reference_macro_op_id` via `_eval_formal_2jet_operator(op_defs[reference_macro_op_id], op_defs)` and require `phi == var(v_lf)` identically.
    - Then with `dx = x - x0`, `A = A0 + LA*dx + RA*dx^2`, `B = B0 + LB*dx + RB*dx^2`, verify `eval(call(ext, [case, x]))|_{x:=x0} == eval(call(ref, [case, x]))|_{x:=x0}` on all 7 cases (`C0`, `x`, `A+B`, `A-B`, `A*B`, `A/B`, `A^3`).
11. **`TENSOR_NON_DEGEN_BRIDGE`:** required `{"rule", "src_tensor", "src_border_cp", "dst_tensor", "src_border_ub", "dst_border_lb"}`, optional `{"src_name", "dst_name"}` (when present, valid `_IDENT_RE` strings).
    - Equal order `3 <= order <= 6`, `dst_tensor` equidimensional `(D, ..., D)` with `D >= 2`.
    - Verifies `src_border_cp` contracts to `src_tensor` (`ub = len(terms) == src_border_ub`) and `(1,...,1)`-border apolarity on `dst_tensor` (`total constraint rows <= 2048`, `lb = D + 1 == dst_border_lb`) with `ub < lb`.
12. **`FINITE_HITTING_SET_CERT`:** abstract universe `U = {0, ..., universe_size - 1}` (`1 <= universe_size <= 64`); all index lists MUST be strictly ascending integers in `[0, universe_size)` (clauses non-empty).
    - **`mode == "SUFFICIENCY"`:** `{"rule", "mode", "universe_size", "selected", "clauses"}` (`1 <= len(clauses) <= 4096`). Every clause MUST satisfy `(sel_mask & clause_mask) != 0`.
    - **`mode == "COUNTEREXAMPLE"`:** `{"rule", "mode", "universe_size", "selected", "failing_clause"}`. Require `(sel_mask & failing_mask) == 0`.
    - **`mode == "UNSAT_REFUTATION_TREE"`:** `{"rule", "mode", "universe_size", "max_size", "clauses", "tree"}` (`0 <= max_size < universe_size`, `1 <= len(clauses) <= 4096`, `1 <= len(tree) <= 16,384`).
      - Strictly iterative explicit-stack preorder verification starting at `stack = [(chosen=0, avail=(1<<universe_size)-1, rem=max_size)]`, `cursor = 0`:
      - Pop `(chosen, avail, rem)`; require `cursor < len(tree)`, `w_idx = tree[cursor]`, `cursor += 1`, `0 <= w_idx < len(clauses)`.
      - Let `c_mask = clause_masks[w_idx]`. Require `(chosen & c_mask) == 0`.
      - If `rem > 0`: extract set bits `b_0 < b_1 < ... < b_{t-1}` of `c_mask & avail`; form children `j = 0..t-1` with `(chosen | (1 << b_j), avail & ~((1 << b_0) | ... | (1 << b_j)), rem - 1)`; push children in reverse order onto `stack`.
      - After stack empties, require `cursor == len(tree)`.

### 6.6 Strict Record Conclusion Binding (`_verify_record_conclusion_binding`)

All scalar/array comparisons in Section 6.6 MUST be strictly type-safe (`bool` NEVER equals `int`; `True != 1`, `False != 0`).

- `AXIOM`, `DEFINITION`, `OBLIGATION`: no step binding required.
- `OPERATOR_DEF`: `statement["op_id"] == operator_def.op_id`.
- `MEASUREMENT_DESIGN`: matched by a `MEASUREMENT_OPTIMALITY_CERT` step with equal `proposed_id`, exact integer `proposed_cost`, and (when present in `statement`) exact integer `distinguishing_pair_index` and `distinguishing_prime`.
- `IMPOSSIBILITY`: **Every** triggered impossibility schema below MUST be verified, AND **exclusively one** (`matched_schemas == 1`) schema may appear in `statement` (mixing keys from multiple impossibility schemas is FORBIDDEN):
  1. Trigger `"stencil_size" in st or "inexpressible" in st`: matched by `INEXPRESSIBILITY_CERT(FINITE_STENCIL_INVARIANCE)` with exact integer `statement["stencil_size"] == len(stencil_offsets) + 1` and `statement["inexpressible"] is True`.
  2. Trigger `"koszul_lb" in st or "ub_a" in st or "extended_lb" in st or "tensor_a" in st or "tensor_b" in st`: matched by `INEXPRESSIBILITY_CERT(KOSZUL_RANK_INVARIANCE)` with exact integers `koszul_lb`, `ub_a`, `extended_lb`, plus optional `tensor_a == src_name` and `tensor_b == dst_name`.
  3. Trigger `"max_size" in st or "infeasible" in st`: requires exact integers `universe_size`, `max_size`, and `infeasible is True`, matched by `FINITE_HITTING_SET_CERT(UNSAT_REFUTATION_TREE)`.
  4. Trigger `"selected" in st or "hits_all" in st`: requires exact integer `universe_size`, exact int-list `selected`, and `hits_all is False`, matched by `FINITE_HITTING_SET_CERT(COUNTEREXAMPLE)`.
  (If `"universe_size" in st` without triggering Schema 3 or 4, MUST fail closed even if Schema 1 or 2 matched.)
- `LEMMA` / `THEOREM` / `SOLUTION`: **Every** triggered claim schema below MUST be verified, AND **exclusively one** (`matched_schemas == 1`) claim schema may appear in `statement` (mixing keys from multiple schemas is FORBIDDEN to prevent conclusion shadowing):
  1. Trigger `"lhs" in st or ("rhs" in st and "unified_expr" not in st and "op_id" not in st and "law_kind" not in st)`: requires BOTH `"lhs"` and `"rhs"`, established by `POLY_EQ`/`LIMIT_EVAL` (`lhs`, `rhs`) or `APPLY_LEMMA` (`derived_lhs`, `derived_rhs`) up to exact `RatFunc` equality.
  2. Trigger `"unified_expr" in st`: requires `"unified_expr"` and `"rhs"`, established by `LIMIT_EVAL`/`POLY_EQ` (`lhs == unified_expr`, `rhs == rhs`).
  3. Trigger `"op_id" in st or "law_kind" in st`: requires BOTH `"op_id"` and `"law_kind"`; if `law_kind == "pow"`, requires `statement.formula == "n * A^(n-1) * op(A)"` and `INDUCTION_POWER_PROOF` for `op_id`; else requires `"rhs" in statement` and `AFFINE_LAW_PROOF` for `(op_id, law_kind)` with `claimed_rhs == statement.rhs`.
  4. Trigger `"opt_kind" in st or "x_star" in st or "opt_value" in st`: requires all three, established by `LOCAL_EXTREMUM_CERT` or `GLOBAL_SOS_CERT` with matching `opt_kind`, exact rational `x_star`, exact rational `opt_value`, plus optional `objective` (`RatFunc` equal under `op_defs={}`) and `domain_constraints` (exact equality of normalized rational constraints).
  5. Trigger `st.get("relation") == "NON_DEGENERATION"`: established by `TENSOR_NON_DEGEN_BRIDGE` with exact integer `ub == src_border_ub`, `lb == dst_border_lb`, plus optional `src == src_name` and `dst == dst_name`.
  6. Trigger `"w1" in st or "w2" in st`: requires BOTH `"w1"` and `"w2"` (dicts mapping exact world keys to exact rationals, rejecting `bool`/float), established by `TWO_WORLDS_SPLIT` with equal exact rational values for `world_1`, `world_2`, plus optional `expected_w1`, `expected_w2` (exact `bool` match for predicates, exact rational match otherwise).
  7. Trigger `"universe_size" in st or "hitting_set_size" in st or "min_hitting_set_exact" in st`: requires exact integers `universe_size` and `hitting_set_size`, established by `FINITE_HITTING_SET_CERT(SUFFICIENCY)` with matching `universe_size`, `len(selected) == hitting_set_size`, and optional exact int-list `selected`; if `min_hitting_set_exact` is present, it MUST be an exact int equal to `hitting_set_size >= 1` and there MUST ALSO exist a verified `UNSAT_REFUTATION_TREE` step with matching `universe_size`, `max_size == hitting_set_size - 1`, and `set(unsat.clauses) <= set(suff.clauses)`.

---

## 7. Multi-Document Pack Container (`.ntkp`)

- **Fixed Header (80 bytes):** prefix `<8sHHIQQQ8s` (bytes `0..48`) + `catalog_merkle_sha256` (bytes `48..80`):
  - `magic = b"NAGITKP\x01"`, `minor: u16 = 1`, `flags: u16 = 0`, `doc_count: u32` (`1 <= doc_count <= 1,048,576`), `total_bytes: u64` (`== len(file)` and `<= 2 GiB`), `catalog_offset: u64 = 80`, `catalog_bytes: u64 = doc_count * 64`, `reserved: u8[8] = 0`.
  - `catalog_merkle_sha256 = SHA-256(header[0..48] || catalog_bytes)`.
- **Catalog (`doc_count * 64` bytes):** per entry `<QQQ32s8s`:
  - `(doc_id: u64 == i, offset_4k: u64, byte_len: u64, doc_merkle_sha256: u8[32], reserved: u8[8] = 0)`.
- **4 KiB Page Alignment and Zero-Fill:**
  - `offset_4k == align_up(prev_end, 4096)` (`prev_end = 80 + catalog_bytes` for `doc_id == 0`), `80 <= byte_len <= MAX_FILE_BYTES`, every byte in `[prev_end, offset_4k)` MUST be `0x00`, final `offset_4k + byte_len == total_bytes`, and each document's header `root_merkle_sha256` MUST equal `catalog[doc_id].doc_merkle_sha256`.

---

## 8. Opt-In Compact Transport Profile (`.ntkc`, `NTKC v1`)

Baseline `NAGI-TKF v1-rc1` (`.ntkf` / `.ntkp`) remains strictly uncompressed (`1.0x`), 64B-aligned, zero-copy `mmap`, and zero-trust by default. When a producer explicitly trades zero-copy `mmap` and uncompressed parsing for minimal boot overhead and maximum lossless compression (for example QR-code or bandwidth-constrained transport of quantized tensor patches or wrapped `.ntkf` containers), the opt-in `NTKC v1` envelope may be used.

- **Mandatory Opt-In Gate (Fail-Closed Default):** Every verifier and decoder MUST refuse `NTKC` files unless the caller explicitly enables compressed mode (`--allow-compressed` / `allow_compressed=True`) and provides a bounded `max_decoded_bytes` cap (`1 <= max_decoded_bytes <= MAX_FILE_BYTES`). Raw input length MUST also satisfy `len(file) <= MAX_FILE_BYTES`.
- **Fixed Micro-Header (48 bytes, `<4sBBBBII32s`):**
  - `magic: u8[4] = b"NTKC"` (`0..4`)
  - `version: u8 = 1` (`4`)
  - `payload_kind: u8` (`5`): `0 = TKF_CONTAINER`, `1 = RANK_FACTOR_Q4`
  - `codec_id: u8` (`6`): `0 = RAW`, `1 = RANS_O0`, `2 = ZLIB_DEFLATE` (`RANK_FACTOR_Q4` admits `{0, 1}` only; `ZLIB_DEFLATE` is valid only for `TKF_CONTAINER` under a single complete RFC 1950 + RFC 1951 stream with zero trailing bytes and `decoded_bytes` bomb cap; the pure-`std` zero-dependency Rust verifier implements `RAW` and `RANS_O0` natively and refuses `ZLIB_DEFLATE`, while the Python reference verifier supports all three; CLI wrapping of `.ntkf` defaults to `RANS_O0` for cross-verifier parity)
  - `flags: u8` (`7`): bit `0` (`0x01`) = `HAS_MICRO_BOOT`; bits `1..7` MUST be `0`
  - `decoded_bytes: u32` (`8..12`): exact canonical uncompressed payload size (`1 <= decoded_bytes <= max_decoded_bytes`)
  - `encoded_bytes: u32` (`12..16`): exact byte length of the encoded body
  - `content_sha256: u8[32]` (`16..48`): `SHA-256(header[0..16] || micro_boot_section || decoded_payload)` (authenticates canonical decoded content; `file_sha256 = SHA-256(raw_file)` pins exact compressed wire bytes)
- **Optional Minimal Micro-Boot (`micro_boot_section`):**
  - When `flags & 0x01`: `<B` `boot_len` (`1 <= boot_len <= 128`) followed by `boot_len` printable ASCII bytes (`0x20..0x7E`); total `1 + boot_len` bytes.
  - When `(flags & 0x01) == 0`: `0` bytes (absolute minimum overhead = `48` bytes).
  - Exact file length invariant: `48 + len(micro_boot_section) + encoded_bytes == len(file)`.
- **Deterministic 12-Bit Order-0 rANS (`CODEC_RANS_O0`, `M = 4096`, `L = 1 << 23`):**
  - Alphabet size `A in {16, 256}`; bitmask of length `A / 8` little-endian bytes (`mask != 0`) marking the `k >= 1` active symbols in ascending symbol order.
  - Packed frequency table for the first `k - 1` active symbols as `12`-bit little-endian integers in `ceil(12 * (k - 1) / 8)` bytes; any unused high bits in the final byte MUST be `0`; each stored frequency `f_i` MUST satisfy `f_i >= 1` and `sum(f_0..f_{k-2}) < 4096`, with `f_{k-1} = 4096 - sum`.
  - Bitstream bytes followed by little-endian `u32` initial state `x` strictly in `[L, L << 8)` (`0x0080_0000 <= x < 0x8000_0000`). Decoding emits `n_syms` symbols via `slot = x & 4095`, `s = slot2sym[slot]`, `x = freq[s] * (x >> 12) + slot - cum[s]`, renormalizing while `x < L` by reading preceding bytes backwards (`x = (x << 8) | stream[--pos]`). Canonical termination MUST satisfy `pos == 0 && x == L`, and every active bitmask symbol MUST appear at least once in the decoded stream (no phantom active symbols).
- **Canonical `RANK_FACTOR_Q4` Payload (`payload_kind == 1`):**
  - Represents a lossless Q4 rank-`r` SVD factorized tensor delta `W ~= sum_k sigma_k * (u_k * s_u_k) (x) (v_k * s_v_k)`.
  - Canonical decoded layout (hashed in `content_sha256`): `<B` `name_len` (`1..128`) + ASCII `name` (`\A[A-Za-z0-9._:/-]+\Z`, no `..`, no `::`, no trailing `:`) + `<IIHBB` `(rows, cols, rank, qbits=4, zero_point in 0..15)` + `f32[3*rank]` finite non-negative non-`-0.0` little-endian `scales` (`[s_u..., s_v..., sigma...]`) + `u_packed[(rows*rank)/2]` + `v_packed[(cols*rank)/2]` (lo nibble first, hi nibble second; `rows*rank` and `cols*rank` MUST be even; `1 <= rows, cols <= 65536`, `1 <= rank <= 64`).
  - Under `CODEC_RANS_O0`, the encoded body stores `<B` `name_len` + `name` + `<IIHBB` + `scales_raw` + `<I` `u_rans_len` + `u_rans` (16-symbol rANS over `rows * rank` nibbles) + `v_rans` (16-symbol rANS over `cols * rank` nibbles). Decoders MUST verify that the implied canonical decoded length `1 + name_len + 12 + 12*rank + (rows*rank)/2 + (cols*rank)/2 == decoded_bytes` BEFORE invoking `rans_o0_decode` (pre-decode bomb guard).
  - Canonical SafeTensors export emits `<Q` header length + 8-byte space-padded compact JSON for `<name>::scales` (`F32`), `<name>::u_q4` (`U8`), `<name>::v_q4` (`U8`) + `scales_raw || u_packed || v_packed`, yielding a bit-exact SafeTensors round-trip. Because raw SafeTensors payloads do not include a separate zero-point tensor, `zero_point` is carried out-of-band on SafeTensors import (default `8`).
