# Security Policy

## Security-by-Construction Model

`NAGI-TKF v1-rc1` (`.ntkf`) is designed from first principles as a zero-trust, fail-closed binary knowledge container for automated and AI consumers. Unlike PDF, HTML, XML, YAML, Office formats, or pickle-based archives, `NAGI-TKF v1-rc1` eliminates entire vulnerability classes at the wire specification level:

1. **Zero executable semantics:** No scripts, macros, VM bytecode, reflection, `eval`, `pickle`, XML/DTD/XXE, YAML tags, external URIs, or filesystem paths. Artifact names are restricted to `^[A-Za-z0-9._-]{1,128}$` with `..` forbidden. Declarative operator definitions (`OPDF`) are pure data ASTs expanded with capture-avoiding hygiene and hard fuel bounds (`MAX_OP_EXPAND_FUEL = 64`).
2. **Zero compression (1.0x expansion):** All 19 sections are uncompressed (`flags == 0`), making decompression bombs impossible.
3. **Verify-before-parse cryptography:** File length, header bounds, `root_merkle_sha256`, contiguous 64-byte aligned zero-gap TOC layout, and every section's `SHA-256` digest are verified before decoding payload bytes. Every epistemic section (`KOBJ`, `OPDF`, `CERT`) replays full zero-float proof verification from scratch (`epistemic_kernel.verify_knowledge_base`).
4. **Zero slack and zero polyglot surface:** Exact file length match, zero inter-section gaps, zero non-zero alignment pad bytes, zero trailing bytes inside any section, zero unknown flags or reserved bits, and exact zero-orphan partitions of `TOKS`, `MATH`, `MAST`, `KOBJ`, `OPDF`, and `CERT`.
5. **Pre-read and pre-allocation bounds:** Readers reject symlinks and non-regular files (`lstat`/`O_NOFOLLOW`/`fstat`) and cap reads to `MAX_FILE_BYTES` (16 MiB) directly on the file descriptor (TOCTOU-safe). Every table count and bit width is checked against compile-time ceilings before allocation.
6. **Strictly iterative binary decoding and exact rational proof checking:** Zero recursion in binary decoder, validator, LaTeX AST compiler, and S-expression renderer; linear-time $O(n)$ delimiter scanning (immune to ReDoS); strict zero-float exact rational arithmetic in all proof and tensor verifiers (immune to rounding forgery and `NaN`/`Inf` injection).
7. **Unicode and terminal hygiene:** `SYMT` rejects all C0 (`U+0000..U+001F`), C1/DEL (`U+007F..U+009F`), and bidirectional override characters (Trojan Source and ANSI terminal escape defense).

## Running the Adversarial Test Suite

```bash
python -m unittest discover -s tests -v
```

## Reporting a Vulnerability

If you discover a parser bypass, invariant gap, soundness flaw, denial-of-service vector, or specification ambiguity, please open a security advisory or issue on `https://github.com/D-Ogi/nagi-tkf`.
