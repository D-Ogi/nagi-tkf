# Demand-Aware KOBJ Projection (GAIN), Scoped Hypotheses (HYP), and Reversible Exploration (EXPL)

## 1. Architectural Principle: One Unified 20-Section `v1-rc1` Container

All three modules (`gain.py` / `gain_catalog.py`, `hypothesis.py`, and `exploration.py` / `expl_agent.py` / `expl_algebra.py`) operate **orthogonally on native 20-section `NAGI-TKF v1-rc1` (`.ntkf`) binaries** (`BOOT..CERT`) without introducing incompatible minor wire versions (`1.2`/`1.3`), variable per-file `BOOT` prompts, or domain-specific binary sections:

- Every projected `.ntkf`, active exploration `.ntkf`, restored parent `.ntkf`, and fallback checkpoint `.ntkf` is a 100% canonical 20-section `v1-rc1` container preserving `embed_boot` (`0 B` or exact pinned `schema/nagi-tkf-v1-rc1.boot.json`), verifiable bit-exact by `core.decode_tkf`, `MmapTKF`, `.ntkp` packs, and the independent clean-room Rust verifier (`verifier-rs`).
- All detached receipts (`NTKF-GAIN-receipt/1`) and trial ledgers (`NTKF-TRIAL-LEDGER/1`) use strict `SPEC-NAGI-TKF-v1.md` Section 5 canonical float-free ASCII JSON (`ensure_ascii=True`, sorted keys, compact separators, zero duplicate keys, nesting depth `<= 48`) and are verified by deterministic full replay from source bytes.

---

## 2. Anti-Slop Knowledge Projection (`gain.py`, `gain_catalog.py`)

A million copies of a valid proof are still one proof. `gain.py` separates container integrity, mathematical proof validity, scoped claim identity, and incremental publication utility:

1. **Dual Topological Identities (`gain.index`):**
   - **Claim ID (`NTKF-claim/1`):** SHA-256 over canonical `(kind, statement, assumptions, metadata, operator_def, premise_claim_ids)`. On proved kinds (`LEMMA`, `THEOREM`, `SOLUTION`, `MEASUREMENT_DESIGN`, `IMPOSSIBILITY`), renaming `record_id` or `title` does not create a new claim; changing assumptions, metadata units, or any ancestor premise changes the Claim ID. Primitive premises (`AXIOM`, `DEFINITION`, `OBLIGATION`, `OPERATOR_DEF`) retain their title in the claim key.
   - **Proof ID (`NTKF-proof/1`):** SHA-256 over canonical `(claim_id, steps, premise_proof_ids)`, preserving distinct proofs of the same claim as competing cost variants.
2. **Non-Destructive Budgeted Selection (`gain.select`, `gain.publish`):**
   - Keeps the source archive immutable and projects an active native 20-section `v1-rc1` container under explicit budgets (`max_records`, `max_steps`, `context_bytes`, `metadata_bytes <= 2048`, `file_bytes`) and optional required `--goal <CLAIM_SHA256>` targets.
   - Filters duplicate proofs, longer alternate proofs (preferring fewer steps, then fewer context bytes, then fewer closure records), reflexive $a = a$ identities, unrequested ground constant equalities, oversized metadata, and open `OBLIGATION` records (or records depending on them) while preserving exact transitive dependency closures.
   - Emits a deterministic detached receipt (`NTKF-GAIN-receipt/1`) verifiable bit-for-bit via `tkf.py gain replay` using only receiver-supplied policy (never loading policy from the untrusted receipt).
3. **Publication Diff Gate (`gain.compare`, `gain build --baseline`):**
   - Compares two verified native `v1-rc1` containers on `(file_bytes, steps, context_bytes)`, header profile/boot metadata, active-profile hygiene, and scoped claim sets, returning `NEW_GOAL_MET`, `LOWER_COST`, `NO_CHANGE`, `MISSING_GOAL`, `REVIEW_SOURCE`, `REVIEW_ACTIVE_PROFILE`, `REVIEW_LOSS`, `REVIEW_UNREQUESTED`, or `NO_CLEAR_GAIN`. Automatic publication under `--baseline` succeeds only on `NEW_GOAL_MET` or `LOWER_COST`.
4. **Bounded Cross-Document Catalog (`gain_catalog.group`):**
   - Groups verified claim rows across up to `64` documents (`<= 32,768` rows) under a strict total JSON byte budget (`max_bytes`), picking the cheapest proof representative deterministically regardless of input order, tracking local `record_id` collisions across distinct claims (`conflict_ids`), and never equating repetition with truth.

```bash
python tkf.py gain build examples/nagi-npt-cqa.ntkf --out active.ntkf --receipt active.receipt.json
python tkf.py gain replay examples/nagi-npt-cqa.ntkf active.ntkf active.receipt.json
python tkf.py gain compare examples/nagi-npt-cqa.ntkf active.ntkf
python tkf.py gain context active.ntkf --context-bytes 65536
python tkf.py gain catalog examples/openai-sac-atg.ntkf examples/nagi-npt-cqa.ntkf --limit 16
```

---

## 3. Scoped Conditional Hypotheses (`hypothesis.py`, `NTKF-HYP/1`)

`hypothesis.py` evaluates up to `16` conditional hypotheses against up to `128` integer observation rows (`|v| < 2^53`, operators `<`, `<=`, `==`, `!=`, `>=`, `>`):

- **Canonical Scope Identity (`scope_sha256`):** Intersects per-field integer intervals and excluded holes without domain enumeration, rejecting contradictory assumption lists fail-closed.
- **Strict Epistemic Quarantine:** Produces `UNTESTED` (0 applicable rows), `SUPPORTED` (all applicable rows match), or `REFUTED` (at least one counterexample, reporting `first_counterexample`). Empirical observations NEVER enter `epistemic_kernel` as axioms or proofs.

```bash
python tkf.py hyp assess observations.json
```

---

## 4. Bounded Reversible Exploration Trials (`exploration.py`, `expl_agent.py`, `expl_algebra.py`)

Evaluates whether paying upfront bytes to define an inferred macro operator (`D` limit derivative or `M` midpoint average, inferred by `discovery_engine.extract_higher_order_operator`) beats inline proofs over a bounded task horizon when temporary step-1 losses are permitted:

- **Pre-Stream Commitment (`expl plan`):** Computes `decision_sha256` strictly from past frequencies, calibration pilots, budget, margin, grace, policy (`patient`, `greedy`, `inline`, `D`, `M`), and optional `HYP` guards BEFORE seeing any future task.
- **Reversible Execution and Counterfactual Verification (`expl run`, `expl replay`):**
  - Verifies every counterfactual branch (`inline`, `sent`, full-horizon `D`, full-horizon `M`) through `epistemic_kernel.verify_knowledge_base`.
  - Commits the macro operator into the active native 20-section `v1-rc1` `.ntkf` ONLY when `hits >= 2`, `net > margin`, and every user guard hypothesis is `SUPPORTED`; otherwise rolls back the active `.ntkf` to inline proofs while honestly keeping sunk transmission bytes in the ledger.
  - Records `EXPL`, `HYP`, and a hash-chained `HIST` event log (`anchor == decision_sha256`, final `tip`) in a deterministic canonical ASCII JSON ledger (`.trial.json`). Full `expl replay` re-verifies `active.ntkf` and regenerates every byte of both `active.ntkf` and `.trial.json`, rejecting any rehashed lie in either file.
- **Sunk-Cost Idle Review (`expl review`):** Compares `shared` receiver delivery (zero marginal definition fee -> `KEEP`) against `fresh` delivery (per-match definition fee -> `KEEP` iff marginal savings > 0).
- **Lossless Recovery (`expl restore`, `expl fallback`, `expl streams`, `expl check-streams`):** Recovers the bit-exact original 20-section `v1-rc1` parent, constructs a clean `v1-rc1` prefix checkpoint without the trial operator, or exports/independently checks canonical `(common, inline, sent)` JSONL streams using only `epistemic_kernel`.

```bash
python tkf.py expl plan examples/nagi-npt-cqa.ntkf --past DDMDPDDD --horizon 12 --salt 217
python tkf.py expl run examples/nagi-npt-cqa.ntkf --past DDMDPDDD --future DDMDDPDDDMDP --salt 217 --out trial.ntkf --ledger trial.json
python tkf.py expl replay trial.ntkf trial.json
python tkf.py expl restore trial.ntkf trial.json --out parent.ntkf
```
