# NAGI-TKF Epistemic Discovery Report: Four Milestones and the Crucial Derivative Experiment

## 1. Research Question

Can knowledge be encoded in NAGI-TKF so that a system independently recognizes what is missing, invents a needed concept or algebraic operation, and proves - under an independent verifier and identical compute budgets - that the invention solves previously unseen problems?

Every proof, operator definition, assumption, dependency (`uses`), and reasoning step in this report is stored natively inside the 20-section `NAGI-TKF v1-rc1` binary container `examples/nagi-tkf-discoveries.ntkf` (`90` `KOBJ`s, `3` `OPDF`s, `123` `CERT` steps; inspect exact byte size and root Merkle digest with `python tkf.py verify examples/nagi-tkf-discoveries.ntkf`) and independently re-verified from scratch by `src/nagi_tkf/epistemic_kernel.py` (pure Python stdlib, zero floats, zero `tensor_*.py` imports, zero solver in verification) as well as by the clean-room Rust verifier `verifier-rs` built strictly from `SPEC-NAGI-TKF-v1.md`.

---

## 2. Anti-Cheating Isolation Protocol

To guarantee scientific honesty in concept invention and the Crucial Experiment:

1. **Hard module boundary:** `src/nagi_tkf/discovery_engine.py` NEVER imports `hidden_eval_suite.py` or `crucial_experiment.py` (enforced by static Python AST tests in `tests/test_discovery_and_crucial_experiment.py`).
2. **Zero hardcoded calculus templates or names:** the Stage 1A contact synthesizer (`synthesize_operator_from_contact_spec`), concept extractor (`extract_higher_order_operator`), and algebraic-law discoverer (`discover_operator_laws`) contain zero occurrences of derivative terminology or pre-programmed formulas. Running the identical functions on unrelated specifications recovers distinct exact operators and laws (for example, 1st-order evaluation targets `P(a)` synthesize `F(x)` without a limit; midpoint average `(F(v+1)+F(v-1))/2` yields `op:c_a9f1e1e1` with only concrete `const -> C0` and `id -> x0`, rejecting all universal 2-jet laws as non-local; second-order central curvature yields `op:c_1c199e74` with universally certified `local_linear_approx -> 2*RA`).
3. **Universal 2-jet locality soundness (`AFFINE_LAW_PROOF`, `INDUCTION_POWER_PROOF`, `DUAL_EXTENSION_SOUNDNESS`):** every universal function-space law is certified by evaluating `op_def(F, x)` on an uninterpreted regular 2-jet $F(x_0 + \delta) = F_0 + L_F \delta + R_F \delta^2 + \delta^3 U_k$ with a fresh independent remainder variable $U_k$ at every nonzero site, requiring every shift $\delta$ to vanish under enclosing `lim` binders and every division, negative-power, and limit denominator to be strictly free of jet/remainder variables. This closes the finite-degree polynomial soundness gap exposed by the 6-point central finite-difference stencil $T(F) = \frac{3}{4}B_1 - \frac{3}{20}B_2 + \frac{1}{60}B_3$ (`op:c_fc74f0f7`, exact through degree 6 yet $T(x^7) = 7x^6 + 36 \ne 7x^6$) and centered difference $F(x+1/2) - F(x-1/2)$ (`op:c_aa48bbf7`, false at $x^3$): both non-local stencils now pass only concrete `const` and `id` and are rejected on every universal law and in `DUAL_EXTENSION_SOUNDNESS`.
4. **Two-stage ab-initio synthesis and cryptographic freeze before reveal:**
   - **Stage 1A (Ab-Initio Contact Synthesis):** given only 6 integer polynomials and pure algebraic 2nd-order contact divisibility $(z - a)^2 \mid (P(z) - (b + s z))$ (zero secant quotient in input, zero calculus rules), exhaustive bounded grammar search (`<= 3` leaves over `{x, h, 1, F(t)}` and `{+, -, *, /}`, applying `lim(h -> 0)` whenever `h` appears and no limit otherwise) evaluates `851,544` trees (`107,928` without limit -> `0` survive; `6` survive with `lim(h -> 0)`, selecting `lim(h->0) ((F((x+h))-F(x))/h)`).
   - **Stage 1B (Anti-Unification, Universal Law Proof, and Binary Freeze):** instantiating the synthesized formula generically onto the 10 raw geometry and kinematics curves (or running `run_phase1_concept_discovery` directly on visible tasks) recovers the bit-identical operator `op:c_e401448e` (`structural_sha256 = e401448e450bf521...`), proves all 10 algebraic laws universally over all regular rational functions $\mathbb{Q}(x)$, passes `100/100` fresh holdout degree 5-10 polynomials and rational functions (`seed = 73129`), and freezes the package into a binary `NAGI-TKF v1-rc1` container (`frozen_phase1_kb_sha256 = c1a1fb7162e533d3...`) reloaded via `core.decode_tkf` BEFORE `hidden_eval_suite.py` is imported.
5. **Zero-calculus independent verification:** every optimization solution produced by either Baseline or Treatment is verified by `LOCAL_EXTREMUM_CERT`, which evaluates the objective with `op_defs={}` and checks exact rational factorization $f(x^* + h) - f(x^*) = \pm h^{2k} Q(h)$ with $k \ge 1$ and $Q(0) > 0$.

---

## 3. Results Across the Four Milestones

### Milestone 1: Discovering a Missing Theorem

- **Symbolic algebra domain:** given base axioms (`ax:poly_ring_q`, `ax:limit_valuation`) and two concrete unsolved bilinear-shift limit goals, gap anti-unification autonomously formulates `lem:m1_bilinear_shift_quotient`, proves it via `LIMIT_EVAL`, admits it after independent verification, and resolves both target goals (`sol:m1_target_1`, `sol:m1_target_2`) strictly through `APPLY_LEMMA`.
- **Multilinear tensor domain:** combining the `CW_4` border-rank upper bound (`6`) with the `V_3` $(1,1,1)$-border apolarity lower bound (`7`), NTKF formulates and proves `lem:m1_tensor_rank_gap_bridge`, certifying $CW_4 \not\trianglerighteq V_3$ via `TENSOR_NON_DEGEN_BRIDGE`.

### Milestone 2: Inventing the Missing Question and Proving Cost Optimality

- **Infinite linear-probe family (local minimum discrimination):**
  - Catalog: pointwise evaluation `f(0) = a0` (cost 1) over quadratic local models $f(x) = a_0 + a_1 x + a_2 x^2$.
  - Indistinguishable worlds (`thm:m2_two_worlds_local`): $W_1 = (0, 0, 1)$ (strict local min) vs $W_2 = (0, 1, 1)$ (not local min), both giving $f(0) = 0$.
  - Out-of-catalog design (`meas:m2_optimal_cost2_pair`, cost 2): bilateral difference pair `m1 = f(1) - f(0) = a1 + a2`, `m2 = f(-1) - f(0) = -a1 + a2`, verified invertible via exact rational inverse `[[1/2, -1/2], [1/2, 1/2]]`.
  - Cost lower bound (`LINEAR_ADVERSARY_LB`): exhaustive 3-branch symbolic adversary covering EVERY cost-1 linear functional $\mu(a_1, a_2) = \alpha a_1 + \beta a_2$ over $\mathbb{Q}^2 \setminus \{0\}$ (`alpha == 0`, `alpha != 0 & beta == 0`, `alpha != 0 & beta != 0`), proving algebraically that $\mu(W_1) - \mu(W_2) \equiv 0$ while $Q(W_1) \ne Q(W_2)$. Therefore no allowed linear measurement of cost $< 2$ resolves all cases.
- **Homometric geometry / tensor domain (`meas:m2_bloom_asymmetric_prime`):**
  - Catalog: all $S_m$-invariant unlabeled distance functionals (identical on Bloom's 1977 twins $A = \{0,1,4,10,12,17\}$ and $B = \{0,1,8,11,13,17\}$).
  - Out-of-catalog design (minimal cost 1): asymmetric prime-indexed pair probe $q_2 = 7$ at pair index `1` (`(0, 2)` with distances `4` vs `8`), breaking $S_m$-invariance at strictly minimal cost `1 > 0`.

### Milestone 3: Inventing a Concept and Proving Net MDL Proof Compression

From the 10 visible geometry and kinematics tasks, within-example and cross-example de Bruijn anti-unification synthesizes:
$$\texttt{op:c\_e401448e}(F, v) \;:=\; \lim_{\eta \to 0} \frac{F(v + \eta) - F(v)}{\eta}$$
(`structural_sha256 = e401448e450bf521...`), proves unification across all 10 visible tasks, and autonomously discovers and symbolically proves **10 algebraic closure laws** via exact rational linear algebra and `AFFINE_LAW_PROOF` / `INDUCTION_POWER_PROOF`:
`const`, `id`, `local_linear_approx`, `add`, `sub`, `scale`, `mul` (product rule), `div` (quotient rule), `chain` (composition rule), and `pow` (inductive integer power rule).

Evaluating MDL proof length on a separate hidden suite of **12 unseen functions** (charging **100%** of the upfront cost of `op:c_e401448e` and all 10 proven lemmas):

| Metric | MDL Cost Units |
|---|---:|
| Baseline total (12 hidden primitive limit proofs, 0 overhead) | `1,176` |
| Frozen concept hidden proofs only (12 proofs using `op:c_e401448e`) | `766` |
| Upfront cost of `op:c_e401448e` definition + all 10 proven lemmas | `+173` |
| **Total with frozen concept (including 100% overhead)** | **`939`** |
| **Net MDL proof compression** | **`-237` (`-20.15%`)** |

### Milestone 4: Extending Its Own Algebra (Inexpressibility + Sound Extensions)

- **Finite-stencil inexpressibility (`imp:m4_pointwise_inexpressible`, `imp:m4_finite_stencil_inexpressible`):** proves via constructive Lagrange-vanishing witnesses $f_2(x) = (x - x_0)\prod_{j=1}^r (x - (x_0 + h_j))$ vs $f_1(x) = 0$ that neither pointwise rational algebra $\mathcal{A}_0$ (`r = 0`) nor fixed 5-point finite-difference algebra $\mathcal{A}_1$ ($S = \{-2,-1,0,1,2\}$) can express exact infinitesimal local rate (both agree identically on $S$, yet have slopes `0` vs `4`).
- **Dual-number ring extension (`op:dual_ring_ext`):** defines $\mathbb{Q}(\text{vars})[\varepsilon]/(\varepsilon^2)$ as an `ALGEBRA_EXTENSION` `OPDF`, proves soundness inductively across all 7 ring generators (`const, var, add, sub, mul, div, pow`) via `DUAL_EXTENSION_SOUNDNESS`, and directly solves high-degree rational tasks (`sol:m4_lagrange_witness`, `sol:m4_high_degree_rational`).
- **Tensor Koszul inexpressibility and border apolarity extension (`imp:m4_koszul_blind_cw4_v3`, `op:border_apolarity_111`):** proves across all 6 ordered mode pairs from explicit self-contained sparse tensor and border-CP witnesses (zero external module imports in the trusted kernel) that Koszul $K_1$/$K_2$ on $V_3$ yield at most lower bound `6 <= ub(CW_4) = 6`, extends the algebra with declarative `op:border_apolarity_111` (`7 > 6`), and resolves $CW_4 \not\trianglerighteq V_3$.

### Proof Repair and Exact Combinatorial Minimality (`FINITE_HITTING_SET_CERT`)

Using the domain-agnostic, strictly iterative `FINITE_HITTING_SET_CERT` kernel rule (zero geometry hardcoded in the kernel, zero unverified symmetry axioms), the container separates unformalized continuous obligations from machine-checked finite optimality:

- **Honest geometric obligation (`obl:repair_crofton_four_color_bridge`):** explicitly records the unformalized continuous Crofton perimeter reduction linking distinct planar placements to finite four-color hitting-set clauses.
- **Baseline obstruction and counterexample (`imp:repair_peel_m4_requires_6`, `imp:repair_2_6_3_2_not_peel`):** certifies via `UNSAT_REFUTATION_TREE` that pair-isolation peeling requires `>= 6` subsets on `m = 4`, and via `COUNTEREXAMPLE` that the 10-triple `2-(6,3,2)` design isolates zero pairs on `m = 6`.
- **Exact combinatorial repair and minimality (`sol:repair_m4_exact_min_5`, `sol:repair_m6_design_2_6_3_2`):** certifies BOTH `SUFFICIENCY` (5 subsets over `|U| = 11`, all 33 minimal clauses) AND axiom-free `UNSAT_REFUTATION_TREE` (`max_size = 4`, 92 nodes) proving exact optimum `5 < 6` at `m = 4`, plus `SUFFICIENCY` of the 10-triple `2-(6,3,2)` design over all 975 inclusion-minimal four-color clauses on `|U| = 57` at `m = 6`.

### Verification of Adelic Price Theorem A3 (`openai-sac-atg:thm:A3`)

In the upstream OpenAI monograph (`examples/openai-sac-atg.ntkf`), the Lean scope note explicitly formalized only Beal's conjecture / FLT and left `thm:A3` unverified, because the general order $d \ge 3$ proof of `thm:A3` invokes an external unpublished theorem (`[Adelic, Thm A.1]`) plus non-constructive weak sequential compactness (Prokhorov's theorem) over $\overline{\mathbb{Q}}$. Rather than treating the entire `thm:A3` stack as an opaque axiom, NAGI-TKF splits it into machine-verified exact algebra and one explicit analytic obligation:

- **Native epistemic kernel lemmas (`KOBJ`/`CERT`, verified by both Python and clean-room Rust):**
  - `lem:a3_convex_midpoint_balance` (`POLY_EQ`): exact midpoint-balancing identity of `lem:A-convex`.
  - `lem:a3_convex_offdiag_halving` (`POLY_EQ`): exact off-diagonal halving recurrence $B(a) \to B(a/2)$ of `lem:A-convex`.
  - `lem:a3_scale_concavity_weights` (`POLY_EQ`): exact dilation-convexity rational weight identity of `cor:A-first`.
  - `lem:a3_first_order_snf_slope` (`LIMIT_EVAL`): exact shifted-valuation first-order SNF loss slope of `cor:A-first`.
- **Zero-float integer/rational suite (`verify_a3_axioms_suite` in `src/nagi_tkf/tensor_tradeoffs.py`):**
  - Exact exterior CAR identity $D_v L_u + L_u D_v = \delta_{uv}\,\mathrm{Id}$ over $\{-1,0,+1\}$ on $\bigwedge^\ell \mathbb{Z}^Q$ for $(Q,\ell) \in \{(3,1),(4,2),(5,2)\}$.
  - Complete exact proof of `thm:A3` / `cor:A-first` on the entire integer matrix (two-site) sector via self-certifying unimodular SNF + exact integer Hadamard-AM-GM Frobenius height inequality $q^q (\prod_{j=1}^q d_j)^2 \le (\|T\|_F^2)^q$ + prime-by-prime rank-drop verification (zero floats, zero Prokhorov).
  - Exact $\mathbb{Z}_{(p)}$-integral restriction monotonicity $\Pi_p(M T) \le \Pi_p(T)$ (`def:A-price(ii)`) and exact integer Crofton support-function midpoint subadditivity $h_{A+B}(d) \le h_A(d) + h_B(d)$.
- **Explicit open analytic obligation (`obl:a3_prokhorov_global_existence`):** isolates the sole non-constructive analytic step (global Prokhorov Borel measure existence over $\overline{\mathbb{Q}}$ for general order $d \ge 3$ tensors citing `[Adelic, Thm A.1]`) so no unverified axiom is ever silently assumed.

---

## 4. Crucial Experiment: Can NTKF Discover the Derivative?

After freezing `op:c_e401448e` and its 10 proven laws into binary `NAGI-TKF v1-rc1`, we reveal **16 hidden optimization tasks** (4 easy, 4 medium, 4 hard, 4 composite - including geometric pen/box/cylinder optimization, non-integer rational optima $13/3$ and $11/2$, degree 5-9 factored products, rational quotients of powers, and degree 6-8 nested compositions).

Both arms run under the **exact same deterministic primitive-operation budget `B`** (`ComputeBudget`):
- **Baseline (No `op:c_e401448e`):** exact algebraic shift $f(x+h) - f(x)$ + exact limit cancellation + Rational Root Theorem + univariate zero-calculus certification.
- **Frozen Concept (With `op:c_e401448e` + 10 proven laws):** executes strictly the verified `statement["rhs"]` ASTs from the frozen Phase-1 lemmas (zero hardcoded calculus formulas) combined with pure elementary ring common-power factoring, with 100% deterministic `ComputeBudget` metering on every AST substitution, simplification, factoring, and root-testing node, plus explicit `POLY_EQ` stationarity steps and identical univariate zero-calculus certification.

### Deterministic Compute-Budget Sweep (16 Hidden Optimization Tasks, 100% Metered)

| Compute Budget `B` (ops) | Baseline Verified | Frozen `op:c_e401448e` Verified | Gain (`Delta`) | Baseline Total Ops | Concept Total Ops |
|---:|---:|---:|---:|---:|---:|
| `150` | `3 / 16` | `3 / 16` (tie on easy) | `0` | `2,650` | `2,327` |
| `400` | `8 / 16` | **`14 / 16`** | **`+6`** | `4,871` | `4,016` |
| `1,000` | `11 / 16` | **`16 / 16`** | **`+5`** | `8,786` | `4,378` |
| `2,500` | `13 / 16` | **`16 / 16`** | **`+3`** | `14,037` | `4,378` |
| `6,000` | `16 / 16` | **`16 / 16`** | `0` (fairness control) | `17,584` | **`4,378` (`4.02x` fewer ops)** |

### Per-Task Verification Breakdown at `B = 1,000`

| Task ID | Tier | Baseline (`B=1000`) | Frozen `op:c_e401448e` (`B=1000`) | Certified `x*` | Certified `f(x*)` |
|---|---|---:|---:|---:|---:|
| `opt:01_quad_min` | easy | PASS (`123` ops) | PASS (`123` ops) | `3` | `2` |
| `opt:02_fence_area` | easy | PASS (`98` ops) | PASS (`111` ops) | `5` | `50` |
| `opt:03_cubic_local_min` | easy | PASS (`244` ops) | PASS (`271` ops) | `3` | `-12` |
| `opt:04_open_box_vol` | easy | PASS (`178` ops) | PASS (`196` ops) | `2` | `128` |
| `opt:05_amgm_rational` | medium | PASS (`130` ops) | PASS (`126` ops) | `4` | `8` |
| `opt:06_cylinder_cost` | medium | PASS (`223` ops) | PASS (`212` ops) | `2` | `12` |
| `opt:07_rational_bell` | medium | PASS (`190` ops) | PASS (`162` ops) | `2` | `1/4` |
| `opt:08_shifted_quartic` | medium | PASS (`570` ops) | PASS (`202` ops) | `3` | `5` |
| `opt:09_factored_deg5` | hard | PASS (`704` ops) | PASS (`264` ops) | `4` | `108` |
| `opt:10_factored_deg6_nonint` | hard | PASS (`974` ops) | PASS (`263` ops) | `13/3` | `250000/729` |
| `opt:11_nested_comp_deg6` | hard | EXHAUSTED (`>1000`) | **PASS (`733` ops)** | `2` | `1` |
| `opt:12_rational_power_deg4` | hard | PASS (`302` ops) | PASS (`261` ops) | `1` | `16` |
| `opt:13_factored_deg7` | composite | EXHAUSTED (`>1000`) | **PASS (`296` ops)** | `2` | `6912` |
| `opt:14_factored_deg9` | composite | EXHAUSTED (`>1000`) | **PASS (`368` ops)** | `3` | `50000` |
| `opt:15_rational_factored_deg5` | composite | EXHAUSTED (`>1000`) | **PASS (`353` ops)** | `11/2` | `12/3125` |
| `opt:16_nested_comp_deg8` | composite | EXHAUSTED (`>1000`) | **PASS (`437` ops)** | `3` | `20` |

---

## 5. Honest Scope and Limitations

1. **Exact rational function class:** the current epistemic kernel operates over exact multivariate rational functions $\mathbb{Q}(\mathbf{x})$ with integer powers; transcendental functions ($\sin, \exp, \log$) and irrational optima ($\sqrt{2}$) require algebraic-number or differential-field extensions not yet in `epistemic_kernel.py`.
2. **Assumptions and compute accounting in Stage 1A synthesis:** `synthesize_operator_from_contact_spec` discovers the difference-quotient formula from pure algebraic 2nd-order contact divisibility without any pre-written template, yet it still assumes (a) the algebraic double-contact specification $(z - a)^2 \mid (P(z) - (b + s z))$, and (b) the presence of the `lim(h -> 0)` binder in the search grammar; it does not invent the mathematical concept of a limit from scratch. Its one-time search cost (`851,544` grammar evaluations) is reported separately from the per-task hidden optimization budgets `B` in Section 4.
3. **Ansatz templates in law discovery:** `discover_operator_laws` searches generic small linear/bilinear structural bases over ring operations rather than unbounded arbitrary program synthesis; while every emitted universal law is now certified across all regular rational functions $\mathbb{Q}(x)$ via formal 2-jet locality (blocking all finite-difference stencils such as the 6-point `op:c_fc74f0f7` counterexample), discovering higher-order nonlinear identities beyond 2-jet bases remains future work.
4. **Fairness control and real crossover:** on trivial low-degree quadratics and cubics (`B = 150`), executing symbolic AST rewrite laws carries modest overhead so both arms tie (`3/16` vs `3/16`). As degree and composite structure grow (`B = 400, 1000, 2500`), the frozen concept strictly dominates (`14>8`, `16>11`, `16>13`), and at `B = 6,000` where the uncrippled baseline also reaches `16/16`, the frozen concept still uses `4.02x` fewer total metered operations (`4,378` vs `17,584`). Out-of-distribution transfer (`opt:17`: maximize $x^4(13-x)^3$ on $(0,13)$, certified $x^* = 52/7$) likewise requires `>3x` fewer metered operations with the frozen concept.
