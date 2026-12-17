# NAGI-TKF Multilinear Tensor Geometry Discoveries (Theorems A-T)

All twenty theorems below are backed by executable, pure-stdlib, zero-float, zero-solver exact rational and integer verifiers in `src/nagi_tkf/tensor_*.py`, cross-checked by unit tests in `tests/test_tensor_*.py`, compiled into `docs/NAGI-TKF-COMPENDIUM.tex`, and grounded via zero-copy `MmapTKF` anchors in `examples/openai-sac-atg.ntkf`, `examples/nagi-npt-cqa.ntkf`, and `examples/nagi-tkf-discoveries.ntkf`.

Modular reductions over $\mathbb{F}_p$ enforce strict $p$-integrality of every factor entry prior to contraction (preventing denominator-cancellation forgery).

---

## 1. Sparse Binary Thresholds, Koszul Flattenings, and Characteristic Jumps (`tensor_geometry.py`, `tensor_deformations.py`)

CLI: `python tkf.py tensor-geometry` and `python tkf.py tensor-deformations`

| Theorem | Statement Summary | Exact Certified Witness |
|---|---|---|
| **A** | **$3 \times 3 \times 3$ Rank-1 Slice Obstruction:** If any mode-0 slice $B_a$ has rank $\le 1$, then $\dim \ker K_1(T) \ge 1$ and $\det(K_1(T)) = 0$, obstructing Koszul border-rank lower bound $5$. | Block-antisymmetric $9 \times 9$ Koszul kernel check. |
| **B** | **Unique 6-Sparse $S_3^3$ Orbit Collapse:** Across all `324` canonical 6-sparse supports in $\{0,1\}^{3 \times 3 \times 3}$, `0/324` reach Koszul lower bound $5$; full-support orbits collapse under $S_3^3$ to $T_6^+$ ($R_{\mathbb{Q}} = 4$). | Exhaustive 324-support exact rational $K_1$ classification. |
| **C** | **Opposite Characteristic-2 Jumps ($T_6^+$ vs $T_6^\pm$):** $T_6^\pm$ has $\det(K_1) = +2$ ($\mathcal{B} = \{2\}$, $R_{\mathbb{Q}} = \underline{R}_{\mathbb{Q}} = 5$) while $R_{\mathbb{Q}}(T_6^+) = 4$. Over $\mathbb{F}_2$, both coincide and jump oppositely to $R_{\mathbb{F}_2} = 5 > 4 = \underline{R}_{\mathbb{F}_2}$. | 4-term $\mathbb{Z}[1/2]$ Hadamard CP cert + $9 \times 9$ minor $\det = +2$ + exhaustive $\mathbb{F}_2$ search. |
| **D** | **Sharp Unimodular Binary Threshold $T_7^*$:** The sharp sparsity floor for an unsigned binary $3 \times 3 \times 3$ tensor to attain $\underline{R}_{\mathbb{K}} \ge 5$ over every field is $\operatorname{nnz} = 7$. | Explicit $9 \times 9$ pivot minor $\det(K_1(T_7^*)) = -1$. |
| **E** | **Unimodular $\langle 2,2,2\rangle$ Koszul $16 \times 16$ & Quantization Secant Escape:** $\langle 2,2,2\rangle$ admits a unimodular $16 \times 16$ $K_1$ minor ($\underline{R}_{\mathbb{K}} \ge 6$ in all characteristics), quantifying secant escape under low-bit integer quantization. | Exact $16 \times 16$ integer minor inverse in $24 \times 16$ $K_1$. |
| **F** | **Characteristic-2 Phase Transition ($\operatorname{per}_3$ vs $\det_3$):** $T_6^+ \cong \operatorname{per}_3$ admits a universal $\mathbb{Z}[\varepsilon]$ border-rank-4 cert ($e=3$) in all characteristics, while Fiber-Cardinality-$\le 2$ proves $R_{\overline{\mathbb{F}}_2}(\operatorname{per}_3) = 5 > 4 = \underline{R}_{\overline{\mathbb{F}}_2}(\operatorname{per}_3)$. | Exact $\mathbb{Z}[\varepsilon]$ border CP + all `1,365` 4-spaces in $\mathbb{P}^5(\mathbb{F}_4)$. |
| **G** | **Universal Koszul Sparsity Floor:** Full column rank of $K_p(T)$ on $n_a \times n_b \times n_c$ requires $\operatorname{nnz}(T) \ge (p+1) n_b$ (and $\operatorname{nnz}(T) \ge (n_a - p) n_c$ for full row rank), with exact zero-column/row counts from fiber supports. | Exact exterior incidence counting verified across `400/400` sparse instances. |
| **H** | **$5 \times 5 \times 5$ Saturation $T_{15}^*$:** Saturates Theorem G at $\operatorname{nnz} = 15$ with deterministic $50 \times 50$ peeling-monomial $\det(K_2) = +1$, certifying $\underline{R}_{\mathbb{K}}(T_{15}^*) \ge 9$ over every field and toric rescaling. | Exact $50 \times 50$ peeling-monomial determinant $+1$ over $\mathbb{Z}$. |
| **I** | **Characteristic-Free $CW_q$ Border Rank:** Coppersmith-Winograd $CW_q$ admits a characteristic-free $\mathbb{Z}[\varepsilon]$ ($e=5$) border-rank-$(q+2)$ cert for every $q \ge 1$ with transitive restriction composition. | Exact polynomial contraction in $\mathbb{Z}[\varepsilon]$ + non-degeneration chain. |
| **J** | **Collinear HN/IQS $p$-Adic Loss Verifier:** Zero-solver $p$-primitive block verifier certifying $d_p(T_C(q, t)) = \frac{q-2}{q}\operatorname{ord}_p(t)$ on the middle mode $C$ and $0$ on outer modes $A, B$. | Exact $p$-adic valuation accounting with $\min v_p = 0$ enforcement. |

---

## 2. Koszul Axis Detection and Non-Collinear Triangle Rigidity (`tensor_triangle.py`)

CLI: `python tkf.py tensor-triangle`

| Theorem | Statement Summary | Exact Certified Witness |
|---|---|---|
| **K** | **Closed-Form $K_1$ Axis Detection & Rank Gap on $T_C(q, t)$:** Koszul $K_1$ ranks equal $q^2 - q + 1$ (mode A), $q^2 - 2$ unimodular (mode B, $\underline{R} \ge q+1$), and $q(q+1)/2$ at $p \mid t$ jumping by $+\binom{q-1}{2}$ at $p \nmid t$ (mode C). With $(2q-2)$-term $\mathbb{Z}[\varepsilon]$ certs and Kronecker pencil normal form, $R_{\mathbb{K}}(T_C(3, t)) = 5 > 4 = \underline{R}_{\mathbb{K}}(T_C(3, t))$ for $t \ne 0$, collapsing to $4$ at $p \mid t$. | Exact Koszul minors, $(2q-2)$-term $\mathbb{Z}[\varepsilon]$ border certs, Kronecker Jordan block. |
| **L** | **Collinear $d=2$ IQS Blindness vs Non-Collinear Triangle Rigidity:** Collinear $6 \times 6$ IQS invariants are unimodularly blind across all 3 axes on $\operatorname{per}_3$, $\det_3$, and $\operatorname{per}_3(2)$ despite 3-way Koszul separation at $p=2$. Non-collinear triangle geometry is certified via `verify_triangle_edge_matmul_cert` enforcing strict triangle inequality and $p$-primitivity (unforgeability via de Groote $\operatorname{Aut}(\langle u,v,w\rangle)$). | Exact $6 \times 6$ unimodular minors + zero-solver edge-matmul rigidity verifier. |

---

## 3. Higher-Order Tensors, Reshaped Koszul, and Certified Knowledge Store (`tensor_higher.py`, `tensor_knowledge_bridge.py`)

CLI: `python tkf.py tensor-higher`, `python tkf.py tensor-bridge`, `python tkf.py l4-discover`

| Theorem | Statement Summary | Exact Certified Witness |
|---|---|---|
| **M** | **$W_3^{\otimes 2}$ Universal Lower Bound & Char-2 Rank Jump $7 \to 8$:** Under $W_3^{\otimes 2} = e_{300}+e_{030}+e_{003}+\operatorname{per}_3$, 3-step substitution yields a strictly block-lower-triangular $8 \times 8$ symbolic Koszul minor of constant $\det \equiv -1$ in $\mathbb{Z}[\alpha_0,\dots,\gamma_2]$, proving $R_{\mathbb{K}} \ge 7$ over all fields. $R_{\mathbb{Q}} = 7 < 8 = R_{\mathbb{F}_2}$ alongside universal border rank $4$. | All `64/64` symbolic minor entries + exhaustive `128/128` $\mathbb{F}_2^7$ reductions (`8,064` 4-spaces). |
| **N** | **Order-4 Bipartite Flattening Rigidity:** Certifies crossing-cut unimodular $16 \times 16$ ($R = \underline{R} = 16$) vs adjacent-cut rank $4$ on $C_4(2)$, unimodular `cor:C6` contractions ($\det = -1, +1, -1$), unimodular $6 \times 6$ minors on $\operatorname{per}_4$/$\det_4$, and exact border rank $2$ on $W_4$. | Zero-solver $O(s^3)$ order-4 bipartite minor-inverse verifier. |
| **O** | **Order-4 Mode-Merged Koszul $K_1$ ($\operatorname{per}_4$ vs $\det_4$):** Reshaping $(4,4,4,4) \to (4,16,4)$ gives a $24 \times 64$ $K_1$ flattening (divisor $3$) beating bipartite bound $6$: $\operatorname{per}_4$ has unimodular $20 \times 20$ minor ($\underline{R}_{\mathbb{K}} \ge 7$, 8-term $\mathbb{Z}[1/8]$ Glynn CP & $\mathbb{Z}[\varepsilon]$ border CP); $\det_4$ has full rank $24/24$ with $\det = +16 = 2^4$ ($\underline{R}_{\mathbb{K}} \ge 8$ for $\operatorname{char} \ne 2$, $\mathcal{B} = \{2\}$), dropping $24 \to 20$ at $p=2$. | Exact rational minor inversion + 8-term Glynn CP & $\mathbb{Z}[\varepsilon]$ contractions. |
| **P** | **Zero-Trust `TensorKnowledgeStore` & Automated L4 Discovery:** Scratch-reverified, recursively immutable, zero-float store with constructive rules (`compose_restrictions`, `transfer_cp_upper_bound`, `transfer_border_cp_upper_bound`, same-order `deduce_non_degeneration`) and iterative L4 discovery loop (`run_l4_discovery_loop`) discovering cross-family results including $CW_4 \not\trianglerighteq V_3$. | Content-addressed snapshot verification + hostile mutation/JSON/cross-order rejection suite. |

---

## 4. Universal Metric Tensors $U_n, V_n$, Border Apolarity, and Complexity Frontier (`tensor_universal.py`, `tensor_tradeoffs.py`)

CLI: `python tkf.py tensor-universal` and `python tkf.py tensor-tradeoffs`
Optional companion numeric reconstruction tool (requires `mpmath >= 1.2`, outside the stdlib core): `tools/metric_universal.py`. Note that $U_n$ and $V_n$ are universal metric-reconstruction tensors, not a binary knowledge serializer.

| Theorem | Statement Summary | Exact Certified Witness |
|---|---|---|
| **Q** | **Order-$n$ $(1,\dots,1)$-Border Apolarity & Prime-Selective Edge Deletion on $V_n, U_n$:** For $n \ge 3$ and $m = \binom{n}{2}$, third-mode edge coupling forces $\dim W_{1\dots 1}(V_n) = 1 + m < m + n = D$ and $\dim W_{1\dots 1}(U_n) = 9 + 2m < D$ outside $\mathcal{B} = \{2, q_0, \dots, q_m\}$, certifying $\underline{R}_{\overline{\mathbb{K}}}(V_n) \ge m + n + 1$ and $\underline{R}_{\overline{\mathbb{K}}}(U_n) \ge D + 1$. On $V_3$, both Koszul $K_1$ and $K_2$ give only `6`, whereas $\dim W_{111}(V_3) = 4 < 6$ proves exact $\underline{R} = R = 7$ (and $\underline{R} = R = 6$ for $E_3 = V_3 \bmod 3$ in all chars). Mod $q_k$ selectively deletes only edge $k$. | Sparse column-compressed order-$n$ apolarity verifier (no dense $D^n$ blowup) + positive control `<3>`. |
| **R** | **Zero-Float Cumulant Cancellation, Chebyshev/Vandermonde Exactness & Bloom Twins:** On $U_n$, scalar block $(8 \text{ at } +1, 1 \text{ at } -2)$ cancels the third raw moment, forcing $Z = 6/u$ and $B W^2 - 3 u A W - u^3 = 0$. Squared-node Vandermonde and Chebyshev $p=2$ bases have non-vanishing integer determinants. Bloom's homometric twins $A = \{0,1,4,10,12,17\}$ and $B = \{0,1,8,11,13,17\}$ share all 15 distances yet separate at pair $k=2=(0,2)$ tagged by $q_2 = 7$. | Exact rational / Bareiss integer verifiers + exact Bloom disambiguation. |
| **S** | **Universal Smith-Partition Complexity Frontier & $(n+1)$-Entry Sharpness:** Any fixed order-$n$ integer tensor with $s$ nonzeros of magnitude $\le C$ obeys multiplicative Hadamard-Smith budget $2^r \prod d_j \le \prod_{x\ne 0}(2|x|)$ and Euler partition bound $N(B) \le \exp(\pi\sqrt{2B/3})$: single-prime ($p=2$) labeled reconstruction forces $B \ge 0.07302\,n^2$ (`N(1024) = 1,593,246,994,423,919,853,229,575,685,224,004`, forcing `>= 106,789` collisions at $n=s=C=128$); $q$-prime adaptive queries force $B = \Omega(n^2 \ln(q+1)/q)$. Matching $(n+1)$-entry tensors achieve 100% two-site separation across $1 \le q \le n-1$. | Exact integer partition DP + self-certifying stdlib integer SNF ($U A V = D$, $|\det U| = |\det V| = 1$) + exhaustive subset checks. |
| **T** | **Sharp Pairwise-Edge Dichotomy (Generic $3n-6$ Trilateration vs Reflection Obstruction):** (1) On generic placements (3 non-collinear anchors), $G_n = K_3 \cup K_{3,n-3}$ has $3n-6$ edges ($\operatorname{nnz}(V_{G_n}) = 6n-11 = O(n)$) and recovers all $\binom{n}{2}$ squared distances exactly. (2) On arbitrary planar placements, any graph with $\delta(G) \le n-3$ (including every $3n-6$ graph for $n \ge 7$) admits an asymmetric reflection of a minimum-degree vertex yielding two strictly pairwise-distinct placements with identical convex hull ($W$) and identical lengths on every edge of $G$, yet distinct distance multisets; hence universal pairwise reconstruction requires $\delta(G) \ge n-2$ ($|E| = \Omega(n^2)$) even with unbounded weights and all primes. | Exact rational trilateration + Andrew convex-hull and edge-equality reflection certificates. |
