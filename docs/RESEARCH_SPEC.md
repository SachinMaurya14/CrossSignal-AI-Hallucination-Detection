# Research Specification: Cross-Signal Temporal Relations for Single-Pass Hallucination Detection

**Document Version:** 1.0.0 (Phase 1 Foundation)  
**Status:** Pre-Experimental Research Specification  
**Principal Investigator / Architect:** Senior Research Engineer & Scientific Software Architect  
**Review Target:** Technical Review by AI/ML Researchers (Google DeepMind / Academic Rigor Standard)

---

## 1. Research Question and Foundational Premise

Can order-sensitive cross-signal relational features improve single-pass hallucination detection in frozen Large Language Models (LLMs) beyond order-insensitive marginal summaries?

### 1.1 Formal Mathematical Formulation
Let a frozen target language model receive prompt $x$ and generate exactly one response $y = (y_1, y_2, \dots, y_K)$ consisting of $K$ tokens. The response is partitioned into $T$ deterministic sentence or claim units $t \in \{1, \dots, T\}$.

At each unit $t$, three observable signal families are measured:
1. **Semantic Dynamics Signal ($S_t \in \mathbb{R}$):** Local directional semantic displacement of unit $t$ relative to prior units in representation space (e.g., $1 - \cos(\mathbf{e}_t, \mathbf{e}_{t-1})$ via a frozen embedding encoder). $S_t$ is an observable geometry/dynamics proxy, strictly not an oracle of factual ground truth.
2. **Token-Confidence Dynamics Signal ($C_t \in \mathbb{R}$):** Summary of token generation uncertainty within unit $t$ (e.g., mean token log-probability, minimum log-probability, or entropy under the target generator). If the target generation API does not provide genuine token probabilities, $C_t$ is recorded as unavailable/missing; it is never synthesized.
3. **Structural Dynamics Signal ($T_t \in \mathbb{R}$):** Textual structure and complexity density within unit $t$ (e.g., entity count density, numerical token density, vocabulary repetition rate).

We denote the unit-level observable vector by:
$$Z_t = (S_t, C_t, T_t) \quad \text{for } t = 1, \dots, T$$

We construct two distinct response-level feature representations:
- **Marginal / Order-Insensitive Summary ($B$):**
  $$B = \phi(Z_1, \dots, Z_T)$$
  where $\phi$ maps the multiset $\{Z_t\}_{t=1}^T$ to statistical summaries invariant to permutation of unit indices (means, standard deviations, 90th percentiles, extrema, and overall signal rates).
- **Relational / Order-Sensitive Structure ($R$):**
  $$R = \psi(Z_1, \dots, Z_T)$$
  where $\psi$ explicitly depends on the temporal sequence ordering and cross-signal interactions: within-response robust scale normalization, cross-signal relative value mismatch $R_t^{(v)}$, and adjacent-unit directional conflict $R_t^{(d)}$.

Let $H \in \{0, 1\}$ denote the binary ground-truth factual status of the response, where:
- $H = 1$: The response contains an unsupported, fabricated, or factually false claim (Hallucination).
- $H = 0$: The response is factually supported and correct with respect to reference ground truth (Correct).

### 1.2 Core Research Hypothesis
The core scientific hypothesis is:
$$I(H; R \mid B) > 0$$

In information-theoretic terms, conditioning on the order-sensitive cross-signal relational features $R$ strictly reduces the uncertainty of the hallucination indicator $H$ beyond what is explained by order-insensitive marginal summaries $B$:
$$I(H; R \mid B) = \mathcal{H}(H \mid B) - \mathcal{H}(H \mid B, R) > 0$$

Equivalently, under a proper scoring rule (such as negative log-likelihood / log-loss) evaluated on held-out samples with Bayes-optimal predictive distributions $p_0 = P(H \mid B)$ and $p_1 = P(H \mid B, R)$:
$$\Delta \text{LL} = \mathbb{E}[\text{LL}(p_0) - \text{LL}(p_1)] > 0$$

**Epistemic Stance:** This is an unverified hypothesis. It must not be asserted as fact, novel breakthrough, or superior mechanism prior to execution of controlled empirical trials.

---

## 2. Novelty Boundary and Related Work (2024–2026 Literature)

The contribution of CrossSignal is specifically delimited against the active research landscape as of late 2026:

| Literature Area & Key References | Established State of the Art | Novelty Gap Targeted by CrossSignal |
| :--- | :--- | :--- |
| **Sampling-based Semantic Uncertainty**<br>(Farquhar et al., *Nature* 2024 [1]) | Semantic entropy clusters multiple stochastic generations ($k \ge 5$ or $10$). High quality, but prohibitive computational footprint and latency. | **Zero repeated sampling.** Strict single-pass constraint. No stochastic multi-sample generation. |
| **Single-Sample Geometric / OOD Detection**<br>(Liu et al., *ICML* 2026 [2]; Chen et al., *ICLR* 2024 INSIDE [12]; Mitchell et al., *ICML* 2023 DetectGPT [13]) | Uses internal hidden states, covariance eigenvalues (EigenScore), or probability curvature. | **Observable cross-signal temporal relations**, not geometric representation manifolds or internal weights alone. |
| **Confidence Time Series**<br>(Shapiro, Taneja, & Goel, HALT, *arXiv* 2026 [3]) | Models top-k token log-probabilities over time via GRU / sequence models. Establishes that temporal confidence dynamics is already known. | Confidence dynamics alone is not claimed as novel. We test **joint relational dynamics across heterogeneous signals** ($S, C, T$). |
| **Attention Divergence & Internal Probing**<br>(van Dijk, *ACL SRW* 2026 [4]; Ghassabi et al., *arXiv* 2026 [11]) | Probes attention distribution KL divergences or adds uncertainty heads to frozen backbones. Requires model weight access. | **Black-box / output-observable level signals** at a shared sentence unit, without modifying model layers or requiring internal attention tensors. |
| **Multimodal & Complementary Signal Fusion**<br>(Pawar et al., *arXiv* 2026 [5]; CEBaG, *MICCAI* 2026 [6]) | Combines semantic uncertainty and token uncertainty via supervised classifiers. Establishes that naive multi-signal fusion is already known. | **Formal separation of marginal summaries $B$ from relational features $R$**, testing specifically for $I(H; R \mid B) > 0$. |
| **Martingale Theory in LLM Beliefs**<br>(Kim et al., *ICML* 2026 [7]; Li et al., *EACL* 2026 [8]) | Applies Doob decomposition, optional stopping, and Martingales to decoding and belief drift. | **Negative claim enforcement:** Martingale drift is strictly an optional statistical null model for sequence fluctuations, **not an equivalence theorem for factual truth**. |
| **Evaluation Realism & Benchmark Stress**<br>(Chen et al., TRIVIA+, *ACL* 2026 [14]; Ren et al., AuthenHallu, *LREC* 2026 [15]) | Demonstrates that realistic label noise, authentic human interactions, and long context cause severe detector degradation. | Evaluating $R$ under **controlled label noise ($\eta$) and model/domain shifts**, testing whether relational features are robust or brittle. |

### 2.1 What CrossSignal Does NOT Claim
1. **No Claim of Geometric / OOD Primitive Novelty:** Curvature, eigenvalues, and manifold distances are already established in prior literature.
2. **No Claim of General Multi-Signal Fusion Novelty:** Combining embeddings, token log-probs, and string length into an XGBoost classifier is standard practice.
3. **No Claim that Stochastic Drift Implies Hallucination:** A Martingale difference sequence $D_t$ satisfying $\mathbb{E}[D_t \mid \mathcal{F}_{t-1}] = 0$ is a mathematical formulation of a null process. A deviation from the null does not prove factual error.
4. **No Claim of Causal Generation Mechanism:** If $R$ correlates with $H$, it is an observational statistical association. It does not prove that confidence "causes" fabrications or that semantic drift "forces" errors.

---

## 3. Mathematical Definitions & Relational Signal Extraction

### 3.1 Unit Segmentation
A generated text $y$ is split into $T$ units via a deterministic sentence segmenter:
$$y \to (u_1, u_2, \dots, u_T)$$
If $T = 1$, adjacent-unit relational dynamics are degenerate; boundary conditions are explicitly defined.

### 3.2 Robust Within-Response Normalization
To prevent disparate signal magnitudes from distorting cross-signal comparisons, each sequence $X \in \{S, C, T\}$ across $t \in \{1, \dots, T\}$ is standardized using sample median and Median Absolute Deviation (MAD):
$$U_t^X = \frac{X_t - \text{median}(X)}{1.4826 \cdot \text{MAD}(X) + \epsilon}$$
where $\text{MAD}(X) = \text{median}(|X - \text{median}(X)|)$ and $\epsilon = 10^{-8}$.

**Proposition 1 (Scale-Invariance):**  
Let $X' = aX + b$ with $a > 0$ and $\epsilon = 0$. Because $\text{median}(aX + b) = a \cdot \text{median}(X) + b$ and $\text{MAD}(aX + b) = a \cdot \text{MAD}(X)$, it follows that:
$$U_t^{X'} = \frac{(a X_t + b) - (a \cdot \text{median}(X) + b)}{1.4826 \cdot a \cdot \text{MAD}(X)} = \frac{a(X_t - \text{median}(X))}{1.4826 \cdot a \cdot \text{MAD}(X)} = U_t^X$$
*Scope of Guarantee:* This establishes invariance to positive affine rescaling of an individual signal within a response. It does not confer domain invariance or shift invariance across distinct tasks.

### 3.3 Cross-Signal Relative Mismatch
At each unit $t$, pairwise discrepancy among standardized signals is measured via bounded relative distance:
$$d(a, b) = \frac{|a - b|}{|a| + |b| + \epsilon}$$
$$R_t^{(v)} = \frac{1}{3} \left[ d(U_t^S, U_t^C) + d(U_t^C, U_t^T) + d(U_t^T, U_t^S) \right]$$
$R_t^{(v)} \in [0, 1]$ represents scale discrepancy across the three observable views at step $t$.

### 3.4 Directional Conflict
Let $\Delta U_t^X = U_t^X - U_{t-1}^X$ for $t \ge 2$. Across pairs $(i, j) \in \{(S,C), (C,T), (T,S)\}$:
$$R_t^{(d)} = \frac{1}{3} \sum_{i < j} \mathbf{1}\left( \Delta U_t^i \cdot \Delta U_t^j < 0 \right)$$
$R_t^{(d)}$ captures whether observable signals move in opposing directions from step $t-1$ to step $t$.

### 3.5 Composite Relational Features ($R$)
For unit $t \ge 2$:
$$R_t = R_t^{(v)} + \lambda R_t^{(d)} \quad (\text{default } \lambda = 1.0)$$
The sample-level relational feature vector $R_{\text{vec}}$ aggregates:
$$R_{\text{vec}} = \left[ \text{mean}(R_t), \, \text{median}(R_t), \, q_{90}(R_t), \, \max(R_t), \, \text{mean}(R_t^{(d)}), \, q_{90}(R_t^{(d)}), \, \text{HC-Conflict-Rate} \right]$$
where $\text{HC-Conflict-Rate}$ measures the proportion of units where confidence is high ($C_t \ge q_{75}(C)$) while semantic or structural dynamics collapse ($S_t \le q_{50}(S) \lor T_t \le q_{50}(T)$).

---

## 4. Scope, Assumptions, and Non-Negotiable Constraints

1. **Frozen Target LLM:** The generator (e.g. Gemini) receives prompt $x$ and generates output $y$. Zero weights are updated.
2. **Single-Pass Inference:** Exactly one generation pass per prompt. No multi-sample clustering, no Monte Carlo dropout, no back-and-forth self-verification dialogs.
3. **No External Verifiers in Detector Loop:** The detector does not query Google Search, Wikipedia, or a secondary verification LLM to fact-check statements.
4. **Zero Fabrication:** Never synthesize token log-probabilities when the API returns none. If logprobs are absent, record `confidence_available = false` and analyze as a documented missing-signal arm. Never generate mock benchmark scores.
5. **Separation of Detector Training:** The target generator is frozen. A separate lightweight detector (e.g., Logistic Regression or Tree Ensemble) may be trained on strictly labelled historical responses.
6. **Strict Split Integrity:** Splits must be grouped by sample/question ID. Never allow unit rows from the same prompt/response to appear in both training and test partitions.

---

## 5. Research Questions & Falsifiable Outcomes

### RQ1: Incremental Conditional Information
- **Question:** Does $R$ provide incremental predictive power beyond marginal feature set $B$?
- **Test:** Compare held-out log-loss $\text{LL}(M_4)$ vs $\text{LL}(M_6)$, where $M_4 = P(H \mid B)$ and $M_6 = P(H \mid B, R)$.
- **Falsification Criterion:** If paired bootstrap $\Delta \text{LL} = \text{LL}(M_4) - \text{LL}(M_6) \le 0$ within 95% confidence intervals, or if the gain vanishes under permutation of $R$ relative to $B$, **reject the relational hypothesis**.

### RQ2: High-Confidence Hallucination Detection
- **Question:** Is relational information specifically predictive when token confidence is high but the answer is factually false?
- **Cohort:** $\mathcal{C}_{\text{HC}} = \{ i : H_i = 1 \text{ and } C_i \ge q_{\text{HC}} \}$, where $q_{\text{HC}}$ is the 75th percentile of validation confidence.
- **Falsification Criterion:** If AUROC or AUPRC of $M_6$ on $\mathcal{C}_{\text{HC}}$ does not statistically exceed $M_4$ ($p > 0.05$ via paired bootstrap), **reject the claim that relational dynamics solves confident hallucinations**.

### RQ3: Out-of-Distribution (OOD) Domain & Generator Generalization
- **Question:** Does the relational representation degrade less than marginal representations under generator shift (Model A $\to$ Model B) or domain shift (Domain X $\to$ Domain Y)?
- **Metric:** Degradation gap $G = \text{Metric}_{\text{ID}} - \text{Metric}_{\text{OOD}}$.
- **Falsification Criterion:** If $G(M_6) \ge G(M_4)$, then relational features do not improve transfer robustness; report mixed/negative findings transparently.

### RQ4: Robustness Under Controlled Label Noise
- **Question:** Does detector performance degrade gracefully under realistic, sample-dependent label corruption $\eta \in [0, 0.30]$?
- **Falsification Criterion:** If the degradation curve slope of $M_6$ is steeper than $M_4$, the relational representation is hypersensitive to benchmark noise.

---

## 6. Pre-Registered Decision Rules Summary

The study enforces symmetric scientific reporting:
- **Supported:** $M_6$ beats $M_4$ on held-out log-loss ($p < 0.05$), survives permutation testing, and improves $\mathcal{C}_{\text{HC}}$ detection.
- **Mixed / Narrowed:** $M_6$ improves in-distribution metrics but fails under generator shift or long-context label noise.
- **Rejected:** $\Delta \text{LL} \le 0$, or identical performance between $M_4$ and $M_6$ under rigorous bootstrap testing.
