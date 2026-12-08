# System Architecture: CrossSignal Research Platform

**Document Version:** 1.0.0 (Phase 1 Foundation)  
**Status:** Architecture Blueprint & Boundary Definition  
**Target Environment:** Google AI Studio Full-Stack Runtime (Vite + React + Express) & Research ML Pipeline

---

## 1. System Overview & Architectural Principles

CrossSignal is engineered as a dual-tier scientific platform:
1. **The Core Research Pipeline:** Mathematical signal extraction, deterministic unit segmentation, robust within-response normalization, feature engineering ($B$ and $R$), lightweight detector training, rigorous calibration, and paired bootstrap statistical testing.
2. **The Research Workbench & Audit Interface:** A full-stack web application hosted on Node.js/Express (port 3000) and React/TypeScript that allows researchers to inspect individual generations, trace unit-level signal dynamics ($S_t, C_t, T_t$), audit cross-signal conflicts, and review rigorous empirical evaluation matrices without fabricating numbers.

```
+----------------------------------------------------------------------------------------------------+
|                                      RESEARCH WORKBENCH (UI)                                       |
|  - Prompt Submission & Run Inspector            - Signal Dynamics & Conflict Visualizer            |
|  - Matrix Evaluation & Ablation Viewer          - Statistical Hypothesis & Bootstrap Auditor       |
+----------------------------------------------------------------------------------------------------+
                                                   |  REST API / SSE (Server-Sent Events)
+----------------------------------------------------------------------------------------------------+
|                                    BACKEND SERVER (Node.js/Express)                                |
|  - /api/generate : Proxies Gemini API with GEMINI_API_KEY (Server-Side Only)                       |
|  - /api/extract  : Manages deterministic segmentation & signal extraction pipeline                 |
|  - /api/detect   : Evaluates M1-M7 detectors & returns calibrated risk probabilities               |
|  - /api/benchmark: Executes strictly controlled dataset evaluations & bootstrap CIs               |
+----------------------------------------------------------------------------------------------------+
         |                                         |                                  |
+---------------------+                 +------------------------+         +-------------------------+
|  GEMINI GENERATION  |                 |   RESEARCH PERSISTENCE |         |   ML PIPELINE RUNTIME   |
|       ADAPTER       |                 | (Audit Logs & Datasets)|         | (TypeScript / Python)   |
| - Frozen LLM        |                 | - data/samples/*.json  |         | - Semantic Encoder      |
| - 1 call per prompt |                 | - data/units/*.csv     |         | - Log-prob Extractor    |
| - Best-effort logp  |                 | - artifacts/*.joblib   |         | - Statistical Scorers   |
+---------------------+                 +------------------------+         +-------------------------+
```

---

## 2. Module Boundaries & Responsibilities

The system enforces strict decoupling across 11 functional modules:

### Module 1: Gemini Generation Adapter
- **Responsibility:** Accepts user prompt $x$, attaches model configuration (e.g., `temperature=0`, `responseLogprobs=true`), calls `@google/genai` on the backend server, and captures the raw generation output.
- **Strict Invariants:**
  - Exactly one generation call per user submission.
  - Target model parameters remain strictly frozen.
  - Never retries with alternate prompts, never samples multiple branches, and never injects hidden self-verification prompts.
  - Handles API capabilities gracefully: if token log-probabilities are unsupported or rejected by a specific model version, captures the text with an explicit `confidence_available: false` flag and logs the rejection reason.

### Module 2: Response & Metadata Persistence
- **Responsibility:** Persists raw prompt text, generator model identity, timestamp, decoding configuration, full generated text, token usage, and raw candidate metadata into immutable JSON audit records.
- **Audit Requirement:** Every sample possesses a SHA-256 hash of its prompt and generated text, guaranteeing complete lineage reproducibility for evaluation reports.

### Module 3: Sentence / Claim Segmentation
- **Responsibility:** Partitions generated response $y$ into $T$ deterministic units $u_1, \dots, u_T$.
- **Boundary Condition Handling:**
  - $T = 0$: Rejects empty response.
  - $T = 1$: Single-unit response. Adjacent differences ($\Delta U_t = U_t - U_{t-1}$) are undefined; returns zero for directional conflict and flags the sample as a single-unit edge case.
  - $T \ge 2$: Normal multi-unit sequence evaluation.

### Module 4: Semantic Signal Extraction ($S_t$)
- **Implementation File:** `src/server/signals/semantic.ts`
- **Responsibility:** Computes local semantic displacement between adjacent units:
  $$S_t = 1 - \cos(\mathbf{e}_t, \mathbf{e}_{t-1}) \quad \text{for } t \ge 1, \quad S_0 = \text{null}$$
  First sentence unit ($t = 0$) has no predecessor, so its displacement is explicitly `null` (never an invented zero). Single-sentence outputs ($T = 1$) record the absence of transition with `null`.
- **Implementation:** Uses `@google/genai` `embedContent` with the validated text-embedding model (`gemini-embedding-2`, dim 3072). Embedding calls are tracked separately and are strictly not generation calls.

### Module 5: Confidence Signal Extraction ($C_t$)
- **Implementation File:** `src/server/signals/confidence.ts`
- **Responsibility:** Extracts and reconciles genuine token-level generation log-probabilities inside unit $t$.
- **Integrity Rule:**
  - Preserves chosen candidate token log-probabilities and aligns them monotonically to sentence units.
  - Derives `mean_logprob`, `min_logprob`, and `low_confidence_token_ratio`.
  - **If token log-probabilities are absent or unsupported, sets $C_t = \text{null}$ and marks `confidence_available = false`**. Under no circumstances are mock probabilities or synthetic confidence values hallucinated.

### Module 6: Structural Feature Extraction ($T_t$)
- **Responsibility:** Derives surface and syntactic complexity metrics for unit $u_t$:
  - Entity density (ratio of capitalized noun phrase spans to total token count).
  - Numeric density (ratio of numerical tokens/digits to total token count).
  - Vocabulary repetition (1 - type-token ratio).
  - Unit character and word length.

### Module 7: Marginal ($B$) and Relational ($R$) Feature Engineering
- **Responsibility:**
  1. Computes robust standardized sequences $U_t^S, U_t^C, U_t^T$ via within-response median and MAD.
  2. Constructs order-insensitive summaries $B$: means, standard deviations, 90th percentiles, extrema of raw signals, and low-confidence unit rates.
  3. Constructs order-sensitive relational features $R$: pairwise relative mismatch $R_t^{(v)}$, directional conflict rate $R_t^{(d)}$, and high-confidence conflict concentration.

### Module 8: Dataset Ingestion & Label Validation
- **Responsibility:** Loads benchmark datasets (e.g., HaluEval, TruthfulQA, TRIVIA+, AuthenHallu).
- **Leakage Safeguards:**
  - Validates that binary labels $H \in \{0, 1\}$ are constant for all units within any `sample_id`.
  - Enforces sample/question-level splitting so that no paraphrases or sentences from the same sample cross into test sets.
  - Ingests controlled label-noise injections ($\eta \in [0.05, 0.30]$) strictly for stress-testing detectors.

### Module 9: Detector Training and Inference
- **Responsibility:** Fits and scores candidate detector architectures:
  - $M_1$: Confidence-only ($C$).
  - $M_2$: Semantic-dynamics-only ($S$).
  - $M_3$: Structural-only ($T$).
  - $M_4$: Marginal fusion ($B$).
  - $M_5$: Relational-only ($R$).
  - $M_6$: Marginal + Relational fusion ($B + R$).
  - $M_7$: $B + R$ with post-hoc probability calibration.
- **Classifiers:** Balanced Logistic Regression, Random Forest, or Gradient Boosting, with explicit missing-value handling.

### Module 10: Statistical Evaluation & Calibration
- **Responsibility:**
  - Computes held-out log-loss reduction $\Delta \text{LL} = \text{LL}(M_4) - \text{LL}(M_6)$.
  - Performs paired bootstrap resampling (1,000+ iterations) to compute 95% confidence intervals on $\Delta \text{LL}$, $\Delta \text{AUROC}$, $\Delta \text{AUPRC}$, $\Delta \text{ECE}$, and $\Delta \text{Brier}$.
  - Conducts permutation tests that randomly shuffle $R$ while preserving $B$.
  - Fits Platt scaling or isotonic regression calibrators strictly on validation folds and applies them to untouched test folds.
  - Subsets the high-confidence cohort $\mathcal{C}_{\text{HC}}$ for dedicated error auditing.

### Module 11: Visualization & Research Reporting
- **Responsibility:** Interactive UI views:
  - Single-generation signal trace viewer (showing temporal lines for $U_t^S, U_t^C, U_t^T$ and conflict spikes).
  - Comprehensive ablation leaderboard ($M_1$ through $M_7$).
  - Reliability diagrams (ECE curves) and selective prediction risk-coverage curves.
  - Explicit research status banners clearly stating: *"Pre-experimental prototype / Synthetic data only. No validated performance claimed without empirical benchmark execution."*

---

## 3. Data Flow & Interface Contracts

```
[User Prompt x]
      |
      v (Module 1)
[Target LLM: Frozen 1-Pass] ---> Raw Candidate Output + Logprobs (if available)
      |
      v (Module 2)
[Audit Record JSON: Prompt hash, text hash, parameters]
      |
      v (Module 3)
[Sentence Splitter] ---> Units u_1, ..., u_T
      |
      +------------------------+------------------------+
      | (Module 4)             | (Module 5)             | (Module 6)
      v                        v                        v
[Semantic Signal S_t]     [Confidence C_t]        [Structural T_t]
      |                        |                        |
      +------------------------+------------------------+
                               |
                               v (Module 7)
                  [Within-Response Normalization]
                     U_t^S, U_t^C, U_t^T (via Median/MAD)
                               |
            +------------------+------------------+
            |                                     |
            v                                     v
  [Marginal Summary B]                  [Relational Structure R]
  - mean(raw), std(raw)                 - Pairwise Mismatch R_t^(v)
  - q90(raw), min/max                   - Directional Conflict R_t^(d)
  - low_conf_rate                       - High-Conf Disagreement
            |                                     |
            +------------------+------------------+
                               |
                               v (Module 9 & 10)
                 [Detectors M1-M7 & Calibrator]
                               |
                               v
            [Risk Score P(H=1|B,R), Calibrated Probability,
             Selective Action (Accept / Verify / Abstain),
             Paired Bootstrap CIs & Audit Record]
```

---

## 4. Runtime Boundaries & Environment Constraints

### 4.1 Node.js / TypeScript vs. Python Separation
- **Runtime Environment:** Google AI Studio runs a Node.js 22+ / Vite dev environment with Express on port 3000.
- **Full-Stack Strategy:**
  - The production application runs an Express server (`server.ts`) that mounts Vite middlewares in development.
  - Server routes (`/api/*`) handle Gemini generation requests using the official `@google/genai` TypeScript SDK.
  - Feature extraction and statistical scoring ($B$ and $R$, logistic regression, isotonic calibration, bootstrap resampling) are implemented natively in TypeScript on the server for seamless, zero-friction execution within the AI Studio container.
  - A parallel, stand-alone Python reference pipeline (`src/*.py`) is maintained with exact mathematical parity to allow external batch training on massive scientific benchmarks (e.g. TRIVIA+, AuthenHallu) in high-performance GPU/cluster environments.

### 4.2 Security & Credential Isolation
- `GEMINI_API_KEY` is injected as a server-side environment variable.
- Under **no circumstances** is `GEMINI_API_KEY` sent to the client browser, exposed in Vite client environment variables (`VITE_*`), or included in network payloads.
- All Gemini API invocations are strictly brokered through `/api/generate` or `/api/evaluate`.

---

## 5. Failure Mode & Edge Case Strategy

1. **Missing Token Log-Probabilities:**
   - If `@google/genai` returns responses without logprobs, CrossSignal records `confidence_available: false`.
   - The UI and evaluation pipeline explicitly display a missing-capability badge and route the sample to the marginal/relational ablation arms that do not depend on $C_t$, preventing deceptive zero-fills.
2. **Short Responses ($T \le 2$ units):**
   - For single-sentence outputs ($T = 1$), within-response MAD is zero.
   - The robust standardizer uses $\epsilon = 10^{-8}$ in the denominator to avoid division by zero.
   - Relational directional conflict is defined as 0.0, and the sample is tagged as `single_unit_degenerate`.
3. **Severe Class Imbalance:**
   - Detectors employ `class_weight='balanced'` in logistic regression and evaluate AUPRC and Brier score alongside AUROC to avoid misleading optimistic accuracy figures.
4. **Permutation Control Failure:**
   - If permuting $R$ across samples fails to diminish detector performance relative to $M_4$, the system flags that the relational feature is acting merely as an unorganized scalar confound rather than an order-sensitive sequence indicator.
