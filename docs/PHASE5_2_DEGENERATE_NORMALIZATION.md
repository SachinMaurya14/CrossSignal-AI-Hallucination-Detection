# Phase 5.2: Degenerate Normalization & Short-Response Relational Features

**Document Version:** 1.0.0 (Phase 5.2 Implementation Complete)  
**Status:** Verified Offline (67/67 Tests Passing)  
**System:** CrossSignal Research Platform  
**Target Review:** Scientific Software Engineering Audit (Google DeepMind / Senior ML Researchers)  

---

## 1. Problem Statement & Root Cause Analysis

### 1.1 Observed Anomaly
In the Single-Pass Signal Analyzer, analyzing a short two-sentence response with missing confidence exhibited the following artifacts:
1. $S_0$ was correctly displayed as `null` (boundary condition: no predecessor for the first sentence).
2. $S_1$ had a valid raw semantic displacement (e.g. $S_1 = 0.4200$).
3. The standardized semantic signal was displayed as $U_{S,1} = 0.00$.
4. A pairwise relational mismatch of $1.00$ was displayed for unit 1, accompanied by a mismatch distance visualizer.

### 1.2 Mathematical & Code-Level Root Cause
In `src/server/features.ts`:
1. **Single-Observation Degrees of Freedom Failure ($N=1$):**
   A two-sentence response generates exactly one semantic transition: $S_1 = 1 - \cos(e_0, e_1)$.
   When `robustNormalize([null, S_1])` filtered to valid numbers, `valid = [S_1]`.
   The sample median was $\text{median}([S_1]) = S_1$.
   The Median Absolute Deviation was $\text{MAD} = \text{median}(|S_1 - S_1|) = 0$.
2. **Degenerate Scale Fallback Artifact:**
   Because $\text{MAD} = 0 \le \epsilon$, the previous implementation flagged `isDegenerate = true` and returned $0.0$:
   ```typescript
   if (isDegenerate) return 0.0; // Falsely fabricated a z-score of 0.00
   ```
   This erroneously portrayed a single observation as sitting at the center of an established distribution, when in reality within-response variation is completely undefined for a single point (degrees of freedom $\nu = N - 1 = 0$).
3. **Artificial Relational Distance:**
   With $U_{S,1} = 0.00$ and structural signal $U_{T,1} = 0.67$ (derived from two sentences), the pairwise distance function computed:
   $$d(U_S, U_T) = \frac{|0.00 - 0.67|}{|0.00| + |0.67| + \epsilon} \approx 1.00$$
   This fabricated a maximum mismatch score out of an undefined normalized value.

---

## 2. Corrected Normalization Policy (Phase 5.2)

### 2.1 The Minimum-Observation Policy
Within-response robust standardization using location and scale (Median / MAD) strictly requires at least $N \ge 2$ valid observations:
$$\text{MIN\_OBSERVATIONS\_FOR\_NORMALIZATION} = 2$$

### 2.2 Five Discrete Normalization Statuses
For every signal sequence, the normalization engine distinguishes:

| Status Code | Condition | Returned Values | Mathematical Rationale |
| :--- | :--- | :--- | :--- |
| `VALID` | $N \ge 2$ and $\text{MAD} > \epsilon$ | $(x_i - \text{median}) / (1.4826 \cdot \text{MAD} + \epsilon)$ | Valid estimate of within-response location and scale. |
| `MISSING_SOURCE` | $N = 0$ | all `null` | No source measurements exist (e.g. missing confidence logprobs). |
| `INSUFFICIENT_OBSERVATIONS` | $N = 1$ | all `null` | One point cannot establish variance or scale ($\nu = 0$). |
| `DEGENERATE_SCALE_ZERO_MAD` | $N \ge 2$ and $\text{MAD} \le \epsilon$ | all `null` | Constant signal across units; within-response variance is zero. |
| `INVALID_INPUT` | Non-numeric or NaN values | all `null` | Corrupted input sequence. |

### 2.3 Preservation of Raw Measurements
A normalized value being unavailable (`null`) **never** discards or modifies the raw measurement.
Raw semantic displacements $S_t$, raw structural metrics $T_t$, and raw confidence scores $C_t$ remain fully preserved:
- Inside marginal summaries $B$ (e.g. $B_{\text{semantic\_mean}} = 0.4200$, $\text{valid\_semantic\_transitions} = 1$).
- Inside per-unit records (`raw_semantic`, `raw_structural`, `raw_confidence`).
- In API responses and dataset exports.

---

## 3. Protection of Relational Features ($R$)

### 3.1 Pairwise Mismatch Invariant
Pairwise relative mismatch distance:
$$d(U_1, U_2) = \frac{|U_1 - U_2|}{|U_1| + |U_2| + \epsilon}$$
is evaluated at unit $t$ **strictly if and only if** both contributing signals are validly normalized (`status === 'VALID'`).
- If either signal is `null` (due to boundary conditions, missing confidence, insufficient observations $N < 2$, or zero MAD), $R_{\text{mismatch}, t}$ is strictly `null`.
- The aggregate $R_{\text{mismatch\_mean}}$ is computed across valid pairs only. If $\text{valid\_mismatch\_units} = 0$, the aggregate is strictly `null` with status `INSUFFICIENT_VALID_PAIRS`.
- Denominators are explicitly reported: $\text{valid\_mismatch\_units} / \text{total\_evaluable\_units}$.

### 3.2 Directional Conflict Invariant
Directional conflict $R_t^{(d)}$ compares consecutive changes $\Delta U_S(t) = U_S(t) - U_S(t-1)$ with $\Delta U_T(t) = U_T(t) - U_T(t-1)$.
- Because $U_S[0] = \text{null}$ (boundary unit), the earliest evaluable transition is $t = 2$.
- Directional conflict requires at least 3 sentence units ($T \ge 3$) yielding at least 2 valid semantic transitions ($S_1, S_2$).
- For any response with $T \le 2$ units, directional conflict is strictly `null` with status `INSUFFICIENT_VALID_TRANSITIONS`.

---

## 4. Temporal Alignment Policy

The platform explicitly documents the disparate temporal definitions of the signals:
1. **$S_t$ (Semantic Displacement, $t \ge 1$):** Describes the **transition** from sentence $t-1$ to sentence $t$ ($\Delta_{t-1 \to t}$). Unit $t=0$ has no predecessor and is always `null`.
2. **$T_t$ (Structural Dynamics, $t \ge 0$):** Describes the **static linguistic properties** of sentence unit $t$.
3. **$C_t$ (Token Confidence, $t \ge 0$):** Describes the **static generation certainty** of sentence unit $t$.

### Alignment Convention:
Pairwise mismatch at unit $t$ aligns the transition ending at unit $t$ with the unit properties of unit $t$.
Directional conflict compares the change in transition magnitude ($\Delta U_S$) with the change in unit structure ($\Delta U_T$).
The system never assumes identical temporal meaning between static unit metrics and interval transition metrics.

---

## 5. Verification & Test Suite Results

A dedicated acceptance suite (`test/phase5_2.test.ts`) verifies all 10 required conditions:

| Test Item | Verification | Result |
| :--- | :--- | :--- |
| **1. One Valid Semantic Transition** | Two-sentence response produces null $U_S[1]$ and null $R_{\text{mismatch}}$, preserving raw $S_1 = 0.42$. | **PASSED** |
| **2. All-Null Semantic Transitions** | Produces `MISSING_SOURCE` without NaN or arithmetic exceptions. | **PASSED** |
| **3. Zero-MAD Semantic Signal** | Constant semantic signal produces `DEGENERATE_SCALE_ZERO_MAD` with all null $U_S$. | **PASSED** |
| **4. Constant Structural Signal** | Constant structural metrics produce `DEGENERATE_SCALE_ZERO_MAD` with null $U_T$. | **PASSED** |
| **5. Denominators & Count Reporting** | Reports exact valid unit counts and evaluable denominators on all aggregates. | **PASSED** |
| **6. Missing Confidence in ST Config** | Enforces confidence-free config, leaving confidence fields null without crashing. | **PASSED** |
| **7. Transition Alignment** | Unit $0$ remains null; transitions align correctly across $t \ge 1$. | **PASSED** |
| **8. Valid Genuine Zero vs Null** | Genuine $S_t = 0.0$ (identical vectors) is normalized to a valid number, distinct from null. | **PASSED** |
| **9. Export Preservation** | JSONL and CSV exports preserve nulls without coercion to zero. | **PASSED** |
| **10. Regression Invariance** | Minimum observation threshold verified strictly at 2. | **PASSED** |

### Complete Test Suite Summary:
- **Phase 2 Suite:** 24/24 Passed
- **Phase 3 Suite:** 7/7 Passed
- **Phase 5 Suite:** 14/14 Passed
- **Phase 5.1 Suite:** 12/12 Passed
- **Phase 5.2 Suite:** 10/10 Passed
- **Total Automated Offline Tests:** **67/67 Passing**

---

## 6. Limitations & Explicit Non-Claims

1. **Within-Response Normalization Scope:**
   Within-response standardization (Median / MAD) provides scale invariance only within a single generation. It does not replace cross-dataset or batch-level standardization.
2. **Short Responses ($T \le 2$):**
   For responses consisting of 1 or 2 sentences, relational cross-signal features $R$ are mathematically unavailable under within-response normalization. Detector models evaluated on short responses must rely on marginal summaries $B$ or cross-sample standardized signals.
3. **No Detector Training:**
   No detector has been trained in Phase 5.2. This phase addresses data and feature pipeline correctness only.
