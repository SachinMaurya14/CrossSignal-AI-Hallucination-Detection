# Implementation Plan: CrossSignal Research Platform

**Document Version:** 1.0.0 (Phase 1 Foundation)  
**Status:** Multi-Phase Implementation Roadmap  
**Target Review:** Scientific Software Engineering Audit

---

## 1. Roadmap Overview & Phasing Principles

To preserve research integrity and prevent premature claims of success, CrossSignal is structured into six discrete, sequential engineering phases:
1. **Phase 1: Research Foundation & Codebase Audit** *(Current Phase)*
2. **Phase 2: Full-Stack Runtime, Gemini Adapter & Signal Engine**
3. **Phase 3: Relational Feature Pipeline & Statistical Core**
4. **Phase 4: Benchmark Ingestion, Leakage Control & Detector Suite (M1–M7)**
5. **Phase 5: Hypothesis Testing, Calibration & Permutation Suite**
6. **Phase 6: Research Workbench UI, Audit Trail & Scientific Reporting**

Each phase has strict dependencies, non-negotiable exit criteria, and explicit risk mitigation strategies.

---

## 2. Phase-by-Phase Specification

### Phase 1: Research Foundation & Codebase Audit (Current Phase)
- **Goal:** Establish formal mathematical specifications, review existing code and runtime realities, define architectural boundaries, and specify experimental controls without fabricating metrics.
- **Deliverables:**
  - `metadata.json` updated with correct application identity and capabilities.
  - `index.html` updated with matching titles and OpenGraph tags.
  - `docs/RESEARCH_SPEC.md` (Formal hypotheses, related work novelty boundaries, mathematical definitions, falsification criteria).
  - `docs/ARCHITECTURE.md` (Module boundaries, runtime boundaries, security, and data flow).
  - `docs/IMPLEMENTATION_PLAN.md` (This phased roadmap).
- **Dependencies:** None.
- **Acceptance Criteria:**
  - All repository files inspected and audited.
  - No speculative or fabricated metrics committed.
  - Exact acceptance criteria for Phase 2 defined.

---

### Phase 2: Full-Stack Runtime, Gemini Adapter & Signal Engine [COMPLETED]
- **Goal:** Implement the full-stack Node.js/Express server architecture, secure server-side Gemini generation adapter using `@google/genai`, and deterministic sentence unit segmentation.
- **Status:** **Completed & Verified** (All 21 automated unit/acceptance tests passing; `compile_applet` and `lint_applet` clean).
- **Completed Components:**
  1. `server.ts` Express entry point integrating Vite middleware on port 3000.
  2. `src/server/gemini.ts` enforcing single-pass generation with frozen target parameters, SHA-256 prompt hashing, and strict error handling on logprob rejection without auto-retrying.
  3. `src/server/segmenter.ts` deterministic local sentence segmenter protecting abbreviations, numerical decimals, and newlines.
  4. Signal extractors implemented:
     - `src/server/signals/semantic.ts` ($S_t$: adjacent-unit cosine displacement via `embedContent`; $S_0$ is strictly null).
     - `src/server/signals/confidence.ts` ($C_t$: genuine token log-probability alignment; null when unavailable without fabrication).
     - `src/server/signals/structural.ts` ($T_t$: numeric, entity-like heuristic, and repetition statistics).
  5. `src/server/signals/index.ts` and `POST /api/signals` returning schema version `1.0.0` with full provenance tracking.
  6. `test/phase2.test.ts` (21 unit tests covering all edge cases, invariants, and secret isolation).
- **Verification:** All 21 tests passing (`npm test`), applet builds cleanly (`npm run build`).

---

### Phase 3: Relational Feature Pipeline & Statistical Core [COMPLETED]
- **Goal:** Implement within-response robust normalization, marginal summaries $B$, and order-sensitive relational features $R$.
- **Status:** **Completed & Verified** (All 7 unit and mathematical tests passing; scale-invariance proven).
- **Completed Components:**
  1. `src/server/features.ts`:
     - `robustNormalize(x)` using Median and MAD satisfying Proposition 1 ($U_t^{aX+b} = U_t^X$).
     - Pairwise relative mismatch $R_t^{(v)} = \frac{1}{3} \sum d(U_t^i, U_t^j)$ bounded in $[0, 1]$.
     - Adjacent-unit directional conflict $R_t^{(d)} = \frac{1}{3} \sum \mathbf{1}(\Delta U_t^i \Delta U_t^j < 0)$.
     - Marginal summary vector $B$ (16 order-insensitive features).
     - Relational vector $R$ (8 order-sensitive features) and high-confidence conflict rate.
     - Single-unit response ($T=1$) degenerate handling with zero conflict and warnings.
  2. `POST /api/features` route mounted on server.
  3. Interactive UI in `src/App.tsx` providing live single-pass analyzer, signal dynamics viewer, B vs R inspector, and research theory.
  4. `test/phase3.test.ts` (7/7 tests passing; total 28/28 tests passing).

---

### Phase 4: Benchmark Ingestion, Leakage Control & Detector Suite (M1–M7)
- **Goal:** Ingest research datasets, enforce sample/question-level split integrity, and implement detector models $M_1$ through $M_7$.
- **Tasks:**
  1. Build dataset ingestion module (`src/engine/datasets.ts` and `src/data_loader.py`) supporting standard hallucination datasets (e.g. HaluEval QA, TruthfulQA, TRIVIA+ sample splits).
  2. Implement strict partitioner enforcing:
     - Grouped splits on `sample_id` / question cluster (zero sentence or claim leakage).
     - Validation set isolation for hyperparameter tuning and calibration fitting.
     - Held-out test set preservation.
  3. Implement detector suite:
     - $M_1$: Confidence-only ($C$).
     - $M_2$: Semantic-dynamics-only ($S$).
     - $M_3$: Structural-only ($T$).
     - $M_4$: Marginal fusion ($B$).
     - $M_5$: Relational-only ($R$).
     - $M_6$: Marginal + Relational ($B + R$).
     - $M_7$: Calibrated $B + R$.
  4. Implement post-hoc probability calibrator (Platt scaling / Isotonic regression) fitted strictly on the validation fold.
- **Dependencies:** Completion of Phase 3.
- **Acceptance Criteria:**
  - Automated leakage check confirms 0% sample or question overlap between train, validation, and test splits.
  - All models $M_1$ through $M_7$ train and produce out-of-fold probability estimates.
  - Missing confidence values in $M_1, M_4, M_6$ are handled via documented missingness indicators without crashing.

---

### Phase 5: Hypothesis Testing, Calibration & Permutation Suite
- **Goal:** Execute the primary statistical tests for RQ1–RQ4.
- **Tasks:**
  1. Implement paired bootstrap resampling engine (1,000+ resamples on identical test items) for:
     - $\Delta \text{LL} = \text{LL}(M_4) - \text{LL}(M_6)$
     - $\Delta \text{AUROC}$, $\Delta \text{AUPRC}$, $\Delta \text{Brier}$, $\Delta \text{ECE}$
  2. Implement permutation control test:
     - Shuffles $R$ across samples within $B$ strata to break temporal ordering while preserving marginal distributions.
     - Verifies whether $M_6$ performance collapses back to $M_4$.
  3. Implement high-confidence error cohort evaluator:
     - Extracts $\mathcal{C}_{\text{HC}} = \{i : H_i = 1 \land C_i \ge q_{\text{HC}}\}$.
     - Measures detection gain specifically where confidence is misleadingly high.
  4. Implement controlled label-noise stress testing ($\eta \in \{0.05, 0.10, 0.20, 0.30\}$).
- **Dependencies:** Completion of Phase 4.
- **Acceptance Criteria:**
  - Log-loss difference $\Delta \text{LL}$ and 95% bootstrap confidence intervals computed.
  - Permutation test executed and compared against unpermuted $M_6$.
  - Complete error taxonomy populated (fluent fabrication vs. unconfident error vs. structural anomaly).

---

### Phase 6: Research Workbench UI, Audit Trail & Scientific Reporting
- **Goal:** Deliver an intuitive, elegant, and uncompromisingly honest UI for AI/ML researchers to interact with CrossSignal.
- **Tasks:**
  1. Build Interactive Generation & Signal Inspector:
     - Single-pass prompt submitter with model selector.
     - Interactive multi-signal temporal timeline ($U_t^S, U_t^C, U_t^T$).
     - Unit-by-unit sentence breakdown showing local mismatch $R_t^{(v)}$ and directional conflict $R_t^{(d)}$ badges.
  2. Build Research Matrix & Ablation Dashboard:
     - Comparison table of $M_1$ through $M_7$ displaying AUROC, AUPRC, Brier, ECE, log-loss, and latency.
     - Prominent status indicator: "Validated Benchmark Evaluation" vs "Synthetic Smoke Test".
  3. Build Hypothesis Testing & Calibration Explorer:
     - Reliability curves (ECE calibration plots) comparing uncalibrated vs calibrated probabilities.
     - Selective prediction risk-coverage curves.
     - Paired bootstrap confidence interval visualizer.
  4. Implement Audit Export:
     - Export full experiment audit trail to JSON/CSV for independent verification.
- **Dependencies:** Completion of Phase 5.
- **Acceptance Criteria:**
  - Zero placeholder or fake metrics in the UI; clearly states "Awaiting Evaluation Run" or displays real executed benchmark results.
  - Full-stack Vite dev server builds without errors and complies with all AI Studio container guidelines.

---

## 3. Known Technical Risks and Blockers

| Risk | Impact | Likelihood | Mitigation Strategy |
| :--- | :--- | :--- | :--- |
| **1. Gemini API Token Logprob Availability** | High | High | Certain Gemini models or API endpoints do not expose token-level log-probabilities. Mitigation: Detect missing logprobs gracefully, flag `confidence_available: false`, and evaluate the no-confidence ablation arm without fabricating values. |
| **2. Short Responses ($T < 3$ units)** | Medium | High | Responses with 1 or 2 sentences have degenerate MAD or no adjacent differences. Mitigation: Bounded epsilon in MAD normalization; default directional conflict to zero with explicit edge-case logging. |
| **3. Benchmark Label Noise** | High | Medium | Public hallucination benchmarks have known label inconsistencies (as noted in TRIVIA+ and AuthenHallu). Mitigation: Report label noise sensitivity curve $D(\eta)$ and state limitations clearly. |
| **4. Question-Level Contamination** | High | Medium | Overlapping facts in train and test sets create artificial memory boosts. Mitigation: Strictly group splits by prompt/question cluster identifier. |
| **5. Computational Overhead of Embeddings** | Low | Low | Calculating sentence embeddings for every unit adds latency. Mitigation: Record and report embedding extraction wall-clock latency separately from detector inference latency. |
