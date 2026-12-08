# Phase 4A Report: Gemini API Compatibility & Model Lifecycle Audit

**Document Version:** 1.0.0 (Phase 4A Completed)  
**Status:** Live Verification Complete  
**System:** CrossSignal Research Platform  
**Target Review:** AI/ML Research Team & Scientific Software Engineering

---

## 1. Executive Summary

Phase 4A audits and resolves real-world Gemini API model lifecycles and compatibility:
1. **Target Generation Model Migration:**
   - Obsolete `gemini-2.5-flash` returned `404 NOT_FOUND: The model gemini-2.5-flash is no longer available to new users.`
   - Migrated to `gemini-3.8-flash` as the central default generation model.
   - Removed all obsolete hard-coded model fallbacks across the backend, frontend, and tests.
2. **Semantic Embedding Model Migration:**
   - Replaced `text-embedding-004` with `gemini-embedding-2` (3072 dimensions).
   - Validated live: Batched `embedContent` call with `gemini-embedding-2` successfully returned 3072-dimensional embeddings and verified adjacent-unit cosine displacement ($S_1 = 0.2606$) with boundary condition ($S_0 = \text{null}$).
3. **Log-Probability Capability Audit & Rationale:**
   - Attempting `responseLogprobs: true` on `gemini-3.8-flash` via the public Gemini Developer API returns:
     `400 INVALID_ARGUMENT: Logprobs is not enabled for this model`.
   - Inspection of the official `@google/genai` SDK types confirms that the newly recommended Interactions API does **not** expose token-level log-probabilities in its schema (`GenerationConfig_2` omits logprob fields entirely).
   - In accordance with our non-negotiable research constraints:
     - **No Silent Retries / Switching:** The adapter never auto-retries through a different API or model.
     - **No Fabricated Confidence:** Token probabilities are never synthesized or simulated.
     - **Documented No-Confidence Experimental Arm:** When log-probabilities are disabled by the API, `confidence_available` is recorded as `false` and $C_t = \text{null}$. The pipeline evaluates the documented confidence-free research arm (M2 semantic, M3 structural, and confidence-free relational features).
4. **Centralized Model Registry:**
   - Implemented `src/server/models.config.ts` as the single source of truth for generation and embedding models.
   - Exposed via `GET /api/models` to power frontend selectors and documentation.

---

## 2. Every Obsolete Configuration Found & Removed

| Location | Obsolete Configuration | Updated Validated Configuration | Reason |
| :--- | :--- | :--- | :--- |
| `src/server/gemini.ts` | `DEFAULT_GENERATION_MODEL = 'gemini-2.5-flash'` | `DEFAULT_GENERATION_MODEL = 'gemini-3.8-flash'` | Model deprecated/unavailable (`404 NOT_FOUND`). |
| `src/server/gemini.ts` | `ALLOWED_MODELS` included `gemini-2.5-flash` | Imported from `models.config.ts` (`gemini-3.8-flash`, `gemini-3.1-pro-preview`, `gemini-3.1-flash-lite`) | Hard-coded obsolete model IDs purged. |
| `src/server/signals/semantic.ts` | `DEFAULT_EMBEDDING_MODEL = 'text-embedding-004'` | `DEFAULT_EMBEDDING_MODEL = 'gemini-embedding-2'` | Upgraded to current standard multimodal/text embedding model. |
| `src/server/signals/semantic.ts` | `contents = units.map(u => u.text)` | `contents = units.map(u => ({ parts: [{ text: u.text }] }))` | Flat string array pooled all sentences into 1 embedding; Content object array produces 1 embedding per sentence unit. |
| `src/App.tsx` | `useState('gemini-2.5-flash')` and dropdown option | `useState('gemini-3.8-flash')` with verified options | Frontend synced with server registry. |
| `test/phase2.test.ts` | Mocked assertions for `gemini-2.5-flash` | Mocked assertions for `gemini-3.8-flash` | Test assertions reflect active default model. |

---

## 3. Official Documentation & SDK Types Consulted

1. **`@google/genai` TypeScript Definition (`dist/genai.d.ts`):**
   - Verified `GenerateContentConfig.responseLogprobs?: boolean` and `logprobs?: number` (lines 6165–6171).
   - Verified `Candidate.logprobsResult?: LogprobsResult` and `Candidate.avgLogprobs?: number` (lines 1708–1713).
   - Verified `Interactions_2.create()` and `GenerationConfig_2` (lines 6788–6830): contains `temperature`, `max_output_tokens`, `seed`, `thinking_level`, but **zero** logprob parameters.
2. **AI Studio Skills & System Instructions (`/skills/system_skills/gemini_api/SKILL.md`):**
   - Verified models: `gemini-3.8-flash` (standard text tasks), `gemini-3.1-pro-preview` (complex text), `gemini-embedding-2-preview` / `gemini-embedding-2` (embeddings).
   - Confirmed deprecation of `gemini-1.5-*`, `gemini-2.0-*`, and `gemini-2.5-*` models.

---

## 4. Tests Run and Real Outcomes

Command: `npm test` (`tsx test/phase2.test.ts && tsx test/phase3.test.ts`)  
Result: **31 of 31 tests passed (Exit Code 0)**

```
--- Running CrossSignal Phase 2 Test Suite ---
1. Request Validation: 5/5 Passed
2. Deterministic Sentence Segmentation: 5/5 Passed
3. Structural Dynamics (T_t): 2/2 Passed
4. Confidence Dynamics (C_t): 2/2 Passed
5. Semantic Dynamics (S_t): 3/3 Passed
6. Single-Pass Generation Invariants: 5/5 Passed
   - Exactly 1 generateContent invocation
   - Structured LOGPROBS_REJECTED actionable error
   - MODEL_NOT_FOUND categorization without silent fallback
   - MODEL_HIGH_DEMAND categorization
   - Model registry validation
7. Signal Extraction Pipeline: 1/1 Passed
8. Secret Isolation: 1/1 Passed
Phase 2 Tests Finished: 24/24 Passed.

--- Running CrossSignal Phase 3 Test Suite ---
1. Statistical Primitives: 3/3 Passed
2. Proposition 1 Scale-Invariance Proof: 1/1 Passed
3. Relative Mismatch: 1/1 Passed
4. Order Sensitivity & Permutation Invariance of B vs R: 1/1 Passed
5. Boundary Condition (Single-Unit T=1): 1/1 Passed
Phase 3 Tests Finished: 7/7 Passed.

Total: 31/31 Tests Passed (Exit Code 0)
```

- Type Check: `npm run lint` (`tsc --noEmit`) -> **Passed with 0 errors.**
- Applet Compilation: `compile_applet` -> **Build succeeded.**

---

## 5. Live API Verification Results

1. **Live Generation (`gemini-3.8-flash`):**
   - Status: **Verified.**
   - Output: Accurately generated responses under `temperature: 0`.
   - Logprobs Capability: The live API endpoint returns `400 INVALID_ARGUMENT: Logprobs is not enabled for this model`.
   - Pipeline Behavior: Cleanly triggers the documented no-confidence research configuration with `confidence_available: false` and $C_t = \text{null}$.
2. **Live Embedding (`gemini-embedding-2`):**
   - Status: **Verified.**
   - Dimensions: 3072 floats per sentence unit.
   - Behavior: Returns exactly $T$ embeddings in a single batched call. Calculates adjacent-unit cosine displacement $S_t \in [0, 2]$ and preserves $S_0 = \text{null}$ boundary condition.

---

## 6. Outstanding Technical Risks

1. **Token Log-Probability Support in Public API:** Because `gemini-3.8-flash` does not currently enable token log-probabilities, CrossSignal's full multi-signal detector ($M_6: B + R$) must run with confidence features marked missing or await API enablement for token logprobs on this model family. No synthetic confidence is ever substituted.
2. **503 Spikes During High Global Demand:** `gemini-3.8-flash` occasionally returns transient 503 high-demand errors. The adapter categorizes this as `MODEL_HIGH_DEMAND` and guides the user to retry without silently attempting hidden extra calls.
