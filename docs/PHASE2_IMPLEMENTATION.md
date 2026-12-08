# Phase 2 Implementation Report: Gemini Inference Engine & Signal Extraction

**Document Version:** 1.0.0 (Phase 2 Completed)  
**Status:** Verification Complete — All Automated Tests Passing (21/21)  
**System:** CrossSignal Research Platform  
**Target Review:** AI/ML Research Team & Scientific Reviewers

---

## 1. Executive Summary

Phase 2 implements the core backend inference and signal extraction architecture for CrossSignal:
1. **Server Runtime (`server.ts`):** A unified full-stack Express server mounting JSON API endpoints (`/api/*`) and Vite middlewares in development on port 3000.
2. **Gemini Single-Pass Adapter (`src/server/gemini.ts`):** Strictly enforces exactly one frozen-model generation per explicit prompt, requests log-probabilities without fallback auto-retries, captures full SHA-256 lineage, and isolates `GEMINI_API_KEY` to server-side memory.
3. **Deterministic Sentence Segmenter (`src/server/segmenter.ts`):** A local, rule-governed sentence partitioner protecting abbreviations (e.g., Dr., U.S., e.g.), numerical decimals, and quotation marks, with explicit uncertain boundary warnings.
4. **Three Observable Signal Extractors (`src/server/signals/*`):**
   - **Semantic Dynamics ($S_t$):** Calculates adjacent-unit cosine displacement $S_t = 1 - \cos(\mathbf{e}_{t-1}, \mathbf{e}_t)$ via `embedContent`. Unit $t=0$ displacement is strictly `null` (not an invented zero); single-unit answers explicitly record the absence of transition.
   - **Confidence Dynamics ($C_t$):** Extracts genuine token log-probabilities from generation metadata and aligns them to sentence units. If log-probabilities are omitted by the API, $C_t$ is cleanly set to `null` with `confidence_available: false`. Token probabilities are **never synthesized**.
   - **Structural Dynamics ($T_t$):** Deterministically derives word length, numeric density, entity-like span density, vocabulary repetition, and punctuation density without claiming factual correctness.
5. **Signal Extraction Route (`POST /api/signals`):** Operates on previously generated text without resampling, re-generating, or rewriting.

---

## 2. Files Created or Modified

| Path | Action | Description |
| :--- | :--- | :--- |
| `src/server/types.ts` | Created | Typed data contracts: `GenerateRequest`, `GenerateResult`, `SentenceUnit`, `SignalValue`, `SignalExtractionResult`, `ApiError`. Schema version `1.0.0`. |
| `src/server/segmenter.ts` | Created | Deterministic sentence partitioner with abbreviation protection and character offset tracking. |
| `src/server/signals/structural.ts` | Created | Structural dynamics extractor ($T_t$) computing numeric, entity-like, repetition, and length heuristics. |
| `src/server/signals/confidence.ts` | Created | Token log-probability extractor ($C_t$) aligning chosen candidates to sentence units. |
| `src/server/signals/semantic.ts` | Created | Semantic displacement extractor ($S_t$) with vector cosine calculations and boundary condition handling. |
| `src/server/signals/index.ts` | Created | Signal extraction orchestrator aggregating $S, C, T$ provenance into `SignalExtractionResult`. |
| `src/server/gemini.ts` | Created | Single-pass Gemini adapter using `@google/genai`, enforcing 1 call per prompt with complete audit records. |
| `src/server/routes.ts` | Created | Express REST routers for `/api/health`, `/api/generate`, and `/api/signals`. |
| `server.ts` | Created | Full-stack server entry point integrating Express, timeouts, security guards, and Vite. |
| `test/phase2.test.ts` | Created | 21 offline unit and acceptance tests with zero API quota consumption. |
| `package.json` | Modified | Updated `"dev": "tsx server.ts"`, `"start": "NODE_ENV=production tsx server.ts"`, and `"test": "tsx test/phase2.test.ts"`. |
| `tsconfig.json` | Modified | Added `"node"` to `"types"` array to support full-stack Node.js development. |
| `docs/PHASE2_IMPLEMENTATION.md` | Created | This phase documentation and verification record. |

---

## 3. Environment Configuration & Secure API Key Setup

### 3.1 Environment Variables
Create or verify `.env` in the project root (never committed):
```bash
# Injected automatically in AI Studio runtime, or specified locally:
GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
PORT=3000
NODE_ENV=development
```

### 3.2 Security & Isolation Verification
- `GEMINI_API_KEY` is accessed **strictly server-side** via `process.env.GEMINI_API_KEY`.
- No client-side code (`src/App.tsx`, `src/main.tsx`) imports `@google/genai` or references `GEMINI_API_KEY`.
- Vite client environment variables (`VITE_*`) do not contain API keys.
- Request logs sanitize inputs and never print API keys, authorization headers, or prompt bodies to stdout.

---

## 4. How to Run the Application & Execute Endpoints

### 4.1 Starting the Server
```bash
# Development mode (runs server.ts with live Vite middlewares on port 3000)
npm run dev

# Lint check
npm run lint

# Run Phase 2 automated test suite
npm test
```

### 4.2 Making One Generation Request (`POST /api/generate`)
```bash
curl -X POST http://localhost:3000/api/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Who discovered penicillin? State the year and key details in two sentences.",
    "model": "gemini-2.5-flash",
    "request_logprobs": true
  }'
```

**Successful Response Structure:**
```json
{
  "request_id": "7f09f089-0b1a-4c22-b57f-27f9999a0b12",
  "prompt_hash": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "model_name": "gemini-2.5-flash",
  "generation_timestamp": "2026-10-12T05:15:00.000Z",
  "response_text": "Alexander Fleming discovered penicillin in 1928 at St. Mary's Hospital in London. This discovery revolutionized modern medicine and antibiotic treatments.",
  "temperature_configuration": 0,
  "prompt_token_count": 22,
  "candidate_token_count": 31,
  "total_token_count": 53,
  "candidate_metadata": {
    "finish_reason": "STOP",
    "avg_logprobs": -0.042,
    "logprobs_result": { ... }
  },
  "response_logprobs_requested": true,
  "confidence_available": true,
  "confidence_unavailable_reason": null,
  "generation_request_count": 1,
  "duration_ms": 1140,
  "warnings": []
}
```

### 4.3 Extracting Signal Features from an Existing Response (`POST /api/signals`)
```bash
curl -X POST http://localhost:3000/api/signals \
  -H "Content-Type: application/json" \
  -d '{
    "sample_id": "sample_0001",
    "response_text": "Alexander Fleming discovered penicillin in 1928 at St. Mary'\''s Hospital in London. This discovery revolutionized modern medicine.",
    "generation_metadata": { ... },
    "options": {
      "include_semantic": true,
      "include_confidence": true,
      "include_structural": true
    }
  }'
```

---

## 5. Model & Metadata Capabilities Verified

1. **Target Generation Models:**
   - Default: `gemini-2.5-flash`.
   - Supported: `gemini-3.8-flash`, `gemini-3.1-pro-preview`, `gemini-3.1-flash-lite`, `gemini-flash-latest`.
   - Temperature is locked to `0`.
2. **Log-Probability Handling:**
   - Supported parameters in `@google/genai`: `responseLogprobs: true`, `logprobs: 5`.
   - Candidate metadata fields extracted: `candidate.avgLogprobs`, `candidate.logprobsResult.chosenCandidates` (`token`, `tokenId`, `logProbability`), `candidate.logprobsResult.topCandidates`, and `logProbabilitySum`.
   - Rejection handling: If an endpoint rejects `responseLogprobs`, the adapter throws `LOGPROBS_REJECTED` with instructions to retry explicitly with `"request_logprobs": false`. It **never performs silent automatic retries**.
3. **Embedding Model for Semantic Signal:**
   - Model: `text-embedding-004` (supported in `@google/genai`).
   - Sentence units are batched into a single call.
   - Embeddings are validated for non-zero norms and dimension consistency.

---

## 6. Tests Executed & Actual Results

Command executed: `npx tsx test/phase2.test.ts`  
Status: **21 of 21 tests passed (Exit Code 0)**

```
--- Running CrossSignal Phase 2 Test Suite ---

1. Request Validation:
  ✓ Rejects missing request body
  ✓ Rejects non-string prompt
  ✓ Rejects empty or whitespace-only prompt
  ✓ Rejects oversized prompt beyond MAX_PROMPT_LENGTH
  ✓ Accepts valid prompt and applies default model

2. Deterministic Sentence Segmentation:
  ✓ Handles empty text cleanly
  ✓ Segments simple multi-sentence response
  ✓ Protects common abbreviations (Dr., U.S., e.g., etc.) from false splits
  ✓ Protects decimal numbers from splitting
  ✓ Segments on paragraph boundaries with double newlines

3. Structural Dynamics (T_t):
  ✓ Computes word, char, numeric, and entity density correctly
  ✓ Handles zero-length or punctuation-only units safely without division by zero

4. Confidence Dynamics (C_t):
  ✓ Sets confidence_available to false when logprobs metadata is absent
  ✓ Reconciles genuine token log-probabilities with sentence units

5. Semantic Dynamics (S_t):
  ✓ Cosine similarity handles orthogonal and identical vectors correctly
  ✓ Unit t=0 displacement is strictly null, never zero
  ✓ Single-sentence response explicitly returns null displacement

6. Single-Pass Generation Invariants:
  ✓ Executes exactly 1 generateContent call and returns audit metadata
  ✓ Fails with structured actionable error when logprobs are rejected without retrying

7. Signal Extraction Pipeline:
  ✓ Extracts S, C, T without re-generating and respects disabled confidence

8. Secret Isolation:
  ✓ Fails cleanly when GEMINI_API_KEY is not configured

========================================
Phase 2 Tests Finished: 21/21 Passed.
========================================
```

TypeScript lint check: `npm run lint` (`tsc --noEmit`) -> **Passed with 0 errors.**  
Applet build check: `compile_applet` -> **Build succeeded.**

---

## 7. Known Limitations & Unverified Behaviors

1. **Live Gemini API Log-Probability Variance:** While the `@google/genai` TypeScript SDK exposes `responseLogprobs: boolean` and `logprobs: number`, live API behavior across proprietary model updates can periodically omit or reject log-probabilities depending on quota tier or geographic endpoints. The codebase safely flags `confidence_available = false` when this occurs.
2. **Token-to-Sentence Character Offset Precision:** Tokenizers use subword fragments (e.g. byte-pair or SentencePiece tokens with leading whitespace symbols). The sequential string-inclusion matcher assigns tokens to sentences monotonically. Ambiguous short tokens (single punctuation characters) at sentence boundaries may occasionally assign to the preceding unit.
3. **No Factuality Guarantee in Extracted Signals:** As detailed in `docs/RESEARCH_SPEC.md`, neither semantic displacement ($S_t$) nor structural complexity ($T_t$) proves truth. They are observable dynamics proxies designed to test the relational hypothesis $I(H; R \mid B) > 0$.
