# Phase 5: Dataset Engineering & Benchmark Foundation

**Document Version:** 1.0.0 (Phase 5 Complete)  
**Status:** Implemented & Verified Offline  
**System:** CrossSignal Research Platform  
**Target Review:** Scientific Software Engineering Audit (Google DeepMind / Senior AI/ML Researchers)  

---

## 1. Overview & Scientific Objective

Phase 5 establishes the data foundation required to empirically test the core research hypothesis:

$$\mathbb{I}(H; R \mid B) > 0$$

Without a rigorous benchmark foundation, evaluating detector models risks severe experimental artifacts, specifically:
1. **Group Leakage (Contamination):** Splitting multiple responses to the same prompt, or multiple generations from the same source passage, across train and test partitions causes optimistic evaluation bias.
2. **Unit-Level Leakage:** Partitioning individual sentence units ($t$) of a response across splits completely destroys relational trajectory integrity and leaks context.
3. **Label Semantics Conflation:** Conflating ambiguous or missing labels with faithful answers ($H=0$) corrupts the evaluation signal.
4. **Uncontrolled Provenance:** Obscuring the origin, prompt formulation, or generator model invalidates cross-model generalization claims.

Phase 5 addresses these risks through typed schema contracts, provenance-preserving adapters, mathematical zero-leakage grouped partitioning, and exportable reproducibility manifests.

---

## 2. Canonical Sample Record Schema (v1.0.0)

All benchmark datasets—whether imported from standard academic benchmarks or user uploads—are normalized into the immutable **Canonical Sample Record** contract (`CANONICAL_SCHEMA_VERSION = "1.0.0"`).

### 2.1 Core Schema Contract

```typescript
export interface CanonicalSampleRecord {
  sample_id: string;              // Stable unique response identifier
  group_id: string;               // Grouping identifier (question slug, source_id, or doc_id)
  response_text: string;          // Exact original response text (no silent normalization)
  hallucinated: 0 | 1 | null;     // 0 = faithful, 1 = hallucinated, null = quarantined/ambiguous
  dataset_id: string;             // Dataset identifier (e.g. 'halueval', 'ragtruth')
  label_source: string;           // Provenance of label (e.g. 'HaluEval official benchmark annotation')
  label_definition: string;       // Exact definition of label semantics
  source_model?: string;          // Generator model if known (e.g. 'chatgpt', 'llama-2-70b')
  domain?: string;                // e.g. 'general_query', 'biomedical', 'news'
  task_type?: string;             // e.g. 'qa', 'summarization', 'dialogue'
  context?: string;               // Grounding reference or retrieved passage
  source_split?: string;          // Original benchmark split if known ('train', 'dev', 'test')
  quality_flags: string[];        // Quality tags ('REFUSAL', 'TRUNCATED', 'AMBIGUOUS_LABEL')
  hallucination_spans?: HallucinationSpan[]; // Span-level character offsets and types
  metadata?: Record<string, unknown>; // Preserved raw fields
}
```

### 2.2 Strict Distinctions
- **One Complete Response per Record:** Sentences or units are never partitioned independently.
- **Strict Distinction of Negative ($H=0$) vs Unknown ($H=\text{null}$):** Responses with missing labels, conflicting annotator votes, or non-binary strings are strictly quarantined with $H=\text{null}$ and flagged with `AMBIGUOUS_LABEL` or `MISSING_LABEL`. They are excluded from binary detector scoring to prevent label corruption.
- **Verbatim Text Preservation:** Characters, whitespace, and punctuation are preserved verbatim to ensure sentence segmentation and character span offsets align exactly.

---

## 3. Ingestion Engine & Benchmark Adapters

### 3.1 Multi-Format Ingestion Parser (`src/server/dataset/parsers.ts`)
- Supports **CSV**, **JSON**, and **JSONL (NDJSON)**.
- Implements stateful CSV parsing supporting embedded commas, quotes, and newlines inside quoted strings.
- Enforces strict safety limits: 20 MB payload ceiling and 50,000 maximum record limit.

### 3.2 Curated Benchmark Adapters (`src/server/dataset/adapters.ts`)

#### A. HaluEval Adapter
- **Grouping Rule:** Generates deterministic question group hash:
  $$\text{group\_id} = \text{grp\_} + \text{SHA256}(\text{normalize}(\text{user\_query}))[:16]$$
  All responses responding to identical or whitespace-varied questions receive the exact same `group_id`.
- **Label Normalization:** Maps `"yes"` / `"1"` / `"true"` to $H=1$, `"no"` / `"0"` / `"false"` to $H=0$, and unverified strings to $H=\text{null}$.
- **Quality Filtering:** Flags model refusals (`"As an AI language model..."`, `"I cannot answer..."`) with the `REFUSAL` flag and text endings in `"..."` with `TRUNCATED`.

#### B. RAGTruth Adapter
- **Grouping Rule:** Extracts source document/passage identifier:
  $$\text{group\_id} = \text{rag\_src\_} + \text{source\_id}$$
  Ensures all model generations grounded on the same source passage stay in the same split.
- **Span-Level Aggregation:**
  - Preserves character offsets `[start_char, end_char]` and error types (`contradiction`, `fabrication`, `unsupported`).
  - **Implicit True Isolation:** Spans tagged `implicit_true` in RAGTruth represent correct factual assumptions. They are strictly isolated and **never** counted as hallucinations.
  - Responses with non-implicit error spans aggregate to $H=1$; responses with zero error spans aggregate to $H=0$.

#### C. Custom Column Mapping Adapter
- Enables ingestion of custom scientific corpora via user-defined column configurations (`response_text_col`, `group_id_col`, `hallucinated_col`, `label_true_values`, `label_false_values`).

---

## 4. Leakage-Safe Grouped Partitioning Invariant

### 4.1 Mathematical Invariant
Let $\mathcal{G}$ be the set of unique group IDs in the dataset, and $\mathcal{S}$ be the set of sample records. The partitioning $\mathcal{S} \to (\mathcal{S}_{\text{train}}, \mathcal{S}_{\text{val}}, \mathcal{S}_{\text{test}})$ satisfies:

$$\mathcal{G}(\mathcal{S}_{\text{train}}) \cap \mathcal{G}(\mathcal{S}_{\text{val}}) = \emptyset$$
$$\mathcal{G}(\mathcal{S}_{\text{train}}) \cap \mathcal{G}(\mathcal{S}_{\text{test}}) = \emptyset$$
$$\mathcal{G}(\mathcal{S}_{\text{val}}) \cap \mathcal{G}(\mathcal{S}_{\text{test}}) = \emptyset$$

$$\forall s \in \mathcal{S}, \quad \text{group}(s) \in \mathcal{G}_P \implies s \in \mathcal{S}_P, \quad P \in \{\text{train}, \text{validation}, \text{test}\}$$

### 4.2 Algorithm & Implementation (`src/server/dataset/splitter.ts`)
1. **Group Aggregation:** Records are aggregated by `group_id`, computing total sample count, positive count, and positive ratio per group.
2. **Stratified Group Sorting:** Groups are ordered by size and positive ratio to maintain class balance across partitions without splitting groups.
3. **Deterministic PRNG:** Uses **Mulberry32** with an explicit user seed (default `42`) for 100% reproducible split allocation across runs and platforms.
4. **Leakage Verification Audit:** Post-allocation mathematically asserts:
   - Zero group intersection between all partition pairs.
   - Zero exact response duplicates across partitions.
   - Near-duplicate response warnings (token Jaccard similarity $> 0.85$).

---

## 5. API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/datasets` | Lists all imported dataset manifests and summary stats |
| `GET` | `/api/datasets/:id` | Returns dataset manifest, active split plan, and paginated canonical samples |
| `POST` | `/api/datasets/import` | Ingests raw JSON/JSONL/CSV text with adapter normalization |
| `POST` | `/api/datasets/:id/split` | Computes a reproducible, leakage-free grouped split plan |
| `GET` | `/api/datasets/:id/export` | Exports canonical dataset records in normalized JSONL or CSV |

---

## 6. Verification & Test Suite Outcomes

All 14 unit and acceptance tests for Phase 5 pass cleanly in `test/phase5.test.ts`:

```
--- Running CrossSignal Phase 5 Test Suite ---
1. Canonical Schema & Record Contracts:
  ✓ Canonical schema version is strictly 1.0.0
  ✓ Distinguishes negative labels (0) from unknown/ambiguous labels (null)
2. Multi-Format Ingestion Parsers:
  ✓ Parses CSV with quoted fields and embedded commas
  ✓ Detects JSON vs JSONL format automatically
3. HaluEval Adapter & Group Hash Invariance:
  ✓ Derives identical group_id for identical or whitespace-varied queries
  ✓ Maps HaluEval hallucination values to 0, 1, or null
  ✓ Detects AI refusal responses and tags REFUSAL flag
4. RAGTruth Adapter & Span Semantics:
  ✓ Ignores implicit_true spans and marks clean responses as hallucinated = 0
  ✓ Aggregates non-implicit spans (contradiction, fabrication, unsupported) to hallucinated = 1
5. Custom Column Mapping Adapter:
  ✓ Transforms arbitrary tabular schemas using column config
6. Zero-Leakage Grouped Splitter Invariants:
  ✓ Guarantees empty intersection between train, validation, and test groups
  ✓ Guarantees reproducible splits with identical seed and variation with different seeds
7. Dataset Manager & Benchmarks:
  ✓ Curated benchmark datasets (HaluEval and RAGTruth) are seeded on startup
  ✓ Dataset export yields valid JSONL and CSV with proper quotes and header
========================================
Phase 5 Tests Finished: 14/14 Passed.
========================================
```

**Full Regression Status:**
- Phase 2 (Gemini Inference & Signal Extraction): **24/24 Passed**
- Phase 3 (Relational Dynamics & Feature Extraction): **7/7 Passed**
- Phase 5 (Dataset Engineering & Benchmark Foundation): **14/14 Passed**
- **Total Project Suite:** **45/45 Passed (100%)**
