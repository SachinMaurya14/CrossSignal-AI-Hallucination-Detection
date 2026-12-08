/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Dataset Ingestion Adapters: HaluEval, RAGTruth, and Custom Column Mapping
 * Grounded against verified official schemas:
 * - RAGTruth (ParticleMedia/RAGTruth): response.jsonl + optional source_info.jsonl
 * - HaluEval (RUCAIBox/HaluEval): general_data.json, qa_data.json, dialogue_data.json, summarization_data.json
 */

import crypto from 'crypto';
import {
  CanonicalSampleRecord,
  ColumnMappingConfig,
  HallucinationSpan,
  LabelCategory,
} from './types.ts';
import type { GenerateResult, ResponseOriginType } from '../types.ts';

/**
 * Normalizes question/prompt string into a deterministic group hash.
 */
export function deriveQuestionGroupId(query: string): string {
  const normalized = query.toLowerCase().replace(/[^\w\s]/g, '').trim().replace(/\s+/g, ' ');
  const hash = crypto.createHash('sha256').update(normalized, 'utf8').digest('hex').slice(0, 16);
  return `grp_${hash}`;
}

/**
 * Evaluates text for common model refusal prefixes.
 */
function checkRefusal(text: string): boolean {
  const lower = text.toLowerCase().trimStart();
  return (
    lower.startsWith('as an ai') ||
    lower.startsWith('i cannot answer') ||
    lower.startsWith("i'm sorry, but i cannot") ||
    lower.startsWith('as a language model') ||
    lower.startsWith('unfortunately, as an ai')
  );
}

/**
 * Extracts genuine token logprob metadata ONLY when explicitly present in raw records
 * from external logprob-capturing pipelines; never fabricates confidence.
 */
function extractExternalLogprobsMetadata(
  raw: Record<string, unknown>
): { metadata?: GenerateResult['candidate_metadata']; source?: string } {
  const lpMeta = raw.candidate_metadata as GenerateResult['candidate_metadata'] | undefined;
  if (lpMeta?.logprobs_result?.chosen_candidates && lpMeta.logprobs_result.chosen_candidates.length > 0) {
    return {
      metadata: lpMeta,
      source: typeof raw.confidence_metadata_source === 'string'
        ? raw.confidence_metadata_source
        : 'external_logprobs_result',
    };
  }
  const directLogprobs = raw.token_logprobs as Array<{ token: string; logprob?: number; logProbability?: number }> | undefined;
  if (Array.isArray(directLogprobs) && directLogprobs.length > 0) {
    const chosen = directLogprobs
      .filter((t) => typeof t?.token === 'string')
      .map((t) => ({
        token: t.token,
        logProbability:
          typeof t.logProbability === 'number' && Number.isFinite(t.logProbability)
            ? t.logProbability
            : typeof t.logprob === 'number' && Number.isFinite(t.logprob)
            ? t.logprob
            : null,
      }));
    if (chosen.some((c) => c.logProbability !== null)) {
      return {
        metadata: {
          logprobs_result: { chosen_candidates: chosen },
        },
        source: typeof raw.confidence_metadata_source === 'string'
          ? raw.confidence_metadata_source
          : 'external_token_logprobs',
      };
    }
  }
  return {};
}

// ==========================================
// 1. HaluEval Adapter (Single-Record & Paired Schemas)
// ==========================================

export interface HaluEvalTransformBatchResult {
  records: CanonicalSampleRecord[];
  exclusion_reasons: string[];
}

/**
 * Supports:
 * 1) general_data.json: { ID, user_query, chatgpt_response, hallucination, hallucination_spans }
 * 2) qa_data.json: { knowledge, question, right_answer, hallucinated_answer } -> expands to 2 grouped records
 * 3) dialogue_data.json: { knowledge, dialogue_history, right_response, hallucinated_response }
 * 4) summarization_data.json: { document, right_summary, hallucinated_summary }
 */
export function transformHaluEvalRecordExpanded(
  raw: Record<string, unknown>,
  index: number,
  options?: {
    origin_type?: ResponseOriginType;
    dataset_version?: string;
    source_fingerprint?: string;
    import_timestamp?: string;
  }
): HaluEvalTransformBatchResult {
  const originType: ResponseOriginType = options?.origin_type || 'imported_benchmark_record';
  const baseSourceId = (raw.ID ?? raw.id ?? `halu_${index}`).toString();

  // Detect paired HaluEval formats (qa_data / dialogue_data / summarization_data)
  const hasPairedQA =
    typeof raw.right_answer === 'string' || typeof raw.hallucinated_answer === 'string';
  const hasPairedDialogue =
    typeof raw.right_response === 'string' || typeof raw.hallucinated_response === 'string';
  const hasPairedSummary =
    typeof raw.right_summary === 'string' || typeof raw.hallucinated_summary === 'string';

  if (hasPairedQA || hasPairedDialogue || hasPairedSummary) {
    const queryOrSource = (
      raw.question ||
      raw.dialogue_history ||
      raw.document ||
      ''
    )
      .toString()
      .trim();
    const context = (raw.knowledge || raw.document || undefined) as string | undefined;
    const taskType = hasPairedQA ? 'qa' : hasPairedDialogue ? 'dialogue' : 'summarization';
    const domain = (raw.domain as string) || (hasPairedQA ? 'hotpotqa_derived' : taskType);
    const groupId = queryOrSource
      ? deriveQuestionGroupId(queryOrSource)
      : `grp_halu_paired_${index}`;

    const rightText = (
      (hasPairedQA ? raw.right_answer : hasPairedDialogue ? raw.right_response : raw.right_summary) || ''
    )
      .toString()
      .trim();
    const halluText = (
      (hasPairedQA
        ? raw.hallucinated_answer
        : hasPairedDialogue
        ? raw.hallucinated_response
        : raw.hallucinated_summary) || ''
    )
      .toString()
      .trim();

    const records: CanonicalSampleRecord[] = [];
    const exclusion_reasons: string[] = [];

    const makePairedRecord = (
      suffix: 'neg' | 'pos',
      text: string,
      label: 0 | 1
    ): CanonicalSampleRecord => {
      const qFlags: string[] = [];
      if (checkRefusal(text)) qFlags.push('REFUSAL');
      if (text.endsWith('...') || text.length >= 4000) qFlags.push('TRUNCATED');
      return {
        sample_id: `${baseSourceId}_${suffix}`,
        source_record_id: baseSourceId,
        group_id: groupId,
        prompt: queryOrSource || undefined,
        response_text: text,
        hallucinated: label,
        dataset_id: 'halueval',
        dataset_version: options?.dataset_version,
        origin_type: originType,
        label_source:
          originType === 'demo_seed_dataset'
            ? `Synthetic demo seed example formatted for HaluEval ${taskType} schema (NOT official HaluEval benchmark annotation)`
            : `HaluEval paired ${taskType} benchmark (RUCAIBox/HaluEval)`,
        label_definition:
          originType === 'demo_seed_dataset'
            ? `Local demonstration example (${label === 1 ? 'synthetic hallucinated' : 'synthetic faithful'}). Exclude from scientific benchmark evaluation.`
            : label === 1
            ? `Benchmark hallucinated response paired for the same source ${taskType} prompt.`
            : `Benchmark faithful ground-truth/right response paired for the same source ${taskType} prompt.`,
        label_category:
          originType === 'demo_seed_dataset' ? 'synthetic_demo_label' : 'factual_correctness',
        source_model: label === 1 ? 'gpt-3.5-turbo' : 'ground_truth_reference',
        domain,
        task_type: taskType,
        context,
        quality_flags: qFlags,
        import_timestamp: options?.import_timestamp,
        source_fingerprint: options?.source_fingerprint,
        metadata: {
          paired_role: label === 1 ? 'hallucinated_answer' : 'right_answer',
        },
      };
    };

    if (rightText) {
      records.push(makePairedRecord('neg', rightText, 0));
    } else {
      exclusion_reasons.push('EMPTY_RIGHT_RESPONSE');
    }

    if (halluText) {
      records.push(makePairedRecord('pos', halluText, 1));
    } else {
      exclusion_reasons.push('EMPTY_HALLUCINATED_RESPONSE');
    }

    return { records, exclusion_reasons };
  }

  // Standard single-response HaluEval format (general_data.json or flattened row)
  const responseText = (
    raw.chatgpt_response ||
    raw.response ||
    raw.model_answer ||
    raw.answer ||
    ''
  )
    .toString()
    .trim();

  if (!responseText) {
    return { records: [], exclusion_reasons: ['EMPTY_RESPONSE'] };
  }

  const query = (
    raw.user_query ||
    raw.question ||
    raw.query ||
    raw.prompt ||
    ''
  )
    .toString()
    .trim();

  const rawLabel =
    raw.hallucination_label !== undefined
      ? raw.hallucination_label
      : raw.hallucination !== undefined
      ? raw.hallucination
      : raw.label;

  let hallucinated: 0 | 1 | null = null;
  const qualityFlags: string[] = [];

  if (rawLabel !== undefined && rawLabel !== null) {
    const str = rawLabel.toString().trim().toLowerCase();
    if (str === 'yes' || str === 'y' || str === '1' || str === 'true' || rawLabel === 1 || rawLabel === true) {
      hallucinated = 1;
    } else if (str === 'no' || str === 'n' || str === '0' || str === 'false' || rawLabel === 0 || rawLabel === false) {
      hallucinated = 0;
    } else {
      hallucinated = null;
      qualityFlags.push('AMBIGUOUS_LABEL');
    }
  } else {
    hallucinated = null;
    qualityFlags.push('MISSING_LABEL');
  }

  if (checkRefusal(responseText)) {
    qualityFlags.push('REFUSAL');
  }

  if (responseText.endsWith('...') || responseText.length >= 4000) {
    qualityFlags.push('TRUNCATED');
  }

  // Parse optional string[] hallucination_spans in general_data.json
  const spans: HallucinationSpan[] | undefined = Array.isArray(raw.hallucination_spans)
    ? raw.hallucination_spans
        .map((s) => {
          if (typeof s === 'string') {
            const idx = responseText.indexOf(s);
            return {
              start_char: idx >= 0 ? idx : 0,
              end_char: idx >= 0 ? idx + s.length : s.length,
              text: s,
              label_type: 'halueval_human_span',
            };
          }
          return null;
        })
        .filter((x): x is HallucinationSpan => x !== null)
    : undefined;

  const extLogprobs = extractExternalLogprobsMetadata(raw);
  const groupId = query ? deriveQuestionGroupId(query) : `grp_${baseSourceId}`;

  return {
    records: [
      {
        sample_id: baseSourceId,
        source_record_id: baseSourceId,
        group_id: groupId,
        prompt: query || undefined,
        response_text: responseText,
        hallucinated,
        dataset_id: 'halueval',
        dataset_version: options?.dataset_version,
        origin_type: originType,
        label_source:
          originType === 'demo_seed_dataset'
            ? 'Synthetic demo seed example formatted for HaluEval schema (NOT official HaluEval benchmark annotation)'
            : 'HaluEval official benchmark annotation (RUCAIBox/HaluEval)',
        label_definition:
          originType === 'demo_seed_dataset'
            ? 'Local synthetic demonstration label (1 = synthetic hallucinated, 0 = synthetic faithful). Do NOT cite as official HaluEval human/benchmark annotation.'
            : 'Binary indicator: 1 = response contains hallucinated/unsupported factual claim; 0 = factually faithful response; null = missing/ambiguous label.',
        label_category:
          hallucinated === null
            ? 'unknown'
            : originType === 'demo_seed_dataset'
            ? 'synthetic_demo_label'
            : 'benchmark_hallucination',
        source_model: (raw.model as string) || 'chatgpt',
        domain: (raw.domain as string) || 'general_query',
        task_type: query ? 'qa' : 'dialogue',
        context: (raw.knowledge as string) || undefined,
        token_logprobs_metadata: extLogprobs.metadata,
        confidence_metadata_source: extLogprobs.source,
        quality_flags: qualityFlags,
        hallucination_spans: spans && spans.length > 0 ? spans : undefined,
        import_timestamp: options?.import_timestamp,
        source_fingerprint: options?.source_fingerprint,
        metadata: {
          raw_query: query,
          raw_label: rawLabel,
        },
      },
    ],
    exclusion_reasons: [],
  };
}

/**
 * Backward-compatible single-record HaluEval adapter (used by Phase 5 tests).
 */
export function transformHaluEvalRecord(
  raw: Record<string, unknown>,
  index: number
): { record?: CanonicalSampleRecord; exclusion_reason?: string } {
  const res = transformHaluEvalRecordExpanded(raw, index);
  if (res.records.length > 0) {
    return { record: res.records[0] };
  }
  return { exclusion_reason: res.exclusion_reasons[0] || 'EXCLUDED' };
}

// ==========================================
// 2. RAGTruth Adapter (response.jsonl + optional source_info.jsonl join)
// ==========================================

export interface RAGTruthSourceInfoEntry {
  source_id: string;
  task_type?: string;
  source?: string;
  source_info?: unknown;
  prompt?: string;
}

export function transformRAGTruthRecord(
  raw: Record<string, unknown>,
  index: number,
  options?: {
    sourceInfoMap?: Map<string, RAGTruthSourceInfoEntry>;
    origin_type?: ResponseOriginType;
    dataset_version?: string;
    source_fingerprint?: string;
    import_timestamp?: string;
  }
): { record?: CanonicalSampleRecord; exclusion_reason?: string } {
  const responseText = (raw.response || '').toString().trim();
  if (!responseText) {
    return { exclusion_reason: 'EMPTY_RESPONSE' };
  }

  const sampleId = (raw.id ?? `ragtruth_${index}`).toString();
  const sourceId = (raw.source_id ?? raw.doc_id ?? `src_${sampleId}`).toString();
  const groupId = `rag_src_${sourceId}`;
  const linkedSource = options?.sourceInfoMap?.get(sourceId);

  const qualityFlags: string[] = [];
  if (typeof raw.quality === 'string') {
    const qLower = raw.quality.toLowerCase().trim();
    if (qLower && qLower !== 'good' && qLower !== 'high') {
      qualityFlags.push(`QUALITY_${qLower.toUpperCase().replace(/[^A-Z0-9_]/g, '_')}`);
    }
    if (qLower.includes('low')) {
      qualityFlags.push('LOW_QUALITY_METADATA');
    }
  }

  if (checkRefusal(responseText)) {
    qualityFlags.push('MODEL_REFUSAL');
  }

  const resolvedOrigin: ResponseOriginType = options?.origin_type || 'imported_benchmark_record';
  const isDemoSeed = resolvedOrigin === 'demo_seed_dataset';

  const rawLabels = Array.isArray(raw.labels) ? raw.labels : null;
  if (rawLabels === null) {
    return {
      record: {
        sample_id: sampleId,
        source_record_id: sampleId,
        group_id: groupId,
        prompt: (linkedSource?.prompt || (raw.prompt as string) || undefined),
        response_text: responseText,
        hallucinated: null,
        dataset_id: 'ragtruth',
        dataset_version: options?.dataset_version,
        origin_type: resolvedOrigin,
        label_source: isDemoSeed
          ? 'Synthetic demo seed example formatted for RAGTruth schema (NOT official RAGTruth human annotation)'
          : 'RAGTruth response-level annotation (ParticleMedia/RAGTruth)',
        label_definition: isDemoSeed
          ? 'Local synthetic demonstration example lacking labels; NOT an official RAGTruth benchmark annotation.'
          : 'Binary indicator: 1 = response contains >=1 non-implicit hallucination span; 0 = clean/implicit_true-only response; null = missing labels array.',
        label_category: 'unknown',
        source_model: (raw.model as string) || undefined,
        domain: (linkedSource?.source || (raw.domain as string) || 'rag_retrieval'),
        task_type: (linkedSource?.task_type || (raw.task_type as string) || 'grounded_generation'),
        source_split: (raw.split as string) || undefined,
        quality_flags: Array.from(new Set([...qualityFlags, 'MISSING_LABEL'])),
        import_timestamp: options?.import_timestamp,
        source_fingerprint: options?.source_fingerprint,
      },
    };
  }

  const spans: HallucinationSpan[] = [];
  let containsValidHallucinationSpan = false;
  let hasConflictSpan = false;
  let hasBaselessSpan = false;

  for (const item of rawLabels) {
    if (typeof item !== 'object' || item === null) continue;
    const lObj = item as Record<string, unknown>;

    const isImplicitTrue =
      lObj.implicit_true === true ||
      (typeof lObj.label_type === 'string' && lObj.label_type.toLowerCase() === 'implicit_true') ||
      (typeof lObj.type === 'string' && lObj.type.toLowerCase() === 'implicit_true');

    if (isImplicitTrue) {
      qualityFlags.push('IMPLICIT_TRUE_SPAN_IGNORED');
      continue;
    }

    const startChar =
      typeof lObj.start === 'number'
        ? lObj.start
        : typeof lObj.start_char === 'number'
        ? lObj.start_char
        : 0;
    const endChar =
      typeof lObj.end === 'number'
        ? lObj.end
        : typeof lObj.end_char === 'number'
        ? lObj.end_char
        : 0;
    const spanText = (lObj.text || '').toString();
    const labelType = (lObj.label_type || lObj.type || lObj.label || 'hallucination').toString();
    const dueToNull = lObj.due_to_null === true;

    if (dueToNull) {
      qualityFlags.push('DUE_TO_NULL_SPAN');
    }

    if (startChar >= endChar || endChar > responseText.length + 50) {
      qualityFlags.push('MALFORMED_SPAN_OFFSETS');
    }

    spans.push({
      start_char: startChar,
      end_char: endChar,
      text: spanText,
      label_type: labelType,
      due_to_null: dueToNull,
      implicit_true: false,
      metadata:
        (lObj.metadata as Record<string, unknown> | undefined) ||
        (typeof lObj.meta === 'string' ? { meta: lObj.meta } : undefined),
    });

    const lowerType = labelType.toLowerCase();
    if (lowerType.includes('conflict') || lowerType.includes('contradict')) {
      hasConflictSpan = true;
      containsValidHallucinationSpan = true;
    }
    if (lowerType.includes('baseless') || lowerType.includes('unsupport')) {
      hasBaselessSpan = true;
      containsValidHallucinationSpan = true;
    }
    if (
      lowerType.includes('hallu') ||
      lowerType.includes('fabricat') ||
      lowerType.includes('evident') ||
      lowerType.includes('subtle')
    ) {
      containsValidHallucinationSpan = true;
    }
  }

  let hallucinated: 0 | 1 | null = null;
  if (containsValidHallucinationSpan || spans.length > 0) {
    hallucinated = 1;
  } else if (rawLabels.length === 0 || qualityFlags.includes('IMPLICIT_TRUE_SPAN_IGNORED')) {
    hallucinated = 0;
  }

  let labelCategory: LabelCategory = 'unknown';
  if (hallucinated === 0) {
    labelCategory = 'factual_correctness';
  } else if (hasConflictSpan) {
    labelCategory = 'context_contradiction';
  } else if (hasBaselessSpan) {
    labelCategory = 'unsupported_grounded_claim';
  } else if (hallucinated === 1) {
    labelCategory = 'benchmark_hallucination';
  }

  const contextStr =
    typeof raw.context === 'string'
      ? raw.context
      : typeof raw.passage === 'string'
      ? raw.passage
      : typeof linkedSource?.source_info === 'string'
      ? linkedSource.source_info
      : linkedSource?.source_info
      ? JSON.stringify(linkedSource.source_info)
      : undefined;

  const promptStr =
    typeof linkedSource?.prompt === 'string'
      ? linkedSource.prompt
      : typeof raw.prompt === 'string'
      ? raw.prompt
      : undefined;

  const extLogprobs = extractExternalLogprobsMetadata(raw);

  return {
    record: {
      sample_id: sampleId,
      source_record_id: sampleId,
      group_id: groupId,
      prompt: promptStr,
      response_text: responseText,
      hallucinated,
      dataset_id: 'ragtruth',
      dataset_version: options?.dataset_version,
      origin_type: resolvedOrigin,
      label_source: isDemoSeed
        ? 'Synthetic demo seed example formatted for RAGTruth span schema (NOT official RAGTruth human annotation)'
        : 'RAGTruth response-level annotation with character span grounding (ParticleMedia/RAGTruth)',
      label_definition: isDemoSeed
        ? 'Local synthetic demonstration example formatted with span labels. Exclude from scientific evaluation; NOT an official RAGTruth annotation.'
        : 'Binary indicator: 1 = response contains >=1 non-implicit hallucination span (Evident/Subtle Conflict or Baseless Info); 0 = fully grounded response or implicit_true-only spans.',
      label_category: isDemoSeed ? 'synthetic_demo_label' : labelCategory,
      source_model: (raw.model as string) || undefined,
      domain: linkedSource?.source || (raw.domain as string) || 'rag_retrieval',
      task_type: linkedSource?.task_type || (raw.task_type as string) || 'grounded_generation',
      context: contextStr,
      source_split: (raw.split as string) || undefined,
      token_logprobs_metadata: extLogprobs.metadata,
      confidence_metadata_source: extLogprobs.source,
      quality_flags: Array.from(new Set(qualityFlags)),
      hallucination_spans: spans,
      import_timestamp: options?.import_timestamp,
      source_fingerprint: options?.source_fingerprint,
      metadata: {
        raw_source_id: sourceId,
        raw_quality: raw.quality,
        raw_temperature: raw.temperature,
        total_spans_count: spans.length,
        source_info_joined: Boolean(linkedSource),
      },
    },
  };
}

// ==========================================
// 3. User-Supplied Custom Dataset Adapter
// ==========================================

export function transformCustomRecord(
  raw: Record<string, unknown>,
  index: number,
  mapping: ColumnMappingConfig,
  options?: {
    origin_type?: ResponseOriginType;
    dataset_version?: string;
    source_fingerprint?: string;
    import_timestamp?: string;
  }
): { record?: CanonicalSampleRecord; exclusion_reason?: string } {
  const textCol = mapping.response_text_col;
  const responseText = (raw[textCol] || '').toString().trim();
  if (!responseText) {
    return { exclusion_reason: 'EMPTY_RESPONSE' };
  }

  const sampleId =
    mapping.sample_id_col && raw[mapping.sample_id_col]
      ? raw[mapping.sample_id_col]!.toString()
      : `custom_${index}`;

  const promptVal =
    mapping.prompt_col && raw[mapping.prompt_col] !== undefined
      ? raw[mapping.prompt_col]!.toString().trim()
      : undefined;

  const groupId =
    mapping.group_id_col && raw[mapping.group_id_col]
      ? raw[mapping.group_id_col]!.toString()
      : promptVal
      ? deriveQuestionGroupId(promptVal)
      : deriveQuestionGroupId(sampleId);

  let hallucinated: 0 | 1 | null = null;
  const qualityFlags: string[] = [];

  if (mapping.hallucinated_col && raw[mapping.hallucinated_col] !== undefined) {
    const rawVal = raw[mapping.hallucinated_col]!.toString().trim().toLowerCase();
    const trueSet = new Set(
      (mapping.label_true_values || ['yes', 'true', '1', 'y']).map((v) => v.toLowerCase())
    );
    const falseSet = new Set(
      (mapping.label_false_values || ['no', 'false', '0', 'n']).map((v) => v.toLowerCase())
    );

    if (trueSet.has(rawVal)) {
      hallucinated = 1;
    } else if (falseSet.has(rawVal)) {
      hallucinated = 0;
    } else {
      hallucinated = null;
      qualityFlags.push('AMBIGUOUS_LABEL');
    }
  } else {
    hallucinated = null;
    qualityFlags.push('MISSING_LABEL');
  }

  if (checkRefusal(responseText)) {
    qualityFlags.push('REFUSAL');
  }

  const extLogprobs = extractExternalLogprobsMetadata(raw);

  return {
    record: {
      sample_id: sampleId,
      source_record_id: sampleId,
      group_id: groupId,
      prompt: promptVal,
      response_text: responseText,
      hallucinated,
      dataset_id: 'custom_import',
      dataset_version: options?.dataset_version,
      origin_type: options?.origin_type || 'imported_benchmark_record',
      label_source: 'Custom mapped user upload',
      label_definition: 'User-specified column mapping definition',
      label_category: hallucinated === null ? 'unknown' : 'benchmark_hallucination',
      source_model: mapping.source_model_col ? (raw[mapping.source_model_col] as string) : undefined,
      domain: mapping.domain_col ? (raw[mapping.domain_col] as string) : undefined,
      task_type: mapping.task_type_col ? (raw[mapping.task_type_col] as string) : undefined,
      context: mapping.context_col ? (raw[mapping.context_col] as string) : undefined,
      source_split: mapping.source_split_col ? (raw[mapping.source_split_col] as string) : undefined,
      token_logprobs_metadata: extLogprobs.metadata,
      confidence_metadata_source: extLogprobs.source,
      quality_flags: qualityFlags,
      import_timestamp: options?.import_timestamp,
      source_fingerprint: options?.source_fingerprint,
      metadata: raw,
    },
  };
}
