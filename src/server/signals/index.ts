/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Signal Extraction Orchestrator
 * Integrates deterministic segmentation, semantic dynamics, monotonic confidence dynamics,
 * and structural dynamics into a unified provenance-tracked extraction result.
 */

import { segmentResponse } from '../segmenter.ts';
import {
  SIGNAL_SCHEMA_VERSION,
  SignalExtractionRequest,
  SignalExtractionResult,
  UnitSignals,
} from '../types.ts';
import { extractConfidenceDynamics } from './confidence.ts';
import { extractSemanticDynamics } from './semantic.ts';
import { extractStructuralDynamics } from './structural.ts';

/**
 * Extracts S, C, and T signals from an existing response text.
 * IMPORTANT: This function NEVER calls generateContent or triggers new LLM generation.
 */
export async function extractSignalsFromResponse(
  request: SignalExtractionRequest,
  options?: {
    apiKey?: string;
    mockEmbeddings?: number[][];
    throwOnSemanticError?: boolean;
  }
): Promise<SignalExtractionResult> {
  const startTime = Date.now();
  const warnings: string[] = [];

  const sampleId = request.sample_id || `sample_${Date.now()}`;
  const responseText = request.response_text || '';

  if (!responseText.trim()) {
    return {
      schema_version: SIGNAL_SCHEMA_VERSION,
      sample_id: sampleId,
      origin_type: request.origin_type,
      unit_count: 0,
      units: [],
      signals_extracted: {
        semantic: false,
        confidence: false,
        structural: false,
      },
      overall_confidence_available: false,
      incomplete_signal_status: false,
      duration_ms: Date.now() - startTime,
      warnings: ['Supplied response_text was empty. Extracted 0 sentence units.'],
    };
  }

  // 1. Deterministic sentence segmentation
  const units = segmentResponse(responseText);
  for (const u of units) {
    if (u.uncertain_boundary_warning) {
      warnings.push(`Unit ${u.unit_index}: ${u.uncertain_boundary_warning}`);
    }
  }

  const includeSemantic = request.options?.include_semantic ?? true;
  const includeConfidence = request.options?.include_confidence ?? true;
  const includeStructural = request.options?.include_structural ?? true;

  // 2. Extract structural dynamics (local, deterministic)
  const structuralValues = includeStructural
    ? extractStructuralDynamics(units)
    : null;

  // 3. Extract confidence dynamics using monotonic offset-based alignment
  let confidenceResult: ReturnType<typeof extractConfidenceDynamics> | null = null;
  if (includeConfidence) {
    confidenceResult = extractConfidenceDynamics(units, request.generation_metadata, {
      responseText,
    });
    if (!confidenceResult.overall_confidence_available && confidenceResult.unavailable_reason) {
      warnings.push(confidenceResult.unavailable_reason);
    } else if (confidenceResult.alignment_status === 'PARTIAL') {
      warnings.push(
        `Partial token alignment coverage (tokens: ${(confidenceResult.token_coverage_ratio * 100).toFixed(1)}%, chars: ${(confidenceResult.char_coverage_ratio * 100).toFixed(1)}%).`
      );
    }
  }

  // 4. Extract semantic dynamics (via embedContent)
  let semanticValues: Awaited<ReturnType<typeof extractSemanticDynamics>> | null = null;
  let embeddingUsage: SignalExtractionResult['embedding_usage'] = undefined;

  if (includeSemantic) {
    try {
      semanticValues = await extractSemanticDynamics(units, {
        model: request.options?.embedding_model,
        apiKey: options?.apiKey,
        mockEmbeddings: options?.mockEmbeddings,
      });
      embeddingUsage = {
        call_count: semanticValues.call_count,
        model: semanticValues.model,
        units_embedded: semanticValues.units_embedded,
      };
    } catch (err: unknown) {
      if (options?.throwOnSemanticError) {
        throw err;
      }
      const msg = err instanceof Error ? err.message : String(err);
      warnings.push(`Semantic embedding extraction failed: ${msg}`);
      semanticValues = null;
    }
  }

  // 5. Combine into per-unit signal records
  const unitSignals: UnitSignals[] = units.map((u, idx) => ({
    unit_index: u.unit_index,
    text: u.text,
    semantic: semanticValues ? semanticValues.values[idx] : null,
    confidence: confidenceResult ? confidenceResult.values[idx] : null,
    structural: structuralValues ? structuralValues[idx] : null,
  }));

  const overallConfidenceAvailable = confidenceResult
    ? confidenceResult.overall_confidence_available
    : false;

  const incompleteSignalStatus =
    (includeConfidence && !overallConfidenceAvailable) ||
    (includeSemantic && !semanticValues);

  return {
    schema_version: SIGNAL_SCHEMA_VERSION,
    sample_id: sampleId,
    origin_type: request.origin_type,
    unit_count: units.length,
    units: unitSignals,
    signals_extracted: {
      semantic: Boolean(semanticValues),
      confidence: Boolean(confidenceResult?.overall_confidence_available),
      structural: Boolean(structuralValues),
    },
    overall_confidence_available: overallConfidenceAvailable,
    confidence_alignment: confidenceResult
      ? {
          status: confidenceResult.alignment_status,
          token_coverage_ratio: confidenceResult.token_coverage_ratio,
          char_coverage_ratio: confidenceResult.char_coverage_ratio,
          matched_tokens: confidenceResult.total_aligned_tokens,
          total_tokens:
            confidenceResult.total_aligned_tokens + confidenceResult.total_unaligned_tokens,
          invalid_logprob_tokens: confidenceResult.invalid_logprob_tokens,
          rejected_reason:
            confidenceResult.alignment_status === 'REJECTED_UNRELIABLE'
              ? confidenceResult.unavailable_reason
              : null,
        }
      : undefined,
    incomplete_signal_status: incompleteSignalStatus,
    duration_ms: Date.now() - startTime,
    warnings,
    embedding_usage: embeddingUsage,
  };
}
