/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Detect Hallucination View — Primary online single-pass hallucination detector
 * and secondary offline benchmark demonstration screen.
 */

import React, { useState } from 'react';
import { ChevronDown } from 'lucide-react';
import type { FeatureExtractionOutput } from '../../server/features.ts';
import type { PredictionResult, TrainedModelArtifact } from '../../server/ml/types.ts';
import type { GenerateResult, SignalExtractionResult } from '../../server/types.ts';
import {
  explainFeatureContribution,
  formatDatasetDisplayName,
  formatDetectorOptionLabel,
  type AnalysisStage,
  type ImportedSampleContext,
  type ModelsSnapshotResponse,
  type OfflineDemoSampleItem,
} from '../../types/ui.ts';

export type DetectMode = 'generate' | 'paste' | 'offline';

interface DetectHallucinationViewProps {
  mode: DetectMode;
  onModeChange: (m: DetectMode) => void;
  questionText: string;
  onQuestionTextChange: (val: string) => void;
  pastedAnswerText: string;
  onPastedAnswerTextChange: (val: string) => void;
  curatedPrompts: Array<{ title: string; prompt: string }>;
  offlineSamples: OfflineDemoSampleItem[];
  selectedOfflineSampleId: string;
  onSelectOfflineSample: (sample: OfflineDemoSampleItem) => void;
  modelsSnapshot: ModelsSnapshotResponse | null;
  selectedModel: string;
  onSelectedModelChange: (id: string) => void;
  onProbeModelCapabilities: () => void;
  isProbingModels: boolean;
  requestLogprobs: boolean;
  onRequestLogprobsChange: (v: boolean) => void;
  relationalLambda: number;
  onLambdaChange: (v: number) => void;
  trainedModels: TrainedModelArtifact[];
  selectedDetectorId: string;
  activeDetectorId: string;
  onSelectedDetectorChange: (id: string) => void;
  onRunGenerate: () => void;
  onRetryWithoutLogprobs: () => void;
  onRunPasteAnalyze: () => void;
  onRetryAnalysisOnly: () => void;
  onRunBasicMarginalAnalysis: (marginalModelId: string) => void;
  onRunBasicStructuralAnalysis: () => void;
  hasStructuralDetector: boolean;
  isBusy: boolean;
  analysisStage: AnalysisStage;
  usedBasicAnalysis: boolean;
  errorDetails: { code: string; message: string; actionable?: string; technicalDetail?: string } | null;
  generationResult: GenerateResult | null;
  importedSampleContext: ImportedSampleContext | null;
  extractionResult: SignalExtractionResult | null;
  featuresResult: FeatureExtractionOutput | null;
  detectorPrediction: PredictionResult | null;
  isPredicting: boolean;
  onViewSignals: () => void;
}

function getFriendlyErrorBanner(
  err: NonNullable<DetectHallucinationViewProps['errorDetails']>,
  hasGeneratedAnswer: boolean
): { title: string; body: string; suggestOffline: boolean } {
  const code = err.code || '';
  const msg = err.message || '';

  if (
    code === 'AUTHENTICATION_REQUIRED' ||
    code === 'AUTH_ERROR' ||
    code === 'HTTP_401' ||
    code === 'HTTP_403' ||
    /GEMINI_API_KEY|unauthenticated|api key/i.test(msg)
  ) {
    return {
      title: 'Authentication required',
      body: 'Server API credentials are missing or lack permission. Verify server configuration or use Offline demo.',
      suggestOffline: true,
    };
  }

  if (
    code === 'QUOTA_EXCEEDED' ||
    code === 'HTTP_429' ||
    /quota|429|RESOURCE_EXHAUSTED/i.test(msg)
  ) {
    return hasGeneratedAnswer
      ? {
          title: 'Embedding API quota exhausted',
          body: 'Your AI answer was generated and preserved below, but the external embedding service (gemini-embedding-2) has reached its daily quota limit. You can retry full analysis without regenerating, run basic structural analysis (M3-T, zero embedding calls), or open Offline demo.',
          suggestOffline: true,
        }
      : {
          title: 'API quota exhausted',
          body: 'The external Gemini API quota limit has been reached. You can run basic structural analysis (M3-T, zero embedding calls) on a pasted answer or inspect cached analyses in Offline demo.',
          suggestOffline: true,
        };
  }

  if (code === 'SERVER_TIMEOUT') {
    return hasGeneratedAnswer
      ? {
          title: 'Embedding service unavailable',
          body: 'Signal analysis timed out before completing. Your generated answer is preserved below and you can retry full analysis without regenerating or run basic structural analysis.',
          suggestOffline: true,
        }
      : {
          title: 'Generation service unavailable',
          body: 'The target generation request timed out. Try again, paste an AI answer, or open Offline demo.',
          suggestOffline: true,
        };
  }

  if (
    code === 'EMBEDDING_SERVICE_UNAVAILABLE' ||
    code === 'EMBEDDING_MODEL_NOT_FOUND' ||
    code === 'UNSUPPORTED_EMBEDDING_MODEL' ||
    code === 'SIGNAL_EXTRACTION_FAILED' ||
    code === 'EXTRACTION_ERROR' ||
    code === 'DIRECT_EXTRACTION_FAILED' ||
    /embed/i.test(code + ' ' + msg)
  ) {
    return {
      title: 'Embedding service unavailable',
      body:
        err.actionable ||
        'Sentence embeddings could not be retrieved from the embedding service. You can retry full analysis, run basic structural analysis (M3-T), or open Offline demo.',
      suggestOffline: true,
    };
  }

  if (
    code === 'MODEL_HIGH_DEMAND' ||
    code === 'GENERATION_SERVICE_UNAVAILABLE' ||
    code === 'MODEL_NOT_FOUND' ||
    code === 'GENERATION_FAILED' ||
    code === 'HTTP_503'
  ) {
    return {
      title: 'Generation service unavailable',
      body: 'The target generation model is temporarily unavailable or experiencing high demand. You can paste an AI answer or open Offline demo.',
      suggestOffline: true,
    };
  }

  if (code === 'PREVIEW_AUTH_COOKIE_REQUIRED') {
    return {
      title: 'Preview session verification required',
      body:
        err.actionable ||
        'Reload the page to refresh preview session cookies, or allow cookies for this preview frame.',
      suggestOffline: true,
    };
  }

  if (
    code === 'SERVER_UNREACHABLE' ||
    code === 'UNEXPECTED_HTML_RESPONSE' ||
    code === 'INVALID_JSON_RESPONSE'
  ) {
    return {
      title: 'Unable to reach the analysis server',
      body:
        err.actionable ||
        'Reload the page or switch to Offline demo to inspect cached analyses.',
      suggestOffline: true,
    };
  }

  if (
    code === 'MODEL_ARTIFACT_NOT_FOUND' ||
    code === 'INCOMPATIBLE_MODEL' ||
    code === 'NO_COMPATIBLE_DETECTOR'
  ) {
    return {
      title: 'No compatible trained detector',
      body: err.message || 'The selected detector artifact is unavailable or incompatible with this response.',
      suggestOffline: false,
    };
  }

  if (/INSUFFICIENT|DEGENERATE|too short/i.test(code + ' ' + msg)) {
    return {
      title: 'Insufficient signal observations',
      body: err.message || 'Not enough distinct signal observations are available for full analysis.',
      suggestOffline: false,
    };
  }

  return {
    title: 'Analysis could not be completed',
    body: err.message || 'An unexpected error occurred during analysis.',
    suggestOffline: false,
  };
}

function classifyUnavailableReason(params: {
  extractionResult: SignalExtractionResult | null;
  featuresResult: FeatureExtractionOutput | null;
  detectorPrediction: PredictionResult | null;
  trainedModels: TrainedModelArtifact[];
}): {
  category:
    | 'insufficient_sentences'
    | 'insufficient_semantic'
    | 'degenerate_variation'
    | 'missing_features'
    | 'model_incompatible'
    | 'no_compatible_detector';
  heading: string;
  explanation: string;
} {
  const { extractionResult, featuresResult, detectorPrediction, trainedModels } = params;

  if (trainedModels.length === 0) {
    return {
      category: 'no_compatible_detector',
      heading: 'No compatible trained detector available',
      explanation: 'No persisted trained detector artifacts were found on the server.',
    };
  }

  if (detectorPrediction?.status === 'INCOMPATIBLE_MODEL') {
    return {
      category: 'model_incompatible',
      heading: 'Selected detector is incompatible with these signals',
      explanation: detectorPrediction.status_reason,
    };
  }

  if (extractionResult && extractionResult.unit_count < 3) {
    return {
      category: 'insufficient_sentences',
      heading: 'This response is too short for full cross-signal analysis',
      explanation: `Only ${extractionResult.unit_count} sentence${
        extractionResult.unit_count === 1 ? '' : 's'
      } detected. Cross-signal relational comparison requires at least 3 sentences so there are multiple sentence transitions.`,
    };
  }

  if (extractionResult && !extractionResult.signals_extracted.semantic) {
    return {
      category: 'insufficient_semantic',
      heading: 'Insufficient semantic observations',
      explanation:
        'Sentence embeddings were not available to measure meaning changes across sentences.',
    };
  }

  if (featuresResult) {
    const semStatus = featuresResult.normalization_status.semantic.status;
    const strStatus = featuresResult.normalization_status.structural.status;
    if (semStatus === 'DEGENERATE_SCALE_ZERO_MAD' || strStatus === 'DEGENERATE_SCALE_ZERO_MAD') {
      return {
        category: 'degenerate_variation',
        heading: 'Constant or degenerate signal variation',
        explanation:
          'Sentence meaning or structural measurements show zero variation (MAD = 0) across transitions, so normalized cross-signal comparisons are undefined.',
      };
    }
    if (
      semStatus === 'INSUFFICIENT_OBSERVATIONS' ||
      semStatus === 'MISSING_SOURCE' ||
      strStatus === 'INSUFFICIENT_OBSERVATIONS' ||
      strStatus === 'MISSING_SOURCE'
    ) {
      return {
        category: 'insufficient_semantic',
        heading: 'Insufficient signal observations',
        explanation:
          'Too few valid non-null transitions were produced to compute relational features.',
      };
    }
  }

  return {
    category: 'missing_features',
    heading: 'Missing required features for full detector',
    explanation:
      detectorPrediction?.status_reason ||
      'Required marginal or relational predictors are undefined for this response.',
  };
}

function findCompatibleMarginalDetector(
  trainedModels: TrainedModelArtifact[],
  featuresResult: FeatureExtractionOutput | null,
  excludeModelId: string,
  sampleEmbeddingModel?: string | null
): TrainedModelArtifact | null {
  if (!featuresResult) return null;
  const hasSemanticMarginal =
    featuresResult.B.valid_semantic_transitions >= 1 &&
    featuresResult.B.B_semantic_mean !== null;
  const hasStructuralMarginal =
    featuresResult.B.valid_structural_units >= 1 &&
    featuresResult.B.B_structural_mean !== null;

  const isEmbeddingCompatible = (m: TrainedModelArtifact) => {
    if (!sampleEmbeddingModel || !m.embedding_model) return true;
    return m.embedding_model === sampleEmbeddingModel;
  };

  const candidates = trainedModels.filter((m) => m.model_id !== excludeModelId && !m.is_demo_synthetic);

  if (hasSemanticMarginal && hasStructuralMarginal) {
    const m4 =
      candidates.find(
        (m) =>
          m.experimental_model_id === 'M4-ST' &&
          m.development_only_test_locked &&
          isEmbeddingCompatible(m)
      ) ||
      candidates.find(
        (m) => m.experimental_model_id === 'M4-ST' && isEmbeddingCompatible(m)
      );
    if (m4) return m4;
  }

  if (hasStructuralMarginal) {
    const m3 = candidates.find((m) => m.experimental_model_id === 'M3-T');
    if (m3) return m3;
  }

  if (hasSemanticMarginal) {
    const m2 = candidates.find(
      (m) => m.experimental_model_id === 'M2-S' && isEmbeddingCompatible(m)
    );
    if (m2) return m2;
  }

  return null;
}

function formatStageLabel(stage: AnalysisStage): string {
  switch (stage) {
    case 'generating':
      return 'Generating answer...';
    case 'analysing_signals':
      return 'Analysing signals...';
    case 'evaluating':
      return 'Evaluating response...';
    default:
      return '';
  }
}

export function DetectHallucinationView(props: DetectHallucinationViewProps) {
  const {
    mode,
    onModeChange,
    questionText,
    onQuestionTextChange,
    pastedAnswerText,
    onPastedAnswerTextChange,
    curatedPrompts,
    offlineSamples,
    selectedOfflineSampleId,
    onSelectOfflineSample,
    modelsSnapshot,
    selectedModel,
    onSelectedModelChange,
    onProbeModelCapabilities,
    isProbingModels,
    requestLogprobs,
    onRequestLogprobsChange,
    relationalLambda,
    onLambdaChange,
    trainedModels,
    selectedDetectorId,
    activeDetectorId,
    onSelectedDetectorChange,
    onRunGenerate,
    onRetryWithoutLogprobs,
    onRunPasteAnalyze,
    onRetryAnalysisOnly,
    onRunBasicMarginalAnalysis,
    onRunBasicStructuralAnalysis,
    hasStructuralDetector,
    isBusy,
    analysisStage,
    usedBasicAnalysis,
    errorDetails,
    generationResult,
    importedSampleContext,
    extractionResult,
    featuresResult,
    detectorPrediction,
    isPredicting,
    onViewSignals,
  } = props;

  const [revealBenchmarkLabel, setRevealBenchmarkLabel] = useState(false);

  const responseTextToShow =
    generationResult?.response_text ||
    importedSampleContext?.response_text ||
    (extractionResult?.units ? extractionResult.units.map((u) => u.text).join(' ') : null) ||
    null;

  const hasUnavailableRelationalOrPrediction =
    !isBusy &&
    Boolean(extractionResult) &&
    ((featuresResult !== null && !featuresResult.R.relational_available) ||
      detectorPrediction?.status === 'INSUFFICIENT_SIGNAL' ||
      detectorPrediction?.status === 'INELIGIBLE' ||
      detectorPrediction?.status === 'INCOMPATIBLE_MODEL');

  // Show unavailable block whenever relational features or selected model cannot produce a PREDICTION
  const isPredictionBlocked =
    !isBusy &&
    detectorPrediction?.status !== 'PREDICTED' &&
    hasUnavailableRelationalOrPrediction;

  const unavailableInfo = isPredictionBlocked
    ? classifyUnavailableReason({
        extractionResult,
        featuresResult,
        detectorPrediction,
        trainedModels,
      })
    : null;

  const compatibleMarginalDetector = isPredictionBlocked
    ? findCompatibleMarginalDetector(
        trainedModels,
        featuresResult,
        activeDetectorId,
        extractionResult?.embedding_usage?.model || null
      )
    : null;

  const friendlyErr = errorDetails
    ? getFriendlyErrorBanner(errorDetails, Boolean(generationResult))
    : null;

  const isCalibrated =
    detectorPrediction?.calibration_status === 'AVAILABLE' &&
    detectorPrediction?.calibrated_probability !== null;
  const activeProb = detectorPrediction?.active_probability ?? null;
  const threshold = detectorPrediction?.decision_threshold ?? null;
  const isAboveThreshold =
    activeProb !== null && threshold !== null ? activeProb >= threshold : false;
  const isNearThreshold =
    activeProb !== null && threshold !== null ? Math.abs(activeProb - threshold) < 0.05 : false;

  const activeModelMeta =
    trainedModels.find((m) => m.model_id === (detectorPrediction?.model_id || activeDetectorId)) ||
    trainedModels.find((m) => m.model_id === selectedDetectorId) ||
    null;
  const isMarginalOnlyModel =
    usedBasicAnalysis ||
    activeModelMeta?.family === 'marginal' ||
    activeModelMeta?.family === 'single_signal';

  const positiveFactors = (detectorPrediction?.interpretability?.feature_contributions || [])
    .filter((fc) => fc.contribution > 1e-6)
    .sort((a, b) => b.contribution - a.contribution)
    .slice(0, 3);

  const negativeFactors = (detectorPrediction?.interpretability?.feature_contributions || [])
    .filter((fc) => fc.contribution < -1e-6)
    .sort((a, b) => a.contribution - b.contribution)
    .slice(0, 3);

  const currentStageText = formatStageLabel(analysisStage);

  const activeInputNotEmpty =
    mode === 'generate' ? questionText.trim().length > 0 : pastedAnswerText.trim().length > 0;

  return (
    <div className="space-y-5 min-w-0">
      {/* Primary Input Card */}
      <section className="cs-card p-4 sm:p-6 space-y-4 min-w-0">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 border-b border-[#DCE2E8] pb-4">
          <div className="min-w-0">
            <h2 className="text-base font-semibold text-[#162638]">Detect Hallucination</h2>
            <p className="text-xs text-[#64748B] mt-0.5">
              {mode === 'generate'
                ? 'Ask a question to generate one AI answer and analyse its hallucination risk.'
                : mode === 'paste'
                ? 'Paste an already generated AI answer to analyse its signals and risk.'
                : 'Inspect persisted benchmark responses using cached features with zero API calls.'}
            </p>
          </div>

          {/* Two Primary Input Modes + Secondary Offline Demo */}
          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex border border-[#DCE2E8] rounded bg-[#F4F6F9] p-0.5 text-xs">
              {(
                [
                  { id: 'generate', label: 'Ask a question' },
                  { id: 'paste', label: 'Paste an AI answer' },
                ] as const
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  disabled={isBusy}
                  onClick={() => onModeChange(item.id)}
                  className={`px-3 py-1.5 rounded-sm font-medium cursor-pointer disabled:opacity-60 ${
                    mode === item.id
                      ? 'bg-[#FFFFFF] text-[#162638] border border-[#DCE2E8]'
                      : 'text-[#64748B] hover:text-[#162638] border border-transparent'
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <button
              type="button"
              disabled={isBusy}
              onClick={() => onModeChange('offline')}
              className={`px-2.5 py-1.5 rounded text-xs cursor-pointer disabled:opacity-60 ${
                mode === 'offline'
                  ? 'bg-[#244E7A] text-[#FFFFFF] font-medium'
                  : 'text-[#64748B] hover:text-[#162638] border border-[#DCE2E8] bg-[#FFFFFF]'
              }`}
            >
              Offline demo
            </button>
          </div>
        </div>

        {/* Mode Content */}
        {mode === 'offline' ? (
          <div className="space-y-3 min-w-0">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <label className="text-xs font-medium text-[#162638]">
                Select persisted benchmark response (cached features, zero API calls)
              </label>
              <span className="text-xs text-[#328467] font-medium">
                Cached benchmark analysis
              </span>
            </div>
            {offlineSamples.length === 0 ? (
              <div className="p-4 border border-[#DCE2E8] rounded bg-[#F4F6F9] text-xs text-[#64748B]">
                No persisted benchmark feature records found.
              </div>
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                {offlineSamples.slice(0, 8).map((s) => {
                  const active = selectedOfflineSampleId === s.sample_id;
                  return (
                    <button
                      key={`${s.extraction_job_id}:${s.sample_id}`}
                      type="button"
                      disabled={isBusy}
                      onClick={() => {
                        setRevealBenchmarkLabel(false);
                        onSelectOfflineSample(s);
                      }}
                      className={`text-left p-3 rounded border cursor-pointer min-w-0 ${
                        active
                          ? 'bg-[#F4F6F9] border-[#244E7A]'
                          : 'bg-[#FFFFFF] border-[#DCE2E8] hover:bg-[#F4F6F9]'
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-1 text-xs mb-1">
                        <span className="font-medium text-[#162638] tabular-nums">
                          Sample {s.sample_id} ({s.unit_count} sentences)
                        </span>
                        <span className="text-[#64748B] text-[11px] truncate max-w-full">
                          {formatDatasetDisplayName(s.dataset_name)}
                        </span>
                      </div>
                      <p className="text-xs text-[#64748B] line-clamp-2 break-words">
                        {s.response_text_preview}
                      </p>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        ) : mode === 'generate' ? (
          <div className="space-y-3 min-w-0">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="text-[#64748B]">Example questions:</span>
              {curatedPrompts.map((cp, idx) => (
                <button
                  key={cp.title}
                  type="button"
                  disabled={isBusy}
                  onClick={() => onQuestionTextChange(cp.prompt)}
                  className="cs-btn-secondary px-2.5 py-1 text-xs cursor-pointer disabled:opacity-60"
                >
                  Example {idx + 1}
                </button>
              ))}
            </div>

            <textarea
              rows={4}
              value={questionText}
              disabled={isBusy}
              onChange={(e) => onQuestionTextChange(e.target.value)}
              placeholder="Enter a question for the AI model to answer..."
              className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded p-3 text-sm text-[#162638] focus:outline-none focus:border-[#244E7A] disabled:bg-[#F4F6F9]"
            />
          </div>
        ) : (
          <div className="space-y-3 min-w-0">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="text-[#64748B]">
                Paste an existing multi-sentence AI answer (3 or more sentences recommended for full
                relational analysis):
              </span>
              {pastedAnswerText.trim().length > 0 && (
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => onPastedAnswerTextChange('')}
                  className="text-[#244E7A] underline cursor-pointer disabled:opacity-60"
                >
                  Clear text
                </button>
              )}
            </div>

            <textarea
              rows={5}
              value={pastedAnswerText}
              disabled={isBusy}
              onChange={(e) => onPastedAnswerTextChange(e.target.value)}
              placeholder="Paste an AI-generated answer here to measure meaning shifts, structural changes, and cross-signal divergence..."
              className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded p-3 text-sm text-[#162638] focus:outline-none focus:border-[#244E7A] disabled:bg-[#F4F6F9]"
            />
          </div>
        )}

        {/* Action Row + Responsive Detector Selector */}
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pt-1 min-w-0">
          {mode !== 'offline' ? (
            <div className="flex flex-wrap items-center gap-2.5">
              <button
                type="button"
                onClick={mode === 'generate' ? onRunGenerate : onRunPasteAnalyze}
                disabled={isBusy || !activeInputNotEmpty}
                className="cs-btn-primary px-5 py-2 text-sm cursor-pointer disabled:opacity-50"
              >
                {isBusy
                  ? currentStageText || 'Processing...'
                  : mode === 'generate'
                  ? 'Generate and analyse'
                  : 'Analyse answer'}
              </button>

              {mode === 'paste' && hasStructuralDetector && (
                <button
                  type="button"
                  onClick={onRunBasicStructuralAnalysis}
                  disabled={isBusy || !activeInputNotEmpty}
                  className="cs-btn-secondary px-3.5 py-2 text-xs cursor-pointer disabled:opacity-50"
                >
                  Run basic structural analysis
                </button>
              )}

              {isBusy && currentStageText && (
                <span className="text-xs font-medium text-[#244E7A]" role="status">
                  {currentStageText}
                </span>
              )}
            </div>
          ) : (
            <div className="text-xs text-[#64748B]">
              Select any cached benchmark response above to score offline.
            </div>
          )}

          {trainedModels.length > 0 && (
            <div className="flex flex-col sm:flex-row sm:items-center gap-1.5 sm:gap-2 text-xs w-full sm:w-auto min-w-0 max-w-full">
              <label htmlFor="detector-select" className="text-[#64748B] shrink-0">
                Detector:
              </label>
              <select
                id="detector-select"
                value={selectedDetectorId}
                disabled={isBusy}
                onChange={(e) => onSelectedDetectorChange(e.target.value)}
                className="w-full max-w-full min-w-0 sm:w-[250px] bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2.5 py-1.5 text-xs text-[#162638]"
              >
                {trainedModels.map((m) => (
                  <option key={m.model_id} value={m.model_id}>
                    {formatDetectorOptionLabel(m)}
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>

        {/* Advanced Settings Accordion */}
        <details className="border-t border-[#DCE2E8] pt-3">
          <summary className="text-xs font-medium text-[#244E7A] cursor-pointer select-none inline-flex items-center gap-1">
            <span>Advanced Settings</span>
            <ChevronDown className="w-3.5 h-3.5" />
          </summary>

          <div className="mt-3 p-4 bg-[#F4F6F9] border border-[#DCE2E8] rounded grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
            <div className="min-w-0">
              <label className="block text-[#64748B] mb-1">Generation model</label>
              <select
                value={selectedModel}
                disabled={isBusy}
                onChange={(e) => onSelectedModelChange(e.target.value)}
                className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2.5 py-1.5 text-[#162638]"
              >
                {(modelsSnapshot?.generation_models || []).length > 0 ? (
                  modelsSnapshot!.generation_models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name} ({m.generationStatus})
                    </option>
                  ))
                ) : (
                  <option value={selectedModel}>{selectedModel}</option>
                )}
              </select>
              <button
                type="button"
                onClick={onProbeModelCapabilities}
                disabled={isProbingModels || isBusy}
                className="mt-1.5 text-[11px] text-[#244E7A] underline cursor-pointer disabled:opacity-50"
              >
                {isProbingModels ? 'Checking model...' : 'Verify model capabilities'}
              </button>
            </div>

            <div className="min-w-0">
              <label className="block text-[#64748B] mb-1">Composite weight (lambda)</label>
              <input
                type="number"
                min={0}
                max={10}
                step={0.1}
                disabled={isBusy}
                value={relationalLambda}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  if (Number.isFinite(v) && v >= 0) onLambdaChange(v);
                }}
                className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2.5 py-1.5 text-[#162638] tabular-nums"
              />
            </div>

            <div className="min-w-0">
              <label className="block text-[#64748B] mb-1">Token confidence capture</label>
              <label className="flex items-center gap-2 mt-1.5 text-[#162638] cursor-pointer">
                <input
                  type="checkbox"
                  checked={requestLogprobs}
                  disabled={isBusy}
                  onChange={(e) => onRequestLogprobsChange(e.target.checked)}
                />
                <span>Request token logprobs</span>
              </label>
              <p className="text-[11px] text-[#64748B] mt-1">
                {modelsSnapshot?.any_configured_model_supports_logprobs
                  ? 'Supported model detected.'
                  : 'Currently unavailable on verified models.'}
              </p>
            </div>

            <div className="min-w-0">
              <label className="block text-[#64748B] mb-1">Detector cohort</label>
              <div className="text-[#162638] tabular-nums break-words">
                {activeModelMeta
                  ? `${activeModelMeta.experimental_model_id} (${activeModelMeta.training_sample_ids.length} train / ${activeModelMeta.validation_sample_ids.length} val)`
                  : 'None selected'}
              </div>
              <div className="text-[11px] text-[#64748B] mt-1 break-words">
                {activeModelMeta?.development_only_test_locked
                  ? 'Development split (test partition locked)'
                  : activeModelMeta
                  ? formatDatasetDisplayName(activeModelMeta.dataset_name)
                  : ''}
              </div>
            </div>
          </div>
        </details>
      </section>

      {/* Error Banner */}
      {friendlyErr && (
        <section className="bg-[#FEF2F2] border border-[#FECACA] rounded p-4 text-xs space-y-2 min-w-0">
          <div className="font-semibold text-[#991B1B]">{friendlyErr.title}</div>
          <p className="text-[#7F1D1D] leading-relaxed">{friendlyErr.body}</p>
          <div className="flex flex-wrap items-center gap-2.5 pt-1">
            {generationResult && (
              <button
                type="button"
                disabled={isBusy}
                onClick={onRetryAnalysisOnly}
                className="cs-btn-primary px-3 py-1.5 text-xs cursor-pointer disabled:opacity-50"
              >
                Retry full analysis without regenerating
              </button>
            )}
            {!generationResult && mode === 'paste' && pastedAnswerText.trim().length > 0 && (
              <button
                type="button"
                disabled={isBusy}
                onClick={onRetryAnalysisOnly}
                className="cs-btn-primary px-3 py-1.5 text-xs cursor-pointer disabled:opacity-50"
              >
                Retry full analysis
              </button>
            )}
            {hasStructuralDetector &&
              (Boolean(generationResult) ||
                Boolean(importedSampleContext) ||
                (mode === 'paste' && pastedAnswerText.trim().length > 0)) && (
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={onRunBasicStructuralAnalysis}
                  className="cs-btn-secondary px-3 py-1.5 text-xs font-medium cursor-pointer disabled:opacity-50"
                >
                  Run basic structural analysis
                </button>
              )}
            {(errorDetails?.code === 'PREVIEW_AUTH_COOKIE_REQUIRED' ||
              errorDetails?.code === 'SERVER_UNREACHABLE' ||
              errorDetails?.code === 'UNEXPECTED_HTML_RESPONSE') && (
              <button
                type="button"
                disabled={isBusy}
                onClick={() => window.location.reload()}
                className="cs-btn-secondary px-3 py-1.5 text-xs cursor-pointer disabled:opacity-50"
              >
                Reload page
              </button>
            )}
            {friendlyErr.suggestOffline && mode !== 'offline' && (
              <button
                type="button"
                disabled={isBusy}
                onClick={() => onModeChange('offline')}
                className="cs-btn-secondary px-3 py-1.5 text-xs cursor-pointer disabled:opacity-50"
              >
                Open Offline Demo
              </button>
            )}
            {errorDetails?.code === 'LOGPROBS_REJECTED' && (
              <button
                type="button"
                disabled={isBusy}
                onClick={onRetryWithoutLogprobs}
                className="cs-btn-secondary px-3 py-1.5 text-xs cursor-pointer disabled:opacity-50"
              >
                Retry without token confidence
              </button>
            )}
          </div>
          {(errorDetails?.technicalDetail || errorDetails?.code || errorDetails?.message) && (
            <details className="pt-1">
              <summary className="text-[11px] text-[#7F1D1D] cursor-pointer">
                Error diagnostics
              </summary>
              <div className="mt-1 font-mono text-[11px] text-[#7F1D1D] break-words">
                {errorDetails?.code}: {errorDetails?.technicalDetail || errorDetails?.message}
              </div>
            </details>
          )}
        </section>
      )}

      {/* Results Section */}
      {responseTextToShow && (
        <div className="space-y-4 min-w-0">
          <section className="cs-card p-4 sm:p-6 space-y-4 min-w-0">
            <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[#DCE2E8] pb-3.5">
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <h3 className="text-base font-semibold text-[#162638]">Analysis Result</h3>
                  <span className="text-xs text-[#64748B]">
                    {isBusy
                      ? `— ${currentStageText}`
                      : importedSampleContext?.is_offline_cached
                      ? '— Cached benchmark analysis (offline)'
                      : isMarginalOnlyModel && detectorPrediction?.status === 'PREDICTED'
                      ? `— Basic Analysis complete (${detectorPrediction.experimental_model_id})`
                      : detectorPrediction?.status === 'PREDICTED'
                      ? '— Complete'
                      : unavailableInfo
                      ? '— Relational analysis unavailable'
                      : generationResult && errorDetails
                      ? '— Answer generated (analysis pending)'
                      : ''}
                  </span>
                </div>
                <p className="text-xs text-[#64748B] mt-0.5 break-words">
                  {importedSampleContext?.is_offline_cached
                    ? `${formatDatasetDisplayName(importedSampleContext.dataset_name)}, Sample ${importedSampleContext.sample_id}`
                    : generationResult
                    ? `Single-pass response generated by ${generationResult.model_name}${
                        isMarginalOnlyModel && detectorPrediction?.status === 'PREDICTED'
                          ? ' · Scored with Basic Analysis (structural features only, 0 embedding calls)'
                          : ''
                      }`
                    : isMarginalOnlyModel && !extractionResult?.signals_extracted.semantic
                    ? 'Basic Analysis using genuine sentence structure features only (0 embedding calls)'
                    : 'Analysed using sentence meaning shifts and text structure signals'}
                </p>
              </div>

              {extractionResult && featuresResult && (
                <button
                  type="button"
                  onClick={onViewSignals}
                  className="cs-btn-secondary px-3.5 py-1.5 text-xs cursor-pointer shrink-0"
                >
                  View detailed analysis
                </button>
              )}
            </div>

            {/* Evaluated / Generated Response — Always shown clearly first */}
            <div>
              <div className="text-xs font-medium text-[#64748B] mb-1.5">
                {generationResult ? 'AI-generated answer' : 'Submitted answer'}
              </div>
              <div className="p-3.5 sm:p-4 bg-[#F4F6F9] border border-[#DCE2E8] rounded text-sm text-[#162638] leading-relaxed break-words">
                {responseTextToShow}
              </div>
            </div>

            {/* Prediction Summary OR Active Stage OR Unavailable / Short-Response Classification */}
            {isBusy || isPredicting ? (
              <div className="p-4 bg-[#F4F6F9] border border-[#DCE2E8] rounded text-xs text-[#244E7A] font-medium" role="status">
                {currentStageText || 'Evaluating response...'}
              </div>
            ) : unavailableInfo ? (
              <div className="p-4 bg-[#FFFBEB] border border-[#FDE68A] rounded text-xs space-y-2.5">
                <div className="font-semibold text-[#92400E]">{unavailableInfo.heading}</div>
                <p className="text-[#78350F] leading-relaxed">{unavailableInfo.explanation}</p>

                {compatibleMarginalDetector ? (
                  <div className="pt-1 space-y-2">
                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={() =>
                        onRunBasicMarginalAnalysis(compatibleMarginalDetector.model_id)
                      }
                      className="cs-btn-primary px-3.5 py-1.5 text-xs cursor-pointer disabled:opacity-50"
                    >
                      Run basic analysis ({compatibleMarginalDetector.experimental_model_id})
                    </button>
                    <p className="text-[11px] text-[#78350F]">
                      Basic analysis uses marginal text summaries only and does not apply the full
                      cross-signal relational technique.
                    </p>
                  </div>
                ) : (
                  <p className="text-[11px] text-[#78350F] font-medium">
                    Analysis unavailable: no compatible trained detector can score this response.
                  </p>
                )}
              </div>
            ) : detectorPrediction?.status === 'PREDICTED' && activeProb !== null && threshold !== null ? (
              <div className="space-y-4">
                {isMarginalOnlyModel && (
                  <div className="p-3 bg-[#FFFBEB] border border-[#FDE68A] rounded text-xs text-[#78350F]">
                    <strong>Basic Analysis (not full relational detection):</strong> This score uses
                    the trained {detectorPrediction.experimental_model_id} detector on{' '}
                    {detectorPrediction.experimental_model_id === 'M3-T'
                      ? 'genuine text structure features B(T) only with zero embedding API calls'
                      : 'marginal signal summaries only'}
                    . It does not apply the full cross-signal semantic-structural relational
                    technique (M6-ST).
                  </div>
                )}

                <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-stretch">
                  {/* Score, Threshold & Predicted Category Card */}
                  <div className="md:col-span-5 p-4 bg-[#F4F6F9] border border-[#DCE2E8] rounded flex flex-col justify-between min-w-0">
                    <div>
                      <div className="text-xs text-[#64748B]">
                        {isCalibrated ? 'Calibrated Probability' : 'Model Score (Uncalibrated)'}
                      </div>
                      <div
                        className={`text-3xl font-semibold tabular-nums mt-1 ${
                          isNearThreshold
                            ? 'text-[#162638]'
                            : isAboveThreshold
                            ? 'text-[#991B1B]'
                            : 'text-[#328467]'
                        }`}
                      >
                        {isCalibrated ? `${(activeProb * 100).toFixed(1)}%` : activeProb.toFixed(3)}
                      </div>
                      <div className="text-xs text-[#64748B] tabular-nums mt-1">
                        {isCalibrated
                          ? `Decision threshold: ${(threshold * 100).toFixed(1)}% (${threshold.toFixed(3)})`
                          : `Decision threshold: ${threshold.toFixed(3)}`}
                      </div>
                      <div className="text-xs text-[#64748B] mt-1">
                        Predicted risk category:{' '}
                        <span className="text-[#162638] font-medium">
                          {isAboveThreshold ? 'Elevated risk (H = 1)' : 'Lower risk (H = 0)'}
                        </span>
                      </div>
                    </div>

                    <div className="mt-3 pt-2.5 border-t border-[#DCE2E8]">
                      <div className="text-sm font-semibold text-[#162638]">
                        {isAboveThreshold
                          ? 'Potential hallucination detected'
                          : 'No elevated hallucination signal detected'}
                      </div>
                      {isNearThreshold && (
                        <div className="text-[11px] text-[#64748B] mt-0.5">
                          Score is close to the model decision threshold.
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Plain-English Interpretation */}
                  <div className="md:col-span-7 p-4 bg-[#FFFFFF] border border-[#DCE2E8] rounded space-y-3 min-w-0">
                    <div>
                      <div className="text-xs font-semibold text-[#162638]">Interpretation</div>
                      <p className="text-xs text-[#64748B] mt-1 leading-relaxed">
                        {isCalibrated
                          ? isAboveThreshold
                            ? 'This response scored above the calibrated model threshold, meaning its signal patterns resemble hallucinated examples in the benchmark cohort.'
                            : 'This response scored below the calibrated model threshold, meaning its signal patterns do not show elevated hallucination risk.'
                          : isAboveThreshold
                          ? 'This response scored above the model decision threshold. Note that this is an uncalibrated score rather than a probability percentage.'
                          : 'This response scored below the model decision threshold. Note that this is an uncalibrated score rather than a probability percentage.'}
                      </p>
                      <p className="text-xs font-medium text-[#162638] mt-1.5">
                        Estimated risk is not a factual verification.
                      </p>
                    </div>

                    {importedSampleContext &&
                      (importedSampleContext.hallucinated === 0 ||
                        importedSampleContext.hallucinated === 1) && (
                        <div className="pt-2 border-t border-[#DCE2E8] text-xs">
                          {!revealBenchmarkLabel ? (
                            <button
                              type="button"
                              onClick={() => setRevealBenchmarkLabel(true)}
                              className="text-[#244E7A] underline cursor-pointer"
                            >
                              Reveal benchmark reference label
                            </button>
                          ) : (
                            <span className="text-[#162638] font-medium">
                              Benchmark reference label:{' '}
                              {importedSampleContext.hallucinated === 1
                                ? 'Hallucinated (H = 1)'
                                : 'Faithful (H = 0)'}
                            </span>
                          )}
                        </div>
                      )}
                  </div>
                </div>

                {/* Grounded Feature Contribution Explanation */}
                {(positiveFactors.length > 0 || negativeFactors.length > 0) && (
                  <div className="p-4 bg-[#F4F6F9] border border-[#DCE2E8] rounded space-y-2.5 min-w-0">
                    <div className="text-xs font-semibold text-[#162638]">
                      Factors affecting this result
                    </div>
                    <p className="text-[11px] text-[#64748B]">
                      Ranked from the detector&apos;s measured signal features and learned
                      coefficients (does not identify factual errors):
                    </p>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                      {positiveFactors.length > 0 && (
                        <div className="p-3 bg-[#FFFFFF] border border-[#DCE2E8] rounded space-y-1.5 min-w-0">
                          <div className="font-medium text-[#162638]">
                            Increasing estimated risk
                          </div>
                          <ul className="space-y-1.5">
                            {positiveFactors.map((fc) => {
                              const info = explainFeatureContribution(fc.feature_name);
                              return (
                                <li key={fc.feature_name} className="text-[#64748B] break-words">
                                  <span className="text-[#162638] font-medium">
                                    {info.title}
                                  </span>{' '}
                                  <span className="tabular-nums text-[11px]">
                                    (+{fc.contribution.toFixed(3)})
                                  </span>
                                  <div className="text-[11px] text-[#64748B]">{info.summary}</div>
                                </li>
                              );
                            })}
                          </ul>
                        </div>
                      )}

                      {negativeFactors.length > 0 && (
                        <div className="p-3 bg-[#FFFFFF] border border-[#DCE2E8] rounded space-y-1.5 min-w-0">
                          <div className="font-medium text-[#162638]">
                            Decreasing estimated risk
                          </div>
                          <ul className="space-y-1.5">
                            {negativeFactors.map((fc) => {
                              const info = explainFeatureContribution(fc.feature_name);
                              return (
                                <li key={fc.feature_name} className="text-[#64748B] break-words">
                                  <span className="text-[#162638] font-medium">
                                    {info.title}
                                  </span>{' '}
                                  <span className="tabular-nums text-[11px]">
                                    ({fc.contribution.toFixed(3)})
                                  </span>
                                  <div className="text-[11px] text-[#64748B]">{info.summary}</div>
                                </li>
                              );
                            })}
                          </ul>
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </div>
            ) : !errorDetails ? (
              <div className="p-4 bg-[#F4F6F9] border border-[#DCE2E8] rounded text-xs text-[#64748B]">
                {detectorPrediction?.status_reason ||
                  'Select a compatible trained detector above to view estimated risk.'}
              </div>
            ) : null}

            {/* Expandable Technical Details */}
            <details className="border-t border-[#DCE2E8] pt-3 min-w-0">
              <summary className="text-xs font-medium text-[#244E7A] cursor-pointer select-none">
                Technical Details
              </summary>
              <div className="mt-3 space-y-3 text-xs text-[#64748B] min-w-0">
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2 font-mono text-[11px]">
                  <div className="p-2.5 bg-[#F4F6F9] border border-[#DCE2E8] rounded min-w-0">
                    <div className="text-[#64748B]">Detector Identity</div>
                    <div className="text-[#162638] break-all">
                      {activeModelMeta
                        ? `${activeModelMeta.experimental_model_id} (${activeModelMeta.family})`
                        : detectorPrediction?.experimental_model_id || 'None'}
                    </div>
                  </div>
                  <div className="p-2.5 bg-[#F4F6F9] border border-[#DCE2E8] rounded tabular-nums min-w-0">
                    <div className="text-[#64748B]">Raw / Calibrated</div>
                    <div className="text-[#162638]">
                      {detectorPrediction?.raw_probability !== null &&
                      detectorPrediction?.raw_probability !== undefined
                        ? detectorPrediction.raw_probability.toFixed(4)
                        : 'null'}{' '}
                      /{' '}
                      {detectorPrediction?.calibrated_probability !== null &&
                      detectorPrediction?.calibrated_probability !== undefined
                        ? detectorPrediction.calibrated_probability.toFixed(4)
                        : 'unavailable'}
                    </div>
                  </div>
                  <div className="p-2.5 bg-[#F4F6F9] border border-[#DCE2E8] rounded tabular-nums min-w-0">
                    <div className="text-[#64748B]">Config / Sentences</div>
                    <div className="text-[#162638]">
                      {featuresResult?.config_id.toUpperCase() || 'ST'} /{' '}
                      {extractionResult?.unit_count ?? 0} units
                    </div>
                  </div>
                  <div className="p-2.5 bg-[#F4F6F9] border border-[#DCE2E8] rounded min-w-0">
                    <div className="text-[#64748B]">API Calls (Gen / Emb)</div>
                    <div className="text-[#162638] tabular-nums">
                      {generationResult ? generationResult.generation_request_count : 0} /{' '}
                      {extractionResult?.embedding_usage?.call_count ?? 0}
                    </div>
                  </div>
                </div>

                {activeModelMeta && (
                  <div className="p-2.5 bg-[#F4F6F9] border border-[#DCE2E8] rounded font-mono text-[11px] break-all">
                    Artifact: {activeModelMeta.model_id} | Embedding:{' '}
                    {activeModelMeta.embedding_model || 'N/A'} | Calibration:{' '}
                    {activeModelMeta.calibration?.status || 'UNAVAILABLE'} | Threshold:{' '}
                    {activeModelMeta.threshold.selected_threshold.toFixed(4)} | Cohort:{' '}
                    {activeModelMeta.training_sample_ids.length}/
                    {activeModelMeta.validation_sample_ids.length}/
                    {activeModelMeta.test_sample_ids.length}
                    {activeModelMeta.model_artifact_fingerprint
                      ? ` | Fingerprint: ${activeModelMeta.model_artifact_fingerprint.slice(0, 16)}`
                      : ''}
                  </div>
                )}

                {generationResult && (
                  <div className="p-2.5 bg-[#F4F6F9] border border-[#DCE2E8] rounded font-mono text-[11px] break-all">
                    Request ID: {generationResult.request_id} | Model: {generationResult.model_name}{' '}
                    | Tokens: {generationResult.prompt_token_count ?? 'N/A'}/
                    {generationResult.candidate_token_count ?? 'N/A'} | Latency:{' '}
                    {generationResult.duration_ms}ms
                  </div>
                )}

                {detectorPrediction?.domain_compatibility?.notice && (
                  <p className="text-xs text-[#64748B] leading-relaxed">
                    {detectorPrediction.domain_compatibility.notice}
                  </p>
                )}

                {detectorPrediction?.interpretability && (
                  <div className="space-y-2">
                    <div className="text-[11px] font-mono text-[#64748B] tabular-nums">
                      Intercept: {detectorPrediction.interpretability.intercept.toFixed(4)} | Marginal
                      sum:{' '}
                      {detectorPrediction.interpretability.marginal_contribution_sum.toFixed(4)} |
                      Relational sum:{' '}
                      {detectorPrediction.interpretability.relational_contribution_sum.toFixed(4)} |
                      Logit: {detectorPrediction.interpretability.actual_logit.toFixed(4)} (err{' '}
                      {detectorPrediction.interpretability.reconstruction_error.toExponential(2)})
                    </div>
                    <div className="overflow-x-auto border border-[#DCE2E8] rounded">
                      <table className="w-full text-left text-[11px] font-mono">
                        <thead className="bg-[#F4F6F9] text-[#64748B] border-b border-[#DCE2E8]">
                          <tr>
                            <th className="px-2.5 py-1.5">Feature</th>
                            <th className="px-2.5 py-1.5">Group</th>
                            <th className="px-2.5 py-1.5">Raw</th>
                            <th className="px-2.5 py-1.5">Weight</th>
                            <th className="px-2.5 py-1.5">Contribution</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#DCE2E8]">
                          {detectorPrediction.interpretability.feature_contributions
                            .slice(0, 12)
                            .map((fc) => (
                              <tr key={fc.feature_name}>
                                <td className="px-2.5 py-1 text-[#162638]">{fc.feature_name}</td>
                                <td className="px-2.5 py-1 text-[#64748B]">
                                  {fc.group === 'relational_R' ? 'Relational (R)' : 'Marginal (B)'}
                                </td>
                                <td className="px-2.5 py-1 text-[#64748B]">
                                  {fc.raw_value.toFixed(4)}
                                </td>
                                <td className="px-2.5 py-1 text-[#64748B]">
                                  {fc.learned_weight.toFixed(4)}
                                </td>
                                <td className="px-2.5 py-1 text-[#162638] font-medium">
                                  {fc.contribution >= 0
                                    ? `+${fc.contribution.toFixed(4)}`
                                    : fc.contribution.toFixed(4)}
                                </td>
                              </tr>
                            ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>
            </details>
          </section>
        </div>
      )}
    </div>
  );
}
