/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Machine Learning Hallucination Detector Training & Evaluation Workspace
 * Displays Training Readiness, Model Registry (M1-M7 ST/SCT), L2 Logistic Regression optimization,
 * validation-only tuning & baselines, separated held-out test evaluation, and artifact export.
 */

import React, { useEffect, useState } from 'react';
import { Download } from 'lucide-react';
import type { BatchJobRecord } from '../server/research/jobRunner.ts';
import type {
  ClassWeightPolicy,
  ExperimentalModelId,
  MissingValuePolicy,
  PairedComparisonMode,
  ThresholdPolicy,
  TrainedModelArtifact,
  TrainingJobRecord,
  TrainingReadinessAssessment,
} from '../server/ml/types.ts';
import type { PairedModelComparisonResult } from '../server/ml/pairedComparison.ts';
import type { RelationalVersionId } from '../server/research/relationalMath.ts';
import type {
  CandidateEvaluationReport,
  LockedResearchProtocol,
} from '../server/ml/candidateEvaluation.ts';

interface ModelTrainingPanelProps {
  apiFetchJson: <T>(url: string, init?: RequestInit) => Promise<T>;
  apiDownloadFile: (url: string, fallbackFilename: string) => Promise<void>;
  onModelsUpdated?: () => void;
}

function fmtMetric(val: number | null | undefined, digits: number = 4): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return 'null';
  return val.toFixed(digits);
}

function LossCurveSvg({ history }: { history: number[] }) {
  if (!history || history.length < 2) {
    return (
      <div className="h-32 flex items-center justify-center text-xs text-[#64748B] border border-[#DCE2E8] rounded bg-[#F4F6F9]">
        Insufficient iterations for loss curve ({history?.length || 0} points)
      </div>
    );
  }
  const minL = Math.min(...history);
  const maxL = Math.max(...history);
  const span = Math.max(maxL - minL, 1e-6);
  const width = 360;
  const height = 110;
  const pad = 12;

  const pts = history
    .map((val, idx) => {
      const x = pad + (idx / Math.max(history.length - 1, 1)) * (width - 2 * pad);
      const y = height - pad - ((val - minL) / span) * (height - 2 * pad);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  return (
    <div className="bg-[#FFFFFF] border border-[#DCE2E8] rounded p-3">
      <div className="flex justify-between text-[11px] text-[#64748B] mb-1 tabular-nums">
        <span>Armijo GD Objective Loss History</span>
        <span>
          {history[0].toFixed(4)} &rarr; {history[history.length - 1].toFixed(4)} ({history.length} pts)
        </span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-28 overflow-visible">
        <polyline
          fill="none"
          stroke="#244E7A"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          points={pts}
        />
      </svg>
    </div>
  );
}

export function ModelTrainingPanel({
  apiFetchJson,
  apiDownloadFile,
  onModelsUpdated,
}: ModelTrainingPanelProps) {
  const [extractionJobs, setExtractionJobs] = useState<BatchJobRecord[]>([]);
  const [selectedExtractionJobId, setSelectedExtractionJobId] = useState<string>('');
  const [readiness, setReadiness] = useState<TrainingReadinessAssessment | null>(null);
  const [isLoadingReadiness, setIsLoadingReadiness] = useState(false);

  const [selectedModels, setSelectedModels] = useState<ExperimentalModelId[]>([]);
  const [classWeightPolicy, setClassWeightPolicy] = useState<ClassWeightPolicy>('balanced');
  const [thresholdPolicy, setThresholdPolicy] = useState<ThresholdPolicy>('val_max_f1');
  const [missingPolicy, setMissingPolicy] = useState<MissingValuePolicy>('strict_complete_case');
  const [pairedComparisonMode, setPairedComparisonMode] =
    useState<PairedComparisonMode>('strict_common_cohort');
  const [relationalVersionId, setRelationalVersionId] = useState<RelationalVersionId>('rv1');
  const [developmentOnly, setDevelopmentOnly] = useState<boolean>(false);
  const [allowSmokeTest, setAllowSmokeTest] = useState<boolean>(false);
  const [forceRetrain, setForceRetrain] = useState<boolean>(false);

  const [, setTrainingJobs] = useState<TrainingJobRecord[]>([]);
  const [activeTrainingJob, setActiveTrainingJob] = useState<TrainingJobRecord | null>(null);
  const [trainedModels, setTrainedModels] = useState<TrainedModelArtifact[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string>('');
  const [compareM4Id, setCompareM4Id] = useState<string>('');
  const [compareM6Id, setCompareM6Id] = useState<string>('');
  const [pairComparison, setPairComparison] = useState<PairedModelComparisonResult | null>(null);
  const [isStarting, setIsStarting] = useState(false);
  const [isEvaluatingTest, setIsEvaluatingTest] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const [candidateEvalReport, setCandidateEvalReport] = useState<CandidateEvaluationReport | null>(null);
  const [isRunningCandidateEval, setIsRunningCandidateEval] = useState(false);
  const [isLockingProtocol, setIsLockingProtocol] = useState(false);
  const [protocols, setProtocols] = useState<LockedResearchProtocol[]>([]);

  useEffect(() => {
    loadInitialData();
  }, []);

  async function loadInitialData() {
    try {
      const [extRes, trRes, mdlRes, protRes] = await Promise.all([
        apiFetchJson<{ jobs: BatchJobRecord[] }>('/api/research/jobs'),
        apiFetchJson<{ training_jobs: TrainingJobRecord[] }>('/api/research/training/jobs'),
        apiFetchJson<{ models: TrainedModelArtifact[] }>('/api/research/models'),
        apiFetchJson<{ protocols: LockedResearchProtocol[] }>('/api/research/protocols').catch(() => ({
          protocols: [] as LockedResearchProtocol[],
        })),
      ]);

      const jobs = (extRes.jobs || []).filter((j) => j.metrics.eligible_samples > 0);
      setExtractionJobs(jobs);
      if (jobs.length > 0 && !selectedExtractionJobId) {
        const sorted = [...jobs].sort(
          (a, b) =>
            Number(a.is_demo_dataset) - Number(b.is_demo_dataset) ||
            b.metrics.eligible_samples - a.metrics.eligible_samples
        );
        setSelectedExtractionJobId(sorted[0].job_id);
      }

      const tJobs = trRes.training_jobs || [];
      setTrainingJobs(tJobs);
      if (tJobs.length > 0 && !activeTrainingJob) {
        setActiveTrainingJob(tJobs[0]);
      }

      const models = mdlRes.models || [];
      setTrainedModels(models);
      if (models.length > 0 && !selectedModelId) {
        const m6 = models.find((m) => m.experimental_model_id.startsWith('M6'));
        setSelectedModelId((m6 || models[0]).model_id);
      }
      const m4Models = models.filter((m) => m.experimental_model_id.startsWith('M4'));
      const m6Models = models.filter((m) => m.experimental_model_id.startsWith('M6'));
      if (!compareM4Id && m4Models.length > 0) setCompareM4Id(m4Models[0].model_id);
      if (!compareM6Id && m6Models.length > 0) setCompareM6Id(m6Models[0].model_id);
      setProtocols(protRes.protocols || []);
    } catch {
      // ignore initial load failures
    }
  }

  useEffect(() => {
    if (!selectedExtractionJobId) {
      setReadiness(null);
      return;
    }
    setIsLoadingReadiness(true);
    setErrorBanner(null);
    apiFetchJson<{ readiness: TrainingReadinessAssessment }>(
      `/api/research/training/readiness?job_id=${encodeURIComponent(selectedExtractionJobId)}`
    )
      .then((res) => {
        setReadiness(res.readiness);
        const defaultRunnable = res.readiness.models
          .filter((m) => m.executable_scientific || m.executable_smoke)
          .map((m) => m.model_id);
        setSelectedModels(defaultRunnable);
      })
      .catch((err: any) => {
        setReadiness(null);
        setErrorBanner(err?.message || 'Failed to compute training readiness.');
      })
      .finally(() => setIsLoadingReadiness(false));
  }, [selectedExtractionJobId]);

  useEffect(() => {
    if (!activeTrainingJob) return;
    if (activeTrainingJob.status !== 'RUNNING' && activeTrainingJob.status !== 'QUEUED') {
      return;
    }
    const timer = setInterval(async () => {
      try {
        const res = await apiFetchJson<{ training_job: TrainingJobRecord }>(
          `/api/research/training/jobs/${activeTrainingJob.training_job_id}`
        );
        setActiveTrainingJob(res.training_job);
        if (res.training_job.status === 'COMPLETED' || res.training_job.status === 'FAILED') {
          const [trRes, mdlRes] = await Promise.all([
            apiFetchJson<{ training_jobs: TrainingJobRecord[] }>('/api/research/training/jobs'),
            apiFetchJson<{ models: TrainedModelArtifact[] }>('/api/research/models'),
          ]);
          setTrainingJobs(trRes.training_jobs || []);
          setTrainedModels(mdlRes.models || []);
          if (res.training_job.trained_model_ids.length > 0) {
            const firstNew = res.training_job.trained_model_ids[res.training_job.trained_model_ids.length - 1];
            setSelectedModelId(firstNew);
          }
          onModelsUpdated?.();
        }
      } catch {
        // ignore transient poll error
      }
    }, 900);
    return () => clearInterval(timer);
  }, [activeTrainingJob?.training_job_id, activeTrainingJob?.status]);

  function toggleModelSelection(mid: ExperimentalModelId) {
    setSelectedModels((prev) =>
      prev.includes(mid) ? prev.filter((x) => x !== mid) : [...prev, mid]
    );
  }

  async function handleStartTraining() {
    if (!selectedExtractionJobId || selectedModels.length === 0) return;
    setIsStarting(true);
    setErrorBanner(null);
    try {
      const res = await apiFetchJson<{
        training_job: TrainingJobRecord;
        reused_existing_job: boolean;
      }>('/api/research/training/jobs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          extraction_job_id: selectedExtractionJobId,
          model_ids: selectedModels,
          class_weight_policy: classWeightPolicy,
          threshold_policy: thresholdPolicy,
          missing_value_policy: missingPolicy,
          paired_comparison_mode: pairedComparisonMode,
          relational_version_id: relationalVersionId,
          development_only: developmentOnly,
          allow_smoke_test_training: allowSmokeTest,
          force_retrain: forceRetrain,
        }),
      });
      setActiveTrainingJob(res.training_job);
      const [trRes, mdlRes] = await Promise.all([
        apiFetchJson<{ training_jobs: TrainingJobRecord[] }>('/api/research/training/jobs'),
        apiFetchJson<{ models: TrainedModelArtifact[] }>('/api/research/models'),
      ]);
      setTrainingJobs(trRes.training_jobs || []);
      setTrainedModels(mdlRes.models || []);
      if (res.training_job.trained_model_ids.length > 0) {
        setSelectedModelId(res.training_job.trained_model_ids[res.training_job.trained_model_ids.length - 1]);
        onModelsUpdated?.();
      }
    } catch (err: any) {
      setErrorBanner(`${err?.code || 'TRAINING_ERROR'}: ${err?.message || 'Failed to launch training.'}`);
    } finally {
      setIsStarting(false);
    }
  }

  async function handleEvaluateHeldOutTest() {
    if (!selectedModelId) return;
    setIsEvaluatingTest(true);
    setErrorBanner(null);
    try {
      const res = await apiFetchJson<{ model: TrainedModelArtifact }>(
        `/api/research/models/${selectedModelId}/evaluate-test`,
        { method: 'POST' }
      );
      setTrainedModels((prev) =>
        prev.map((m) => (m.model_id === res.model.model_id ? res.model : m))
      );
      onModelsUpdated?.();
    } catch (err: any) {
      setErrorBanner(`${err?.code || 'TEST_EVAL_ERROR'}: ${err?.message || 'Failed to evaluate held-out test split.'}`);
    } finally {
      setIsEvaluatingTest(false);
    }
  }

  async function handleVerifyPairedComparison() {
    if (!compareM4Id || !compareM6Id) return;
    setErrorBanner(null);
    try {
      const res = await apiFetchJson<{ comparison: PairedModelComparisonResult }>(
        `/api/research/models/compare?m4_id=${encodeURIComponent(compareM4Id)}&m6_id=${encodeURIComponent(compareM6Id)}`
      );
      setPairComparison(res.comparison);
    } catch (err: any) {
      setPairComparison(null);
      setErrorBanner(`${err?.code || 'COMPARE_ERROR'}: ${err?.message || 'Failed to verify paired comparison.'}`);
    }
  }

  async function handleEvaluateDevCandidates() {
    if (!selectedExtractionJobId) return;
    setIsRunningCandidateEval(true);
    setErrorBanner(null);
    try {
      const res = await apiFetchJson<{ evaluation_report: CandidateEvaluationReport }>(
        '/api/research/candidates/evaluate',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            extraction_job_id: selectedExtractionJobId,
            threshold_policy: thresholdPolicy,
          }),
        }
      );
      setCandidateEvalReport(res.evaluation_report);
    } catch (err: any) {
      setErrorBanner(
        `${err?.code || 'CANDIDATE_EVAL_ERROR'}: ${err?.message || 'Failed to evaluate development candidates.'}`
      );
    } finally {
      setIsRunningCandidateEval(false);
    }
  }

  async function handleLockResearchProtocol() {
    if (!candidateEvalReport) return;
    setIsLockingProtocol(true);
    setErrorBanner(null);
    try {
      const res = await apiFetchJson<{ protocol: LockedResearchProtocol }>(
        '/api/research/protocols/lock',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ evaluation_report: candidateEvalReport }),
        }
      );
      setProtocols((prev) => [res.protocol, ...prev.filter((p) => p.protocol_id !== res.protocol.protocol_id)]);
      onModelsUpdated?.();
    } catch (err: any) {
      setErrorBanner(
        `${err?.code || 'PROTOCOL_LOCK_ERROR'}: ${err?.message || 'Failed to lock research protocol.'}`
      );
    } finally {
      setIsLockingProtocol(false);
    }
  }

  const inspectedModel = trainedModels.find((m) => m.model_id === selectedModelId) || null;

  return (
    <div className="space-y-6">
      {errorBanner && (
        <div className="p-3.5 rounded bg-[#FEF2F2] border border-[#FECACA] text-[#991B1B] text-xs font-mono">
          {errorBanner}
        </div>
      )}

      {/* Top Grid: Readiness & Training Launcher */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Readiness */}
        <div className="lg:col-span-6 cs-card p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[#DCE2E8]">
            <h3 className="text-sm font-semibold text-[#162638]">
              1. Cohort &amp; Split Readiness Assessment
            </h3>
            <button
              type="button"
              onClick={loadInitialData}
              className="cs-btn-secondary px-2.5 py-1 text-xs cursor-pointer"
            >
              Refresh
            </button>
          </div>

          <div>
            <label className="text-xs text-[#64748B] block mb-1">
              Persisted Extraction Feature Store Job
            </label>
            <select
              value={selectedExtractionJobId}
              onChange={(e) => setSelectedExtractionJobId(e.target.value)}
              className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-3 py-2 text-xs text-[#162638]"
            >
              {extractionJobs.length === 0 ? (
                <option value="">No eligible extraction jobs found</option>
              ) : (
                extractionJobs.map((j) => (
                  <option key={j.job_id} value={j.job_id}>
                    {j.is_demo_dataset ? '[DEMO] ' : '[BENCHMARK] '}
                    {j.dataset_name} ({j.feature_config_id.toUpperCase()}, {j.metrics.eligible_samples} eligible)
                  </option>
                ))
              )}
            </select>
          </div>

          {isLoadingReadiness && (
            <div className="py-6 text-center text-xs text-[#64748B]">
              Auditing splits, leakage invariants, and class balance...
            </div>
          )}

          {readiness && !isLoadingReadiness && (
            <div className="space-y-3 text-xs">
              <div className="p-3 rounded border border-[#DCE2E8] bg-[#F4F6F9] flex flex-wrap items-center justify-between gap-2 tabular-nums">
                <span className="font-semibold text-[#162638]">{readiness.readiness_level}</span>
                <span className="text-[#64748B]">
                  {readiness.total_eligible_samples} samples ({readiness.positive_count} pos /{' '}
                  {readiness.negative_count} neg) | {readiness.distinct_groups_count} groups
                </span>
              </div>

              <div className="overflow-x-auto border border-[#DCE2E8] rounded">
                <table className="w-full text-left font-mono text-[11px] tabular-nums">
                  <thead className="bg-[#F4F6F9] text-[#64748B] border-b border-[#DCE2E8]">
                    <tr>
                      <th className="px-2.5 py-1.5">Partition</th>
                      <th className="px-2.5 py-1.5">Eligible</th>
                      <th className="px-2.5 py-1.5">H=1 / H=0</th>
                      <th className="px-2.5 py-1.5">Groups</th>
                      <th className="px-2.5 py-1.5">Classes</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#DCE2E8] text-[#162638]">
                    {(['train', 'validation', 'test', 'unassigned'] as const).map((sp) => {
                      const s = readiness.splits[sp];
                      return (
                        <tr key={sp}>
                          <td className="px-2.5 py-1.5 uppercase">{sp}</td>
                          <td className="px-2.5 py-1.5">{s.eligible}</td>
                          <td className="px-2.5 py-1.5">
                            {s.positive} / {s.negative}
                          </td>
                          <td className="px-2.5 py-1.5">{s.distinct_groups}</td>
                          <td className="px-2.5 py-1.5">
                            {s.has_both_classes ? (
                              <span className="text-[#328467]">Both</span>
                            ) : (
                              <span className="text-[#64748B]">Single/Empty</span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-[11px] tabular-nums">
                <div className="p-2.5 rounded bg-[#F4F6F9] border border-[#DCE2E8]">
                  <div className="text-[#64748B]">Group Leakage / M4&cap;M6 Pair</div>
                  <div className="mt-1 text-[#162638]">
                    Leakage: {readiness.group_leakage_detected ? 'DETECTED' : '0 (Clean)'} | Common:{' '}
                    <strong>{readiness.paired_m4_m6_sample_count}</strong>
                  </div>
                </div>
                <div className="p-2.5 rounded bg-[#F4F6F9] border border-[#DCE2E8]">
                  <div className="text-[#64748B]">M7 Platt Calibration Readiness</div>
                  <div className="mt-1 text-[#162638]">
                    {readiness.m7_calibration_readiness.ready
                      ? `READY (${readiness.m7_calibration_readiness.strategy})`
                      : `UNAVAILABLE (${readiness.m7_calibration_readiness.blocking_reasons[0]})`}
                  </div>
                </div>
              </div>

              {(readiness.blockers.length > 0 || readiness.warnings.length > 0) && (
                <div className="space-y-1.5">
                  {readiness.blockers.map((b, i) => (
                    <div
                      key={`b_${i}`}
                      className="p-2 rounded bg-[#FEF2F2] border border-[#FECACA] text-[#991B1B] text-[11px]"
                    >
                      BLOCKER: {b}
                    </div>
                  ))}
                  {readiness.warnings.map((w, i) => (
                    <div
                      key={`w_${i}`}
                      className="p-2 rounded bg-[#FFFBEB] border border-[#FDE68A] text-[#92400E] text-[11px]"
                    >
                      {w}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right: Training Configuration */}
        <div className="lg:col-span-6 cs-card p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[#DCE2E8]">
            <h3 className="text-sm font-semibold text-[#162638]">
              2. Train Detectors (Zero API Calls)
            </h3>
            <span className="text-xs text-[#64748B]">Train-Only Scaling | Val-Only Alpha</span>
          </div>

          {readiness && (
            <div className="space-y-3 text-xs">
              <div>
                <div className="text-xs text-[#64748B] mb-1.5">
                  Experimental Models ({readiness.feature_config_id.toUpperCase()} Config):
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 max-h-48 overflow-y-auto pr-1">
                  {readiness.models.map((m) => {
                    const isBlocked = m.status === 'BLOCKED';
                    const checked = selectedModels.includes(m.model_id);
                    return (
                      <label
                        key={m.model_id}
                        title={m.blocking_reason || m.feature_columns.join(', ')}
                        className={`flex items-center justify-between p-2 rounded border text-[11px] ${
                          isBlocked
                            ? 'bg-[#F4F6F9] border-[#DCE2E8] text-[#64748B] cursor-not-allowed'
                            : checked
                            ? 'bg-[#F4F6F9] border-[#244E7A] text-[#162638] cursor-pointer'
                            : 'bg-[#FFFFFF] border-[#DCE2E8] text-[#162638] cursor-pointer'
                        }`}
                      >
                        <div className="flex items-center space-x-2">
                          <input
                            type="checkbox"
                            disabled={isBlocked}
                            checked={checked && !isBlocked}
                            onChange={() => toggleModelSelection(m.model_id)}
                          />
                          <span className="font-semibold">{m.model_id}</span>
                          <span className="text-[#64748B]">({m.feature_count}d)</span>
                        </div>
                        <span className={m.status === 'READY' ? 'text-[#328467]' : 'text-[#64748B]'}>
                          {m.status}
                        </span>
                      </label>
                    );
                  })}
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                <div>
                  <label className="text-[11px] text-[#64748B] block mb-1">Class Weights</label>
                  <select
                    value={classWeightPolicy}
                    onChange={(e) => setClassWeightPolicy(e.target.value as ClassWeightPolicy)}
                    className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2 py-1.5 text-[#162638]"
                  >
                    <option value="balanced">balanced</option>
                    <option value="none">none (Uniform)</option>
                  </select>
                </div>
                <div>
                  <label className="text-[11px] text-[#64748B] block mb-1">Threshold Policy</label>
                  <select
                    value={thresholdPolicy}
                    onChange={(e) => setThresholdPolicy(e.target.value as ThresholdPolicy)}
                    className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2 py-1.5 text-[#162638]"
                  >
                    <option value="val_max_f1">val_max_f1</option>
                    <option value="val_max_balanced_accuracy">val_max_balanced_acc</option>
                    <option value="val_precision_floor">val_precision_floor</option>
                    <option value="fixed_0_5">fixed_0_5</option>
                  </select>
                </div>
                <div>
                  <label className="text-[11px] text-[#64748B] block mb-1">Missing Policy</label>
                  <select
                    value={missingPolicy}
                    onChange={(e) => setMissingPolicy(e.target.value as MissingValuePolicy)}
                    className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2 py-1.5 text-[#162638]"
                  >
                    <option value="strict_complete_case">strict_complete_case</option>
                    <option value="training_median_imputation">training_median_impute</option>
                  </select>
                </div>
              </div>

              {(readiness.readiness_level === 'SMOKE_TEST_ONLY' || readiness.is_demo_synthetic) && (
                <label className="flex items-center space-x-2 p-2.5 rounded bg-[#FFFBEB] border border-[#FDE68A] text-[#92400E] text-xs cursor-pointer">
                  <input
                    type="checkbox"
                    checked={allowSmokeTest}
                    onChange={(e) => setAllowSmokeTest(e.target.checked)}
                  />
                  <span>Confirm non-scientific SMOKE_TEST_ONLY execution</span>
                </label>
              )}

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs">
                <div>
                  <label className="text-[11px] text-[#64748B] block mb-1">
                    Relational Math Version
                  </label>
                  <select
                    value={relationalVersionId}
                    onChange={(e) => setRelationalVersionId(e.target.value as RelationalVersionId)}
                    className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2 py-1.5 text-[#162638]"
                  >
                    <option value="rv1">R-V1 (Baseline)</option>
                    <option value="rv2_cand_b">R-V2 (Soft d2 + D1)</option>
                    <option value="rv3_cand_c">R-V3 (Cand C: d1 + Weighted D2)</option>
                    <option value="rv3_cand_d">R-V3 (Cand D: Soft d2 + Weighted D2)</option>
                    <option value="rv4_assoc">R-V4 (+Lagged Corrs)</option>
                    <option value="rv5_train_ref">R-V5 (TrainRef MAD + Cand D + Corr)</option>
                  </select>
                </div>
                <div>
                  <label className="text-[11px] text-[#64748B] block mb-1">Cohort Mode</label>
                  <select
                    value={pairedComparisonMode}
                    onChange={(e) => setPairedComparisonMode(e.target.value as PairedComparisonMode)}
                    className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2 py-1.5 text-[#162638]"
                  >
                    <option value="strict_common_cohort">strict_common_cohort (M4&cap;M6)</option>
                    <option value="independent">independent (Exploratory)</option>
                  </select>
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#64748B]">
                <label className="flex items-center space-x-2 cursor-pointer text-[#162638]">
                  <input
                    type="checkbox"
                    checked={developmentOnly}
                    onChange={(e) => setDevelopmentOnly(e.target.checked)}
                  />
                  <span>Development-Only (Lock Held-Out Test)</span>
                </label>
                <label className="flex items-center space-x-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={forceRetrain}
                    onChange={(e) => setForceRetrain(e.target.checked)}
                  />
                  <span>Force retrain</span>
                </label>
              </div>

              <button
                type="button"
                onClick={handleStartTraining}
                disabled={
                  isStarting ||
                  readiness.readiness_level === 'BLOCKED' ||
                  selectedModels.length === 0
                }
                className="cs-btn-primary w-full py-2.5 text-xs cursor-pointer"
              >
                {isStarting
                  ? 'Launching Training Job...'
                  : `Train Selected Models (${selectedModels.length})`}
              </button>

              {activeTrainingJob && (
                <div className="p-3 rounded bg-[#F4F6F9] border border-[#DCE2E8] space-y-1.5 text-xs tabular-nums">
                  <div className="flex items-center justify-between">
                    <span className="text-[#162638] font-mono">
                      Job {activeTrainingJob.training_job_id}
                    </span>
                    <span className="font-semibold text-[#162638]">
                      {activeTrainingJob.status} ({activeTrainingJob.progress.percent}%)
                    </span>
                  </div>
                  {activeTrainingJob.paired_m4_m6_verification && (
                    <div className="text-[#328467]">
                      M4 vs M6 Paired Cohort Verified:{' '}
                      {activeTrainingJob.paired_m4_m6_verification.verified ? 'TRUE' : 'FALSE'} (
                      {activeTrainingJob.paired_m4_m6_verification.shared_sample_count} shared samples)
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Bottom: Persisted Detector Artifacts */}
      <div className="cs-card p-5 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#DCE2E8]">
          <div>
            <h3 className="text-sm font-semibold text-[#162638]">
              3. Persisted Detector Artifacts &amp; Evaluation
            </h3>
            <p className="text-xs text-[#64748B]">
              Inspect learned coefficients, optimization loss convergence, validation baselines, and held-out test metrics.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              value={selectedModelId}
              onChange={(e) => setSelectedModelId(e.target.value)}
              className="bg-[#FFFFFF] border border-[#DCE2E8] rounded px-3 py-1.5 text-xs text-[#162638] max-w-md"
            >
              {trainedModels.length === 0 ? (
                <option value="">No trained model artifacts persisted yet</option>
              ) : (
                trainedModels.map((m) => (
                  <option key={m.model_id} value={m.model_id}>
                    {m.experimental_model_id} | {m.dataset_name} ({m.research_readiness_status}) |{' '}
                    {m.model_id.slice(-8)}
                  </option>
                ))
              )}
            </select>

            {inspectedModel && (
              <button
                type="button"
                onClick={() =>
                  apiDownloadFile(
                    `/api/research/models/${inspectedModel.model_id}/export`,
                    `model_artifact_${inspectedModel.model_id}.json`
                  )
                }
                className="cs-btn-secondary px-3 py-1.5 text-xs inline-flex items-center gap-1.5 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Export Artifact JSON</span>
              </button>
            )}
          </div>
        </div>

        {inspectedModel ? (
          <div className="space-y-5">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs tabular-nums">
              <div className="bg-[#F4F6F9] p-3 rounded border border-[#DCE2E8]">
                <div className="text-[11px] text-[#64748B]">Model &amp; Config</div>
                <div className="font-semibold text-[#162638] mt-0.5">
                  {inspectedModel.experimental_model_id} ({inspectedModel.config_id.toUpperCase()})
                  {inspectedModel.relational_version_id ? ` | ${inspectedModel.relational_version_id}` : ''}
                </div>
                <div className="text-[11px] text-[#64748B] mt-0.5">
                  &alpha;={inspectedModel.training_hyperparameters.selected_alpha} | &tau;=
                  {inspectedModel.threshold.selected_threshold}
                  {inspectedModel.development_only_test_locked ? ' | TEST LOCKED' : ''}
                </div>
              </div>
              <div className="bg-[#F4F6F9] p-3 rounded border border-[#DCE2E8]">
                <div className="text-[11px] text-[#64748B]">Samples (Train/Val/Test)</div>
                <div className="font-semibold text-[#162638] mt-0.5">
                  {inspectedModel.training_sample_ids.length} /{' '}
                  {inspectedModel.validation_sample_ids.length} /{' '}
                  {inspectedModel.test_sample_ids.length}
                </div>
                <div className="text-[11px] text-[#64748B] mt-0.5">
                  Groups: {inspectedModel.training_group_count}/
                  {inspectedModel.validation_group_count}/{inspectedModel.test_group_count}
                </div>
              </div>
              <div className="bg-[#F4F6F9] p-3 rounded border border-[#DCE2E8]">
                <div className="text-[11px] text-[#64748B]">Calibration &amp; Convergence</div>
                <div className="font-semibold text-[#162638] mt-0.5">
                  {inspectedModel.calibration.status} |{' '}
                  {inspectedModel.optimization.converged ? 'Converged' : 'Stopped'}
                </div>
                <div className="text-[11px] text-[#64748B] mt-0.5">
                  iters={inspectedModel.optimization.iterations}
                </div>
              </div>
              <div className="bg-[#F4F6F9] p-3 rounded border border-[#DCE2E8]">
                <div className="text-[11px] text-[#64748B]">API Calls During Training</div>
                <div className="font-semibold text-[#328467] mt-0.5">
                  LLM: {inspectedModel.llm_generation_calls} | Embed:{' '}
                  {inspectedModel.embedding_api_calls}
                </div>
                <div className="text-[11px] text-[#64748B] mt-0.5">
                  {inspectedModel.research_readiness_status}
                </div>
              </div>
            </div>

            {inspectedModel.limitations.length > 0 && (
              <div className="p-3 rounded bg-[#F4F6F9] border border-[#DCE2E8] text-xs text-[#64748B] space-y-1">
                <div className="font-semibold text-[#162638]">Scientific Limitations &amp; Scope</div>
                {inspectedModel.limitations.map((lim, i) => (
                  <div key={i}>&bull; {lim}</div>
                ))}
              </div>
            )}

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
              <div className="lg:col-span-5 space-y-3">
                <LossCurveSvg history={inspectedModel.optimization.loss_history} />
                <div className="bg-[#F4F6F9] border border-[#DCE2E8] rounded p-3 text-[11px] font-mono tabular-nums">
                  <div className="text-[#64748B] mb-2">
                    Validation Alpha Selection ({inspectedModel.training_hyperparameters.selection_criterion})
                  </div>
                  <div className="space-y-1">
                    {inspectedModel.training_hyperparameters.alpha_grid_evaluated.map((row) => (
                      <div
                        key={row.alpha}
                        className={`flex justify-between px-2 py-1 rounded ${
                          row.alpha === inspectedModel.training_hyperparameters.selected_alpha
                            ? 'bg-[#FFFFFF] border border-[#244E7A] text-[#162638] font-medium'
                            : 'text-[#64748B]'
                        }`}
                      >
                        <span>&alpha; = {row.alpha}</span>
                        <span>
                          val_ll={fmtMetric(row.validation_log_loss)} | tr_loss={fmtMetric(row.train_loss)}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              <div className="lg:col-span-7 border border-[#DCE2E8] rounded p-3 bg-[#FFFFFF]">
                <div className="text-xs font-semibold text-[#162638] mb-2">
                  Validation Partition vs Baselines (n={inspectedModel.validation_metrics?.sample_count ?? 0})
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left font-mono text-[11px] tabular-nums">
                    <thead className="bg-[#F4F6F9] text-[#64748B] border-b border-[#DCE2E8]">
                      <tr>
                        <th className="px-2 py-1.5">Evaluator</th>
                        <th className="px-2 py-1.5">AUROC</th>
                        <th className="px-2 py-1.5">AP</th>
                        <th className="px-2 py-1.5">F1</th>
                        <th className="px-2 py-1.5">LogLoss</th>
                        <th className="px-2 py-1.5">Brier</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#DCE2E8] text-[#162638]">
                      {[
                        { label: `${inspectedModel.experimental_model_id} (Raw)`, rep: inspectedModel.validation_metrics },
                        ...(inspectedModel.validation_calibrated_metrics
                          ? [{ label: `${inspectedModel.experimental_model_id} (Platt)`, rep: inspectedModel.validation_calibrated_metrics }]
                          : []),
                        { label: 'Baseline: Majority Class', rep: inspectedModel.baselines_validation.majority_class },
                        { label: 'Baseline: Train Prevalence', rep: inspectedModel.baselines_validation.constant_prevalence },
                        { label: 'Baseline: Response Length Only', rep: inspectedModel.baselines_validation.response_length_only },
                      ].map((row, idx) => (
                        <tr key={idx}>
                          <td className="px-2 py-1.5">{row.label}</td>
                          <td className="px-2 py-1.5">{fmtMetric(row.rep?.auroc)}</td>
                          <td className="px-2 py-1.5">{fmtMetric(row.rep?.average_precision)}</td>
                          <td className="px-2 py-1.5">{fmtMetric(row.rep?.f1_score)}</td>
                          <td className="px-2 py-1.5">{fmtMetric(row.rep?.log_loss)}</td>
                          <td className="px-2 py-1.5">{fmtMetric(row.rep?.brier_score)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>

            {/* Held-Out Test Evaluation */}
            <div className="bg-[#F4F6F9] border border-[#DCE2E8] rounded p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h4 className="text-xs font-semibold text-[#162638]">
                  Separated Held-Out Test Split Evaluation (n={inspectedModel.test_sample_ids.length})
                </h4>
                <button
                  type="button"
                  onClick={handleEvaluateHeldOutTest}
                  disabled={
                    isEvaluatingTest ||
                    inspectedModel.test_sample_ids.length === 0 ||
                    Boolean(inspectedModel.development_only_test_locked)
                  }
                  className="cs-btn-primary px-3 py-1.5 text-xs cursor-pointer"
                >
                  {inspectedModel.development_only_test_locked
                    ? 'Held-Out Test Locked (Dev-Only)'
                    : isEvaluatingTest
                    ? 'Evaluating...'
                    : inspectedModel.test_evaluation_separated.evaluated
                    ? 'Re-Verify Frozen Test Split'
                    : 'Evaluate Frozen Model on Held-Out Test'}
                </button>
              </div>
              <p className="text-xs text-[#64748B]">{inspectedModel.test_evaluation_separated.warning}</p>

              {inspectedModel.test_evaluation_separated.raw_metrics && (() => {
                const tr =
                  inspectedModel.test_evaluation_separated.calibrated_metrics ||
                  inspectedModel.test_evaluation_separated.raw_metrics!;
                return (
                  <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-xs tabular-nums">
                    <div className="p-2 rounded bg-[#FFFFFF] border border-[#DCE2E8]">
                      <div className="text-[11px] text-[#64748B]">Test AUROC / AP</div>
                      <div className="font-semibold text-[#162638]">
                        {fmtMetric(tr.auroc)} / {fmtMetric(tr.average_precision)}
                      </div>
                    </div>
                    <div className="p-2 rounded bg-[#FFFFFF] border border-[#DCE2E8]">
                      <div className="text-[11px] text-[#64748B]">BalAcc / Acc</div>
                      <div className="font-semibold text-[#162638]">
                        {fmtMetric(tr.balanced_accuracy)} / {fmtMetric(tr.accuracy)}
                      </div>
                    </div>
                    <div className="p-2 rounded bg-[#FFFFFF] border border-[#DCE2E8]">
                      <div className="text-[11px] text-[#64748B]">Prec / Rec / F1</div>
                      <div className="font-semibold text-[#162638]">
                        {fmtMetric(tr.precision, 3)} / {fmtMetric(tr.recall, 3)} / {fmtMetric(tr.f1_score, 3)}
                      </div>
                    </div>
                    <div className="p-2 rounded bg-[#FFFFFF] border border-[#DCE2E8]">
                      <div className="text-[11px] text-[#64748B]">LogLoss / Brier</div>
                      <div className="font-semibold text-[#162638]">
                        {fmtMetric(tr.log_loss, 3)} / {fmtMetric(tr.brier_score, 3)}
                      </div>
                    </div>
                    <div className="p-2 rounded bg-[#FFFFFF] border border-[#DCE2E8]">
                      <div className="text-[11px] text-[#64748B]">TP/FP/TN/FN</div>
                      <div className="font-semibold text-[#162638]">
                        {tr.confusion_matrix.tp}/{tr.confusion_matrix.fp}/{tr.confusion_matrix.tn}/
                        {tr.confusion_matrix.fn}
                      </div>
                    </div>
                  </div>
                );
              })()}
            </div>

            {/* Learned Coefficient Table */}
            <div className="border border-[#DCE2E8] rounded overflow-hidden">
              <div className="px-3 py-2 bg-[#F4F6F9] border-b border-[#DCE2E8] flex items-center justify-between text-xs">
                <span className="text-[#162638] font-semibold">
                  Learned Predictor Weights (Intercept b = {inspectedModel.intercept.toFixed(6)})
                </span>
                <span className="text-[#64748B]">
                  {inspectedModel.coefficient_table.length} Standardized Predictors
                </span>
              </div>
              <div className="max-h-60 overflow-y-auto">
                <table className="w-full text-left font-mono text-[11px] tabular-nums">
                  <thead className="bg-[#FFFFFF] text-[#64748B] border-b border-[#DCE2E8] sticky top-0">
                    <tr>
                      <th className="px-3 py-1.5">Feature</th>
                      <th className="px-3 py-1.5">Group</th>
                      <th className="px-3 py-1.5">Weight w_j</th>
                      <th className="px-3 py-1.5">Train Mean</th>
                      <th className="px-3 py-1.5">Train Std</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#DCE2E8] text-[#162638]">
                    {inspectedModel.coefficient_table.map((c) => (
                      <tr key={c.feature_name}>
                        <td className="px-3 py-1.5">{c.feature_name}</td>
                        <td className="px-3 py-1.5 text-[#64748B]">{c.group}</td>
                        <td className="px-3 py-1.5 font-medium">
                          {c.weight >= 0 ? `+${c.weight.toFixed(4)}` : c.weight.toFixed(4)}
                        </td>
                        <td className="px-3 py-1.5 text-[#64748B]">{c.training_mean.toFixed(4)}</td>
                        <td className="px-3 py-1.5 text-[#64748B]">
                          {c.zero_variance ? '0 (Constant)' : c.training_std.toFixed(4)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        ) : (
          <div className="py-10 text-center text-xs text-[#64748B] border border-dashed border-[#DCE2E8] rounded">
            Select an extraction job above and train models (M2&ndash;M7) to inspect metrics and predictions.
          </div>
        )}
      </div>

      {/* Section 4: Pairwise M4 vs M6 Guard */}
      <div className="cs-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[#DCE2E8]">
          <div>
            <h3 className="text-sm font-semibold text-[#162638]">
              4. Strict Paired M4 vs M6 Model Comparison Guard
            </h3>
            <p className="text-xs text-[#64748B]">
              Verifies identical train/val/test cohorts, groups, optimization settings, and common cohort fingerprint.
            </p>
          </div>
          <button
            type="button"
            onClick={handleVerifyPairedComparison}
            disabled={!compareM4Id || !compareM6Id}
            className="cs-btn-primary px-3 py-1.5 text-xs cursor-pointer"
          >
            Verify &amp; Compare M4 vs M6
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
          <div>
            <label className="text-[11px] text-[#64748B] block mb-1">M4 Baseline Artifact</label>
            <select
              value={compareM4Id}
              onChange={(e) => setCompareM4Id(e.target.value)}
              className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2.5 py-1.5 text-[#162638]"
            >
              {trainedModels
                .filter((m) => m.experimental_model_id.startsWith('M4'))
                .map((m) => (
                  <option key={m.model_id} value={m.model_id}>
                    {m.experimental_model_id} ({m.training_sample_ids.length}/{m.validation_sample_ids.length}/{m.test_sample_ids.length}){' '}
                    {m.paired_cohort ? '[Paired]' : '[Exploratory]'} | {m.model_id.slice(-8)}
                  </option>
                ))}
            </select>
          </div>
          <div>
            <label className="text-[11px] text-[#64748B] block mb-1">M6 Relational Artifact</label>
            <select
              value={compareM6Id}
              onChange={(e) => setCompareM6Id(e.target.value)}
              className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2.5 py-1.5 text-[#162638]"
            >
              {trainedModels
                .filter((m) => m.experimental_model_id.startsWith('M6'))
                .map((m) => (
                  <option key={m.model_id} value={m.model_id}>
                    {m.experimental_model_id} ({m.training_sample_ids.length}/{m.validation_sample_ids.length}/{m.test_sample_ids.length}){' '}
                    {m.paired_cohort ? '[Paired]' : '[Exploratory]'} | {m.model_id.slice(-8)}
                  </option>
                ))}
            </select>
          </div>
        </div>

        {pairComparison && (
          <div className="p-4 rounded bg-[#F4F6F9] border border-[#DCE2E8] space-y-2 text-xs tabular-nums">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-[#162638]">{pairComparison.status}</span>
              <span className="text-[#64748B]">
                M4: {pairComparison.sample_counts.m4_train}/{pairComparison.sample_counts.m4_val}/
                {pairComparison.sample_counts.m4_test} vs M6: {pairComparison.sample_counts.m6_train}/
                {pairComparison.sample_counts.m6_val}/{pairComparison.sample_counts.m6_test}
              </span>
            </div>

            {pairComparison.common_cohort_fingerprint && (
              <div className="text-[11px] font-mono text-[#64748B] break-all">
                Common Cohort Fingerprint: {pairComparison.common_cohort_fingerprint}
              </div>
            )}

            {pairComparison.blocking_reasons.length > 0 && (
              <div className="p-2.5 rounded bg-[#FEF2F2] border border-[#FECACA] text-[#991B1B] space-y-1">
                {pairComparison.blocking_reasons.map((r, i) => (
                  <div key={i}>BLOCKED: {r}</div>
                ))}
                {pairComparison.exploratory_note && (
                  <div className="text-[#92400E]">{pairComparison.exploratory_note}</div>
                )}
              </div>
            )}

            {pairComparison.verified && pairComparison.delta_validation && (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1">
                <div className="p-2 rounded bg-[#FFFFFF] border border-[#DCE2E8]">
                  <div className="text-[11px] text-[#64748B]">Val &Delta;AUROC (M6-M4)</div>
                  <div className="font-semibold text-[#162638]">
                    {fmtMetric(pairComparison.delta_validation.delta_auroc)}
                  </div>
                </div>
                <div className="p-2 rounded bg-[#FFFFFF] border border-[#DCE2E8]">
                  <div className="text-[11px] text-[#64748B]">Val LL(M4)-LL(M6)</div>
                  <div className="font-semibold text-[#162638]">
                    {fmtMetric(pairComparison.delta_validation.delta_log_loss_reduction)}
                  </div>
                </div>
                <div className="p-2 rounded bg-[#FFFFFF] border border-[#DCE2E8]">
                  <div className="text-[11px] text-[#64748B]">Test &Delta;AUROC (M6-M4)</div>
                  <div className="font-semibold text-[#162638]">
                    {pairComparison.delta_test
                      ? fmtMetric(pairComparison.delta_test.delta_auroc)
                      : 'Test Locked'}
                  </div>
                </div>
                <div className="p-2 rounded bg-[#FFFFFF] border border-[#DCE2E8]">
                  <div className="text-[11px] text-[#64748B]">Test LL(M4)-LL(M6)</div>
                  <div className="font-semibold text-[#162638]">
                    {pairComparison.delta_test
                      ? fmtMetric(pairComparison.delta_test.delta_log_loss_reduction)
                      : 'Test Locked'}
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Section 5: Development-Only Candidate Evaluation & Locked Protocol */}
      <div className="cs-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#DCE2E8]">
          <div>
            <h3 className="text-sm font-semibold text-[#162638]">
              5. Development-Only Candidate Suite &amp; Locked Research Protocol
            </h3>
            <p className="text-xs text-[#64748B]">
              Evaluates R-V1 through R-V5 exclusively on train and validation cohorts while keeping the held-out test split locked.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleEvaluateDevCandidates}
              disabled={isRunningCandidateEval || !selectedExtractionJobId}
              className="cs-btn-primary px-3 py-1.5 text-xs cursor-pointer"
            >
              {isRunningCandidateEval ? 'Evaluating Dev Suite...' : 'Run Dev-Only Candidate Suite'}
            </button>
            {candidateEvalReport?.selected_candidate && (
              <button
                type="button"
                onClick={handleLockResearchProtocol}
                disabled={isLockingProtocol}
                className="cs-btn-secondary px-3 py-1.5 text-xs cursor-pointer"
              >
                {isLockingProtocol ? 'Locking Protocol...' : 'Lock Protocol'}
              </button>
            )}
          </div>
        </div>

        {candidateEvalReport && (
          <div className="space-y-4 text-xs tabular-nums">
            <div className="p-3 rounded bg-[#F4F6F9] border border-[#DCE2E8] flex flex-wrap items-center justify-between gap-2">
              <span className="text-[#328467] font-medium">
                Locked Test Untouched: {String(candidateEvalReport.locked_test_untouched_verified)} (
                {candidateEvalReport.held_out_test_sample_count_excluded} test samples excluded)
              </span>
              <span className="text-[#64748B]">
                Primary Cohort: {candidateEvalReport.primary_suite.cohort.train_sample_count} train /{' '}
                {candidateEvalReport.primary_suite.cohort.validation_sample_count} val
              </span>
            </div>

            {candidateEvalReport.selected_candidate && (
              <div className="p-3.5 rounded bg-[#F4F6F9] border border-[#DCE2E8] space-y-1">
                <div className="font-semibold text-[#162638]">
                  Selected: {candidateEvalReport.selected_candidate.relational_version_id} (
                  {candidateEvalReport.selected_candidate.experimental_model_id}, policy=
                  {candidateEvalReport.selected_candidate.class_weight_policy}, &alpha;=
                  {candidateEvalReport.selected_candidate.selected_alpha})
                </div>
                <div className="text-[#64748B]">
                  {candidateEvalReport.selected_candidate.selection_rationale}
                </div>
              </div>
            )}

            <div className="overflow-x-auto border border-[#DCE2E8] rounded">
              <table className="w-full text-left font-mono text-[11px]">
                <thead className="bg-[#F4F6F9] text-[#64748B] border-b border-[#DCE2E8]">
                  <tr>
                    <th className="px-2.5 py-1.5">Suite</th>
                    <th className="px-2.5 py-1.5">Version</th>
                    <th className="px-2.5 py-1.5">Model</th>
                    <th className="px-2.5 py-1.5">Weight</th>
                    <th className="px-2.5 py-1.5">&alpha;</th>
                    <th className="px-2.5 py-1.5">Val LL</th>
                    <th className="px-2.5 py-1.5">AUROC</th>
                    <th className="px-2.5 py-1.5">AP</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#DCE2E8] text-[#162638]">
                  {[
                    ...candidateEvalReport.primary_suite.tuned_models,
                    ...candidateEvalReport.secondary_suite.tuned_models,
                  ]
                    .filter(
                      (m) =>
                        m.experimental_model_id.startsWith('M4') ||
                        m.experimental_model_id.startsWith('M6')
                    )
                    .map((row, idx) => (
                      <tr key={`${row.suite}_${row.relational_version_id}_${row.experimental_model_id}_${row.class_weight_policy}_${idx}`}>
                        <td className="px-2.5 py-1.5 uppercase text-[#64748B]">{row.suite}</td>
                        <td className="px-2.5 py-1.5">{row.relational_version_id}</td>
                        <td className="px-2.5 py-1.5 font-medium">{row.experimental_model_id}</td>
                        <td className="px-2.5 py-1.5 text-[#64748B]">{row.class_weight_policy}</td>
                        <td className="px-2.5 py-1.5">{row.selected_alpha}</td>
                        <td className="px-2.5 py-1.5">{fmtMetric(row.val_metrics.log_loss)}</td>
                        <td className="px-2.5 py-1.5">{fmtMetric(row.val_metrics.auroc)}</td>
                        <td className="px-2.5 py-1.5">{fmtMetric(row.val_metrics.average_precision)}</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {protocols.length > 0 && (
          <div className="space-y-2 text-xs">
            <div className="text-[#64748B] font-medium">
              Persisted Locked Research Protocols ({protocols.length})
            </div>
            {protocols.map((prot) => (
              <div
                key={prot.protocol_id}
                className="p-3 rounded bg-[#F4F6F9] border border-[#DCE2E8] flex flex-wrap items-center justify-between gap-2"
              >
                <div>
                  <div className="text-[#162638] font-medium">
                    {prot.protocol_id} | {prot.dataset_name} ({prot.split_counts_summary.train_samples}/
                    {prot.split_counts_summary.validation_samples}/
                    {prot.split_counts_summary.test_samples_locked} locked)
                  </div>
                  <div className="text-[11px] font-mono text-[#64748B]">
                    FP: {prot.protocol_fingerprint.slice(0, 20)}... | Selected:{' '}
                    {prot.selected_candidate?.relational_version_id || 'none'}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() =>
                    apiDownloadFile(
                      `/api/research/protocols/${prot.protocol_id}/export`,
                      `${prot.protocol_id}.json`
                    )
                  }
                  className="cs-btn-secondary px-2.5 py-1 text-xs inline-flex items-center gap-1 cursor-pointer"
                >
                  <Download className="w-3 h-3" />
                  <span>Export JSON</span>
                </button>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
