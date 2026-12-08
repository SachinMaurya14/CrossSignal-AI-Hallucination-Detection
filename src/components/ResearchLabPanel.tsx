/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Research Lab & Batch Feature Extraction Panel
 * Orchestrates ST/SCT batch extraction runs, disk-cached embeddings,
 * M1-M7 training readiness & paired cohort verification, portable ZIP backups, and feature inspection.
 */

import React, { useEffect, useState } from 'react';
import { Download } from 'lucide-react';
import type { FeatureConfigurationId } from '../server/features.ts';
import type { ModelDescriptor } from '../server/models.config.ts';
import type { DatasetManifest, DatasetProfileReport } from '../server/dataset/types.ts';
import type { BatchJobRecord } from '../server/research/jobRunner.ts';
import type {
  PersistedFeatureRecord,
  TrainingReadinessReport,
} from '../server/research/featureStore.ts';
import { SampleFeatureInspectorModal } from './SampleFeatureInspectorModal.tsx';
import { ModelTrainingPanel } from './ModelTrainingPanel.tsx';
import { FeatureDiagnosticsPanel } from './FeatureDiagnosticsPanel.tsx';

interface ResearchLabPanelProps {
  datasetsList: DatasetManifest[];
  embeddingModels: ModelDescriptor[];
  defaultEmbeddingModel: string;
  apiFetchJson: <T>(url: string, init?: RequestInit) => Promise<T>;
  apiDownloadFile: (url: string, fallbackFilename: string) => Promise<void>;
  onModelsUpdated?: () => void;
}

export function ResearchLabPanel({
  datasetsList,
  embeddingModels,
  defaultEmbeddingModel,
  apiFetchJson,
  apiDownloadFile,
  onModelsUpdated,
}: ResearchLabPanelProps) {
  const [labSubTab, setLabSubTab] = useState<'extraction' | 'diagnostics' | 'training'>('extraction');
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>('');
  const [datasetProfile, setDatasetProfile] = useState<DatasetProfileReport | null>(null);
  const [isLoadingProfile, setIsLoadingProfile] = useState(false);

  const [configId, setConfigId] = useState<FeatureConfigurationId>('st');
  const [embeddingModel, setEmbeddingModel] = useState<string>(defaultEmbeddingModel || 'gemini-embedding-2');
  const [lambdaVal, setLambdaVal] = useState<number>(1.0);
  const [pilotLimit, setPilotLimit] = useState<string>('20');
  const [pilotSeed] = useState<number>(42);
  const [concurrency, setConcurrency] = useState<number>(2);
  const [delayMs, setDelayMs] = useState<number>(80);
  const [allowDemoDataset, setAllowDemoDataset] = useState<boolean>(false);
  const [forceReprocess, setForceReprocess] = useState<boolean>(false);

  const [jobsList, setJobsList] = useState<BatchJobRecord[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string>('');
  const [activeJob, setActiveJob] = useState<BatchJobRecord | null>(null);
  const [readiness, setReadiness] = useState<TrainingReadinessReport | null>(null);
  const [featureRecords, setFeatureRecords] = useState<PersistedFeatureRecord[]>([]);
  const [inspectingFeatureRecord, setInspectingFeatureRecord] = useState<PersistedFeatureRecord | null>(null);

  const [splitFilter, setSplitFilter] = useState<'all' | 'train' | 'validation' | 'test' | 'unassigned'>('all');
  const [eligibleOnly, setEligibleOnly] = useState<boolean>(false);
  const [jobError, setJobError] = useState<string | null>(null);
  const [isStartingJob, setIsStartingJob] = useState<boolean>(false);
  const [isRecovering, setIsRecovering] = useState<boolean>(false);
  const [recoveryNotice, setRecoveryNotice] = useState<string | null>(null);

  const [backupDryRun, setBackupDryRun] = useState<boolean>(true);
  const [isImportingBackup, setIsImportingBackup] = useState<boolean>(false);
  const [backupNotice, setBackupNotice] = useState<string | null>(null);
  const [backupError, setBackupError] = useState<string | null>(null);

  useEffect(() => {
    if (datasetsList.length === 0) return;
    setSelectedDatasetId((prev) => {
      if (prev && datasetsList.some((d) => d.dataset_id === prev)) return prev;
      const nonDemo = datasetsList.find(
        (d) => !d.is_demo_synthetic && d.origin_type !== 'demo_seed_dataset'
      );
      return nonDemo ? nonDemo.dataset_id : datasetsList[0].dataset_id;
    });
  }, [datasetsList]);

  useEffect(() => {
    if (defaultEmbeddingModel && !embeddingModels.some((m) => m.id === embeddingModel)) {
      setEmbeddingModel(defaultEmbeddingModel);
    }
  }, [defaultEmbeddingModel, embeddingModels]);

  useEffect(() => {
    if (!selectedDatasetId) return;
    setIsLoadingProfile(true);
    apiFetchJson<{ profile: DatasetProfileReport }>(`/api/datasets/${selectedDatasetId}/profile`)
      .then((res) => setDatasetProfile(res.profile))
      .catch(() => setDatasetProfile(null))
      .finally(() => setIsLoadingProfile(false));
  }, [selectedDatasetId]);

  useEffect(() => {
    refreshJobs();
  }, []);

  async function refreshJobs(selectId?: string) {
    try {
      const data = await apiFetchJson<{ jobs: BatchJobRecord[] }>('/api/research/jobs');
      setJobsList(data.jobs || []);
      const targetId = selectId || selectedJobId || data.jobs?.[0]?.job_id || '';
      if (targetId) {
        setSelectedJobId(targetId);
        await loadJobDetails(targetId);
      }
    } catch {
      // ignore initial empty load
    }
  }

  async function loadJobDetails(jobId: string) {
    if (!jobId) return;
    try {
      const [jobRes, repRes, featRes] = await Promise.all([
        apiFetchJson<{ job: BatchJobRecord }>(`/api/research/jobs/${jobId}`),
        apiFetchJson<{ readiness: TrainingReadinessReport }>(`/api/research/jobs/${jobId}/report`),
        apiFetchJson<{ records: PersistedFeatureRecord[] }>(
          `/api/research/jobs/${jobId}/features?limit=100${
            eligibleOnly ? '&eligible_only=true' : ''
          }${splitFilter !== 'all' ? `&split=${splitFilter}` : ''}`
        ),
      ]);
      setActiveJob(jobRes.job);
      setReadiness(repRes.readiness);
      setFeatureRecords(featRes.records || []);
    } catch {
      // ignore transient error
    }
  }

  useEffect(() => {
    if (!selectedJobId) return;
    loadJobDetails(selectedJobId);

    const shouldPoll = activeJob?.status === 'RUNNING' || activeJob?.status === 'QUEUED';
    if (!shouldPoll) return;

    const timer = setInterval(() => {
      refreshJobs(selectedJobId);
    }, 1200);
    return () => clearInterval(timer);
  }, [selectedJobId, activeJob?.status, eligibleOnly, splitFilter]);

  const selectedDatasetManifest = datasetsList.find((d) => d.dataset_id === selectedDatasetId);
  const selectedIsDemo = Boolean(
    selectedDatasetManifest?.is_demo_synthetic ||
      selectedDatasetManifest?.origin_type === 'demo_seed_dataset'
  );

  async function handleStartJob() {
    if (!selectedDatasetId) return;
    setIsStartingJob(true);
    setJobError(null);
    try {
      const parsedLimit = pilotLimit.trim() ? Math.max(1, parseInt(pilotLimit, 10) || 20) : null;
      const res = await apiFetchJson<{ job: BatchJobRecord; reused_existing_job: boolean }>(
        '/api/research/jobs',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            dataset_id: selectedDatasetId,
            feature_config_id: configId,
            embedding_model: embeddingModel,
            lambda: lambdaVal,
            pilot_limit: parsedLimit,
            pilot_seed: pilotSeed,
            concurrency,
            request_delay_ms: delayMs,
            allow_demo_dataset: allowDemoDataset,
            force_reprocess: forceReprocess,
          }),
        }
      );
      await refreshJobs(res.job.job_id);
      onModelsUpdated?.();
    } catch (err: any) {
      setJobError(`${err?.code || 'JOB_ERROR'}: ${err?.message || 'Failed to launch extraction job.'}`);
    } finally {
      setIsStartingJob(false);
    }
  }

  async function handleJobAction(
    action: 'pause' | 'resume' | 'cancel' | 'retry-failed',
    bodyOverride?: Record<string, unknown>
  ) {
    if (!selectedJobId) return;
    setJobError(null);
    setRecoveryNotice(null);
    try {
      await apiFetchJson(`/api/research/jobs/${selectedJobId}/${action}`, {
        method: 'POST',
        ...(bodyOverride
          ? {
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify(bodyOverride),
            }
          : {}),
      });
      await refreshJobs(selectedJobId);
      onModelsUpdated?.();
    } catch (err: any) {
      setJobError(`${err?.code || 'ACTION_ERROR'}: ${err?.message || `Failed to ${action} job.`}`);
    }
  }

  async function handleRecoverFromCache() {
    if (!selectedJobId) return;
    setIsRecovering(true);
    setJobError(null);
    setRecoveryNotice(null);
    try {
      const res = await apiFetchJson<{
        recovery: {
          recovered_count: number;
          recovered_from_embedding_cache: string[];
          recovered_from_sibling_job: string[];
          remaining_recovery_required: number;
          corrupt_files_detected: number;
          validated_on_disk: number;
        };
      }>(`/api/research/jobs/${selectedJobId}/recover`, { method: 'POST' });
      const r = res.recovery;
      setRecoveryNotice(
        `Offline Cache Recovery (0 API calls): recovered ${r.recovered_count} artifact(s) [cache=${r.recovered_from_embedding_cache.length}, sibling=${r.recovered_from_sibling_job.length}] | ${r.validated_on_disk} validated on disk | ${r.remaining_recovery_required} recovery_required remaining.`
      );
      await refreshJobs(selectedJobId);
      onModelsUpdated?.();
    } catch (err: any) {
      setJobError(`${err?.code || 'RECOVERY_ERROR'}: ${err?.message || 'Cache recovery failed.'}`);
    } finally {
      setIsRecovering(false);
    }
  }

  async function handleRestoreBackupFile(file: File) {
    setIsImportingBackup(true);
    setBackupError(null);
    setBackupNotice(null);
    try {
      const buf = await file.arrayBuffer();
      const bytes = new Uint8Array(buf);
      let binary = '';
      const chunkSize = 0x8000;
      for (let i = 0; i < bytes.length; i += chunkSize) {
        binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
      }
      const archiveBase64 = btoa(binary);
      const res = await apiFetchJson<{
        import_result: {
          status: string;
          total_inventory_entries: number;
          checksum_verified_entries: number;
          restored_count: number;
          skipped_existing_count: number;
        };
      }>('/api/research/backup/import', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          archive_base64: archiveBase64,
          dry_run: backupDryRun,
          conflict_policy: 'skip_existing',
        }),
      });
      const ir = res.import_result;
      setBackupNotice(
        `[${ir.status}] Verified ${ir.checksum_verified_entries}/${ir.total_inventory_entries} SHA-256 checksums | Restored: ${ir.restored_count} | Skipped existing: ${ir.skipped_existing_count}`
      );
      if (!backupDryRun && ir.restored_count > 0) {
        await refreshJobs(selectedJobId);
        onModelsUpdated?.();
      }
    } catch (err: any) {
      setBackupError(`${err?.code || 'BACKUP_ERROR'}: ${err?.message || 'Backup archive verification failed.'}`);
    } finally {
      setIsImportingBackup(false);
    }
  }

  const parsedPilotNum = pilotLimit.trim() ? Math.max(1, parseInt(pilotLimit, 10) || 0) : null;
  const estTargetSamples = datasetProfile
    ? parsedPilotNum
      ? Math.min(parsedPilotNum, datasetProfile.valid_labeled_records)
      : datasetProfile.valid_labeled_records
    : 0;

  return (
    <div className="space-y-6">
      {/* Navigation Sub-Bar */}
      <div className="cs-card p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="inline-flex border border-[#DCE2E8] rounded bg-[#F4F6F9] p-0.5 text-xs">
          {(
            [
              { id: 'extraction', label: 'Batch Extraction' },
              { id: 'diagnostics', label: 'Math Diagnostics' },
              { id: 'training', label: 'Detector Training & Evaluation' },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setLabSubTab(tab.id)}
              className={`px-3 py-1.5 rounded-sm font-medium cursor-pointer ${
                labSubTab === tab.id
                  ? 'bg-[#FFFFFF] text-[#162638] border border-[#DCE2E8]'
                  : 'text-[#64748B] hover:text-[#162638] border border-transparent'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={() => refreshJobs(selectedJobId)}
          className="cs-btn-secondary px-3 py-1.5 text-xs cursor-pointer"
        >
          Refresh Pipeline State
        </button>
      </div>

      {labSubTab === 'training' ? (
        <ModelTrainingPanel
          apiFetchJson={apiFetchJson}
          apiDownloadFile={apiDownloadFile}
          onModelsUpdated={onModelsUpdated}
        />
      ) : labSubTab === 'diagnostics' ? (
        <FeatureDiagnosticsPanel
          apiFetchJson={apiFetchJson}
          initialJobId={selectedJobId}
        />
      ) : (
        <>
          {jobError && (
            <div className="p-3.5 rounded bg-[#FEF2F2] border border-[#FECACA] text-[#991B1B] text-xs font-mono">
              {jobError}
            </div>
          )}

          {recoveryNotice && (
            <div className="p-3.5 rounded bg-[#F0FDF4] border border-[#BBF7D0] text-[#166534] text-xs font-mono">
              {recoveryNotice}
            </div>
          )}

          {/* Portable Research Archive Backup Bar */}
          <div className="cs-card p-4 flex flex-col gap-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <div className="text-xs font-semibold text-[#162638]">
                  Portable Research State Backup (.zip with SHA-256 Manifest)
                </div>
                <div className="text-xs text-[#64748B]">
                  Exports datasets, jobs, validated features, cached embeddings, trained models, and protocols (secrets excluded).
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2 text-xs">
                <button
                  type="button"
                  onClick={() =>
                    apiDownloadFile(
                      '/api/research/backup/export',
                      `crosssignal_research_backup_${new Date().toISOString().slice(0, 10)}.zip`
                    )
                  }
                  className="cs-btn-primary px-3 py-1.5 inline-flex items-center gap-1.5 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Export Backup (.zip)</span>
                </button>

                <label className="flex items-center space-x-1.5 px-2.5 py-1.5 bg-[#F4F6F9] border border-[#DCE2E8] rounded cursor-pointer text-[#162638]">
                  <input
                    type="checkbox"
                    checked={backupDryRun}
                    onChange={(e) => setBackupDryRun(e.target.checked)}
                  />
                  <span>Dry Run Validate</span>
                </label>

                <label className="cs-btn-secondary px-3 py-1.5 cursor-pointer inline-block">
                  <span>{isImportingBackup ? 'Verifying...' : 'Restore Backup (.zip)'}</span>
                  <input
                    type="file"
                    accept=".zip,application/zip"
                    disabled={isImportingBackup}
                    className="hidden"
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (file) handleRestoreBackupFile(file);
                      e.target.value = '';
                    }}
                  />
                </label>
              </div>
            </div>

            {backupNotice && (
              <div className="p-2.5 rounded bg-[#F0FDF4] border border-[#BBF7D0] text-[#166534] text-xs font-mono">
                {backupNotice}
              </div>
            )}
            {backupError && (
              <div className="p-2.5 rounded bg-[#FEF2F2] border border-[#FECACA] text-[#991B1B] text-xs font-mono">
                {backupError}
              </div>
            )}
          </div>

          {/* Configuration + Active Job Grid */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Left: Launch Batch Extraction Job */}
            <div className="lg:col-span-5 cs-card p-5 space-y-4">
              <div className="flex items-center justify-between pb-3 border-b border-[#DCE2E8]">
                <h3 className="text-sm font-semibold text-[#162638]">
                  1. Configure Extraction Run
                </h3>
                <span className="text-xs text-[#64748B]">0 Target LLM Calls</span>
              </div>

              <div className="space-y-3 text-xs">
                <div>
                  <label className="text-xs text-[#64748B] block mb-1">Target Dataset</label>
                  <select
                    value={selectedDatasetId}
                    onChange={(e) => setSelectedDatasetId(e.target.value)}
                    className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-3 py-2 text-[#162638]"
                  >
                    {datasetsList.map((ds) => {
                      const isDemo = Boolean(
                        ds.is_demo_synthetic || ds.origin_type === 'demo_seed_dataset'
                      );
                      return (
                        <option key={ds.dataset_id} value={ds.dataset_id}>
                          {isDemo ? '[DEMO] ' : '[BENCHMARK] '}
                          {ds.name} ({ds.statistics.valid_records} samples)
                        </option>
                      );
                    })}
                  </select>
                </div>

                {selectedIsDemo && (
                  <div className="p-3 rounded bg-[#FFFBEB] border border-[#FDE68A] text-[#92400E] space-y-2">
                    <div className="font-semibold text-xs">Demo Seed Dataset Guard</div>
                    <p className="text-xs">
                      Demo seed datasets are excluded from scientific extraction runs by default.
                    </p>
                    <label className="flex items-center space-x-2 text-xs cursor-pointer">
                      <input
                        type="checkbox"
                        checked={allowDemoDataset}
                        onChange={(e) => setAllowDemoDataset(e.target.checked)}
                      />
                      <span>Override guard for verification testing</span>
                    </label>
                  </div>
                )}

                {datasetProfile && !isLoadingProfile && (
                  <div className="p-3 rounded bg-[#F4F6F9] border border-[#DCE2E8] space-y-1 text-xs tabular-nums">
                    <div className="flex justify-between text-[#162638]">
                      <span>Labeled (H=1 / H=0):</span>
                      <span>
                        {datasetProfile.positive_count} / {datasetProfile.negative_count} (excl:{' '}
                        {datasetProfile.excluded_unlabeled_records})
                      </span>
                    </div>
                    <div className="flex justify-between text-[#162638]">
                      <span>ST Eligible Candidate Count:</span>
                      <span className="font-medium">
                        {datasetProfile.potential_eligibility.st_eligible_candidate_count}
                      </span>
                    </div>
                    <div className="flex justify-between text-[#162638]">
                      <span>Token Logprobs Available:</span>
                      <span>
                        {datasetProfile.confidence_metadata_available_count} / {datasetProfile.total_records}
                      </span>
                    </div>
                  </div>
                )}

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div>
                    <label className="text-xs text-[#64748B] block mb-1">Feature Config</label>
                    <select
                      value={configId}
                      onChange={(e) => setConfigId(e.target.value as FeatureConfigurationId)}
                      className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2.5 py-2 text-[#162638]"
                    >
                      <option value="st">ST (Meaning + Structure)</option>
                      <option value="sct">SCT (+ Token Confidence)</option>
                    </select>
                  </div>

                  <div>
                    <label className="text-xs text-[#64748B] block mb-1">Embedding Model</label>
                    <select
                      value={embeddingModel}
                      onChange={(e) => setEmbeddingModel(e.target.value)}
                      className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2.5 py-2 text-[#162638]"
                    >
                      {embeddingModels.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.id}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                {configId === 'sct' &&
                  datasetProfile &&
                  datasetProfile.confidence_metadata_available_count === 0 && (
                    <div className="p-2.5 rounded bg-[#FEF2F2] border border-[#FECACA] text-[#991B1B] text-xs">
                      SCT blocked on datasets with 0 genuine token logprobs.
                    </div>
                  )}

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 tabular-nums">
                  <div>
                    <label className="text-[11px] text-[#64748B] block mb-1">Pilot Limit</label>
                    <input
                      type="number"
                      min={1}
                      placeholder="All"
                      value={pilotLimit}
                      onChange={(e) => setPilotLimit(e.target.value)}
                      className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2 py-1.5 text-[#162638]"
                    />
                  </div>
                  <div>
                    <label className="text-[11px] text-[#64748B] block mb-1">Lambda</label>
                    <input
                      type="number"
                      step={0.1}
                      min={0}
                      max={5}
                      value={lambdaVal}
                      onChange={(e) => setLambdaVal(Number(e.target.value))}
                      className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2 py-1.5 text-[#162638]"
                    />
                  </div>
                  <div>
                    <label className="text-[11px] text-[#64748B] block mb-1">Concurrency</label>
                    <input
                      type="number"
                      min={1}
                      max={3}
                      value={concurrency}
                      onChange={(e) => setConcurrency(Number(e.target.value))}
                      className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2 py-1.5 text-[#162638]"
                    />
                  </div>
                  <div>
                    <label className="text-[11px] text-[#64748B] block mb-1">Delay (ms)</label>
                    <input
                      type="number"
                      min={0}
                      step={20}
                      value={delayMs}
                      onChange={(e) => setDelayMs(Number(e.target.value))}
                      className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2 py-1.5 text-[#162638]"
                    />
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#64748B]">
                  <label className="flex items-center space-x-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={forceReprocess}
                      onChange={(e) => setForceReprocess(e.target.checked)}
                    />
                    <span>Force new job (re-uses disk embedding cache)</span>
                  </label>
                  <span className="tabular-nums">Target: {estTargetSamples} samples</span>
                </div>

                <button
                  type="button"
                  onClick={handleStartJob}
                  disabled={isStartingJob || !selectedDatasetId}
                  className="cs-btn-primary w-full py-2.5 text-xs cursor-pointer"
                >
                  {isStartingJob ? 'Starting Batch Job...' : 'Start Batch Feature Extraction Job'}
                </button>
              </div>
            </div>

            {/* Right: Job Monitor */}
            <div className="lg:col-span-7 cs-card p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[#DCE2E8]">
                <h3 className="text-sm font-semibold text-[#162638]">
                  2. Batch Job Monitor &amp; Artifact Reconciliation
                </h3>

                <select
                  value={selectedJobId}
                  onChange={(e) => setSelectedJobId(e.target.value)}
                  className="bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2.5 py-1 text-xs text-[#162638] max-w-xs"
                >
                  {jobsList.length === 0 ? (
                    <option value="">No extraction jobs yet</option>
                  ) : (
                    jobsList.map((j) => (
                      <option key={j.job_id} value={j.job_id}>
                        [{j.status}] {j.dataset_name} ({j.feature_config_id.toUpperCase()})
                      </option>
                    ))
                  )}
                </select>
              </div>

              {activeJob ? (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
                    <div className="flex items-center space-x-2">
                      <span className="px-2 py-0.5 rounded border border-[#DCE2E8] bg-[#F4F6F9] font-medium text-[#162638]">
                        {activeJob.status}
                      </span>
                      <span className="text-[#64748B] uppercase">
                        {activeJob.feature_config_id} | &lambda;={activeJob.relational_lambda} |{' '}
                        {activeJob.embedding_model}
                      </span>
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5">
                      {(activeJob.status === 'RUNNING' || activeJob.status === 'QUEUED') && (
                        <button
                          type="button"
                          onClick={() => handleJobAction('pause')}
                          className="cs-btn-secondary px-2.5 py-1 cursor-pointer"
                        >
                          Pause
                        </button>
                      )}
                      {(activeJob.status === 'PAUSED' ||
                        activeJob.status === 'PAUSED_RATE_LIMIT' ||
                        activeJob.status === 'BLOCKED_API_KEY' ||
                        activeJob.status === 'RECOVERY_REQUIRED') && (
                        <>
                          <button
                            type="button"
                            onClick={() => handleJobAction('resume')}
                            className="cs-btn-primary px-2.5 py-1 cursor-pointer"
                          >
                            Resume
                          </button>
                          {(activeJob.status === 'PAUSED_RATE_LIMIT' ||
                            activeJob.status === 'PAUSED' ||
                            activeJob.status === 'BLOCKED_API_KEY') && (
                            <button
                              type="button"
                              onClick={() =>
                                handleJobAction('resume', {
                                  concurrency: 1,
                                  request_delay_ms: 850,
                                  max_retries: 3,
                                })
                              }
                              className="cs-btn-secondary px-2.5 py-1 cursor-pointer"
                            >
                              Resume Quota-Safe
                            </button>
                          )}
                        </>
                      )}
                      {((activeJob.metrics.recovery_required_samples ?? 0) > 0 ||
                        activeJob.status === 'RECOVERY_REQUIRED') && (
                        <button
                          type="button"
                          onClick={handleRecoverFromCache}
                          disabled={isRecovering}
                          className="cs-btn-primary px-2.5 py-1 cursor-pointer"
                        >
                          {isRecovering ? 'Recovering...' : 'Cache Recover (0 API)'}
                        </button>
                      )}
                      {activeJob.metrics.failed_samples > 0 && (
                        <button
                          type="button"
                          onClick={() => handleJobAction('retry-failed')}
                          className="cs-btn-secondary px-2.5 py-1 cursor-pointer"
                        >
                          Retry Failed
                        </button>
                      )}
                      {(activeJob.status === 'RUNNING' ||
                        activeJob.status === 'QUEUED' ||
                        activeJob.status === 'PAUSED' ||
                        activeJob.status === 'PAUSED_RATE_LIMIT' ||
                        activeJob.status === 'BLOCKED_API_KEY') && (
                        <button
                          type="button"
                          onClick={() => handleJobAction('cancel')}
                          className="cs-btn-secondary px-2.5 py-1 cursor-pointer"
                        >
                          Cancel
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Progress Bar */}
                  {(() => {
                    const totalTarget = Math.max(activeJob.metrics.total_target_samples, 0);
                    const uniqueProcessed = Math.min(totalTarget, activeJob.metrics.processed_samples);
                    const recReq = activeJob.metrics.recovery_required_samples ?? 0;
                    const pct =
                      activeJob.metrics.progress_percent !== undefined
                        ? Math.min(100, Math.max(0, activeJob.metrics.progress_percent))
                        : totalTarget > 0
                        ? Math.min(100, Math.round((uniqueProcessed / totalTarget) * 1000) / 10)
                        : 0;
                    const retryAttempts =
                      activeJob.metrics.retry_attempts_total ?? activeJob.metrics.retries_executed ?? 0;

                    return (
                      <div>
                        <div className="flex flex-wrap justify-between text-xs text-[#64748B] mb-1 gap-2 tabular-nums">
                          <span>
                            Validated {uniqueProcessed} / {totalTarget} unique samples
                            {recReq > 0 ? ` | ${recReq} recovery_required` : ''}
                            {activeJob.metrics.pending_samples > 0
                              ? ` | ${activeJob.metrics.pending_samples} pending`
                              : ''}
                          </span>
                          <span>
                            Retries (separate): {retryAttempts} |{' '}
                            <strong className="text-[#162638]">{pct.toFixed(pct % 1 === 0 ? 0 : 1)}%</strong>
                          </span>
                        </div>
                        <div className="h-2 w-full bg-[#F4F6F9] rounded-sm overflow-hidden border border-[#DCE2E8]">
                          <div className="h-full bg-[#244E7A]" style={{ width: `${pct}%` }} />
                        </div>
                      </div>
                    );
                  })()}

                  {/* KPI Grid */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs tabular-nums">
                    <div className="bg-[#F4F6F9] p-2.5 rounded border border-[#DCE2E8]">
                      <div className="text-[11px] text-[#64748B]">Elig / Inelig / RecReq / Pend</div>
                      <div className="font-semibold text-[#162638] mt-0.5">
                        <span className="text-[#328467]">{activeJob.metrics.eligible_samples}</span> /{' '}
                        {activeJob.metrics.ineligible_samples} /{' '}
                        {activeJob.metrics.recovery_required_samples ?? 0} /{' '}
                        {activeJob.metrics.pending_samples}
                      </div>
                    </div>
                    <div className="bg-[#F4F6F9] p-2.5 rounded border border-[#DCE2E8]">
                      <div className="text-[11px] text-[#64748B]">Validated On Disk</div>
                      <div className="font-semibold text-[#162638] mt-0.5">
                        {activeJob.metrics.artifact_validated_samples ??
                          activeJob.metrics.eligible_samples + activeJob.metrics.ineligible_samples}
                      </div>
                    </div>
                    <div className="bg-[#F4F6F9] p-2.5 rounded border border-[#DCE2E8]">
                      <div className="text-[11px] text-[#64748B]">Cache Hits / Misses</div>
                      <div className="font-semibold text-[#162638] mt-0.5">
                        {activeJob.metrics.cache_hits} / {activeJob.metrics.cache_misses}
                      </div>
                    </div>
                    <div className="bg-[#F4F6F9] p-2.5 rounded border border-[#DCE2E8]">
                      <div className="text-[11px] text-[#64748B]">Target LLM Calls</div>
                      <div className="font-semibold text-[#328467] mt-0.5">
                        {activeJob.metrics.llm_generation_calls} (Frozen)
                      </div>
                    </div>
                  </div>

                  {activeJob.error_summary && (
                    <div className="p-2.5 rounded bg-[#FFFBEB] border border-[#FDE68A] text-[#92400E] text-xs">
                      {activeJob.error_summary}
                    </div>
                  )}

                  {/* Export Bar */}
                  <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[#DCE2E8] text-xs">
                    <span className="text-[#64748B] font-mono">Job ID: {activeJob.job_id}</span>
                    <div className="flex items-center space-x-2">
                      <button
                        type="button"
                        onClick={() =>
                          apiDownloadFile(
                            `/api/research/jobs/${activeJob.job_id}/export?format=jsonl`,
                            `features_${activeJob.job_id}.jsonl`
                          )
                        }
                        className="cs-btn-secondary px-2.5 py-1 inline-flex items-center gap-1 cursor-pointer"
                      >
                        <Download className="w-3 h-3" />
                        <span>JSONL</span>
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          apiDownloadFile(
                            `/api/research/jobs/${activeJob.job_id}/export?format=csv`,
                            `features_${activeJob.job_id}.csv`
                          )
                        }
                        className="cs-btn-secondary px-2.5 py-1 inline-flex items-center gap-1 cursor-pointer"
                      >
                        <Download className="w-3 h-3" />
                        <span>CSV</span>
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          apiDownloadFile(
                            `/api/research/jobs/${activeJob.job_id}/export?format=manifest`,
                            `research_manifest_${activeJob.job_id}.json`
                          )
                        }
                        className="cs-btn-secondary px-2.5 py-1 cursor-pointer"
                      >
                        Manifest JSON
                      </button>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="py-12 text-center text-xs text-[#64748B] border border-dashed border-[#DCE2E8] rounded">
                  Select a benchmark dataset on the left and launch an extraction job to inspect progress and cache reuse.
                </div>
              )}
            </div>
          </div>

          {/* Section 3: Readiness & Paired Cohort */}
          {readiness && (
            <div className="cs-card p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[#DCE2E8]">
                <div>
                  <h3 className="text-sm font-semibold text-[#162638]">
                    3. Training Readiness &amp; Paired Cohort Verification (M1&ndash;M7)
                  </h3>
                  <p className="text-xs text-[#64748B]">
                    Verifies sample coverage and identical M4 vs M6 paired evaluation cohorts prior to fitting classifiers.
                  </p>
                </div>
                <div className="text-xs text-[#162638] font-medium tabular-nums">
                  M4 &cap; M6 Paired Cohort: {readiness.paired_cohort_m4_vs_m6.paired_overlap_count} samples (
                  {readiness.paired_cohort_m4_vs_m6.paired_overlap_groups} groups)
                </div>
              </div>

              <div className="overflow-x-auto border border-[#DCE2E8] rounded">
                <table className="w-full text-left text-xs tabular-nums">
                  <thead className="bg-[#F4F6F9] text-[#64748B] border-b border-[#DCE2E8]">
                    <tr>
                      <th className="px-3 py-2 font-medium">Model</th>
                      <th className="px-3 py-2 font-medium">Feature Set</th>
                      <th className="px-3 py-2 font-medium">Eligible Samples</th>
                      <th className="px-3 py-2 font-medium">Groups</th>
                      <th className="px-3 py-2 font-medium">Train / Val / Test</th>
                      <th className="px-3 py-2 font-medium">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#DCE2E8] text-[#162638]">
                    {readiness.models.map((row) => (
                      <tr key={row.model_id} className="bg-[#FFFFFF]">
                        <td className="px-3 py-2 font-semibold">{row.model_id}</td>
                        <td className="px-3 py-2 text-[#64748B]">{row.description}</td>
                        <td className="px-3 py-2">{row.eligible_samples}</td>
                        <td className="px-3 py-2">{row.eligible_groups}</td>
                        <td className="px-3 py-2 text-[#64748B]">
                          {row.split_counts.train} / {row.split_counts.validation} / {row.split_counts.test}
                          {row.split_counts.unassigned > 0 ? ` (+${row.split_counts.unassigned} unsplit)` : ''}
                        </td>
                        <td className="px-3 py-2">
                          {row.ready_for_training ? (
                            <span className="text-[#328467] font-medium">READY</span>
                          ) : (
                            <span className="text-[#64748B]" title={row.blocking_reason || undefined}>
                              {row.blocking_reason || 'BLOCKED'}
                            </span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Section 4: Persisted Feature Records Table */}
          {activeJob && (
            <div className="cs-card p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#DCE2E8]">
                <div>
                  <h3 className="text-sm font-semibold text-[#162638]">
                    4. Extracted Research Feature Records ({featureRecords.length})
                  </h3>
                  <p className="text-xs text-[#64748B]">
                    Inspect per-sample unit signals, null preservation, and relational dynamics.
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <select
                    value={splitFilter}
                    onChange={(e) => setSplitFilter(e.target.value as any)}
                    className="bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2.5 py-1 text-[#162638]"
                  >
                    <option value="all">All Splits</option>
                    <option value="train">Train</option>
                    <option value="validation">Validation</option>
                    <option value="test">Test</option>
                    <option value="unassigned">Unassigned</option>
                  </select>

                  <label className="flex items-center space-x-1.5 px-2.5 py-1 bg-[#F4F6F9] border border-[#DCE2E8] rounded cursor-pointer text-[#162638]">
                    <input
                      type="checkbox"
                      checked={eligibleOnly}
                      onChange={(e) => setEligibleOnly(e.target.checked)}
                    />
                    <span>Eligible Only</span>
                  </label>
                </div>
              </div>

              <div className="overflow-x-auto border border-[#DCE2E8] rounded">
                <table className="w-full text-left text-xs font-mono tabular-nums">
                  <thead className="bg-[#F4F6F9] text-[#64748B] border-b border-[#DCE2E8]">
                    <tr>
                      <th className="px-3 py-2">Sample ID</th>
                      <th className="px-3 py-2">Split</th>
                      <th className="px-3 py-2">H</th>
                      <th className="px-3 py-2">Units</th>
                      <th className="px-3 py-2">B_S_mean</th>
                      <th className="px-3 py-2">B_T_mean</th>
                      <th className="px-3 py-2">R_mismatch</th>
                      <th className="px-3 py-2">R_composite</th>
                      <th className="px-3 py-2">Eligibility</th>
                      <th className="px-3 py-2">Inspect</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#DCE2E8] text-[#162638]">
                    {featureRecords.map((rec) => (
                      <tr key={rec.sample_id} className="hover:bg-[#F4F6F9]">
                        <td className="px-3 py-2 font-medium">{rec.sample_id}</td>
                        <td className="px-3 py-2 text-[#64748B]">{rec.split_assignment}</td>
                        <td className="px-3 py-2">
                          {rec.target_label === 1 ? '1' : rec.target_label === 0 ? '0' : 'null'}
                        </td>
                        <td className="px-3 py-2">{rec.features.unit_count}</td>
                        <td className="px-3 py-2">
                          {rec.predictors_B.B_semantic_mean !== null
                            ? rec.predictors_B.B_semantic_mean
                            : 'null'}
                        </td>
                        <td className="px-3 py-2">
                          {rec.predictors_B.B_structural_mean !== null
                            ? rec.predictors_B.B_structural_mean
                            : 'null'}
                        </td>
                        <td className="px-3 py-2">
                          {rec.predictors_R.R_mismatch_mean !== null
                            ? rec.predictors_R.R_mismatch_mean
                            : 'null'}
                        </td>
                        <td className="px-3 py-2">
                          {rec.predictors_R.R_composite_mean !== null
                            ? rec.predictors_R.R_composite_mean
                            : 'null'}
                        </td>
                        <td className="px-3 py-2">
                          {rec.eligibility.active_config_eligible ? (
                            <span className="text-[#328467]">ELIGIBLE</span>
                          ) : (
                            <span className="text-[#64748B]" title={rec.eligibility.exclusion_reason || undefined}>
                              {rec.eligibility.exclusion_reason || 'INELIGIBLE'}
                            </span>
                          )}
                        </td>
                        <td className="px-3 py-2">
                          <button
                            type="button"
                            onClick={() => setInspectingFeatureRecord(rec)}
                            className="cs-btn-secondary px-2 py-1 text-xs cursor-pointer"
                          >
                            Inspect
                          </button>
                        </td>
                      </tr>
                    ))}
                    {featureRecords.length === 0 && (
                      <tr>
                        <td colSpan={10} className="px-4 py-8 text-center text-[#64748B]">
                          No feature records match the current filter.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          <SampleFeatureInspectorModal
            record={inspectingFeatureRecord}
            onClose={() => setInspectingFeatureRecord(null)}
          />
        </>
      )}
    </div>
  );
}
