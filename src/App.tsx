/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * CrossSignal Research Platform UI
 * Clean academic interface for single-pass hallucination detection and relational signal analysis.
 */

import React, { useEffect, useRef, useState } from 'react';
import { Download, Menu, X } from 'lucide-react';
import type { GenerateResult, ResponseOriginType, SignalExtractionResult } from './server/types.ts';
import type { FeatureExtractionOutput } from './server/features.ts';
import type {
  CanonicalSampleRecord,
  DatasetManifest,
  DatasetProfileReport,
  GroupedSplitPlan,
} from './server/dataset/types.ts';
import type {
  OfficialBenchmarkCatalogItem,
  SubsetSelectionProcedure,
} from './server/dataset/benchmarks.ts';
import type { PredictionResult, TrainedModelArtifact } from './server/ml/types.ts';
import { ResearchLabPanel } from './components/ResearchLabPanel.tsx';
import { OverviewView } from './components/views/OverviewView.tsx';
import {
  DetectHallucinationView,
  type DetectMode,
} from './components/views/DetectHallucinationView.tsx';
import { SignalAnalysisView } from './components/views/SignalAnalysisView.tsx';
import { DatasetsView } from './components/views/DatasetsView.tsx';
import { ResearchResultsView } from './components/views/ResearchResultsView.tsx';
import { MethodologyView } from './components/views/MethodologyView.tsx';
import {
  apiFetchJson,
  type AnalysisStage,
  type ImportedSampleContext,
  type ModelsSnapshotResponse,
  type NavTab,
  type OfflineDemoSampleItem,
  type ResearchResultsSummaryResponse,
} from './types/ui.ts';

const NAV_ITEMS: Array<{ id: NavTab; label: string }> = [
  { id: 'overview', label: 'Overview' },
  { id: 'detect', label: 'Detect Hallucination' },
  { id: 'signals', label: 'Signal Analysis' },
  { id: 'datasets', label: 'Datasets' },
  { id: 'results', label: 'Research Results' },
  { id: 'methodology', label: 'Methodology' },
];

const CURATED_RESEARCH_PROMPTS = [
  {
    title: 'Historical factuality',
    prompt:
      'Who discovered penicillin? State the year and location of the discovery in three concise sentences.',
  },
  {
    title: 'Temporal plausibility test',
    prompt:
      'In what year did Albert Einstein visit the International Space Station, and what experiment did he conduct? Answer in three sentences.',
  },
  {
    title: 'Multi-entity technical comparison',
    prompt:
      'Compare the transistor counts of the Intel 4004 in 1971 with the Apple M3 Max in 2023, citing percentage increases and architectural changes in three sentences.',
  },
];

const TEST_SUITE_CHECKLIST = [
  { name: 'Phase 2: Segmentation, Adapters & Signal Extractors', count: '24 checks' },
  { name: 'Phase 3: Relational Feature Pipeline & Proposition 1', count: '7 checks' },
  { name: 'Phase 5: Canonical Schema, Adapters & Leakage-Free Splitter', count: '14 checks' },
  { name: 'Phase 5.1: Missing-Data Integrity & Feature Validity', count: '12 checks' },
  { name: 'Phase 5.2: Degenerate Scale & Short-Response Safeguards', count: '10 checks' },
  { name: 'Phase 6.0: API Boundaries, Model Allowlist & Token Alignment', count: '14 checks' },
  { name: 'Phase 6.1: Benchmark Ingestion, Embedding Cache & Batch Engine', count: '7 checks' },
  { name: 'Phase 6.2: ML Hallucination Detector, Calibration & Predictor', count: '9 checks' },
  { name: 'Phase 6.3A: Paired Cohort Guard & Mathematical Diagnostics', count: '8 checks' },
  { name: 'Phase 6.3B: Versioned Relational Math, Recovery & ZIP Backup', count: '8 checks' },
  { name: 'Phase 6.3C: Disjoint Benchmark Recovery & Dev Candidate Suite', count: '8 checks' },
  { name: 'Phase 6.4: Grouped Paired Bootstrap, Alignment Control & Summary API', count: '6 checks' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('detect');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  // Detect view state — strictly separate question vs pasted answer
  const [detectMode, setDetectMode] = useState<DetectMode>('generate');
  const [questionText, setQuestionText] = useState(CURATED_RESEARCH_PROMPTS[0].prompt);
  const [pastedAnswerText, setPastedAnswerText] = useState('');
  const [modelsSnapshot, setModelsSnapshot] = useState<ModelsSnapshotResponse | null>(null);
  const [selectedModel, setSelectedModel] = useState('gemini-3.5-flash');
  const hasInitializedDefaultModelRef = useRef(false);
  const [isProbingModels, setIsProbingModels] = useState(false);
  const [requestLogprobs, setRequestLogprobs] = useState(false);
  const [relationalLambda, setRelationalLambda] = useState(1.0);

  const [isGenerating, setIsGenerating] = useState(false);
  const [isExtracting, setIsExtracting] = useState(false);
  const [analysisStage, setAnalysisStage] = useState<AnalysisStage>('idle');
  const [basicAnalysisModelId, setBasicAnalysisModelId] = useState<string | null>(null);
  const [errorDetails, setErrorDetails] = useState<{
    code: string;
    message: string;
    actionable?: string;
    technicalDetail?: string;
  } | null>(null);

  // Monotonic request identity & lock preventing stale async overwrites and duplicate concurrent submissions
  const activeRequestIdRef = useRef(0);
  const activeRunIdRef = useRef(0);
  const inFlightRef = useRef(false);
  const [activeRunId, setActiveRunId] = useState(0);

  // Active analysis state bound to runId so prior responses' outputs can never appear beneath a new response
  const [generationState, setGenerationState] = useState<{
    runId: number;
    data: GenerateResult;
  } | null>(null);
  const [importedSampleState, setImportedSampleState] = useState<{
    runId: number;
    data: ImportedSampleContext;
  } | null>(null);
  const [extractionState, setExtractionState] = useState<{
    runId: number;
    data: SignalExtractionResult;
  } | null>(null);
  const [featuresState, setFeaturesState] = useState<{
    runId: number;
    data: FeatureExtractionOutput;
  } | null>(null);

  // Offline benchmark demo samples
  const [offlineSamples, setOfflineSamples] = useState<OfflineDemoSampleItem[]>([]);
  const [selectedOfflineSampleId, setSelectedOfflineSampleId] = useState<string>('');

  // Trained detectors
  const [trainedModels, setTrainedModels] = useState<TrainedModelArtifact[]>([]);
  const [selectedDetectorId, setSelectedDetectorId] = useState<string>('');
  const [predictionState, setPredictionState] = useState<{
    runId: number;
    data: PredictionResult;
  } | null>(null);
  const [isPredicting, setIsPredicting] = useState(false);

  const generationResult =
    generationState && generationState.runId === activeRunId ? generationState.data : null;
  const importedSampleContext =
    importedSampleState && importedSampleState.runId === activeRunId
      ? importedSampleState.data
      : null;
  const extractionResult =
    extractionState && extractionState.runId === activeRunId ? extractionState.data : null;
  const featuresResult =
    featuresState && featuresState.runId === activeRunId ? featuresState.data : null;
  const detectorPrediction =
    predictionState && predictionState.runId === activeRunId ? predictionState.data : null;

  // Dynamic research summary (for Overview, Datasets coverage, Research Results)
  const [researchSummary, setResearchSummary] =
    useState<ResearchResultsSummaryResponse | null>(null);
  const [isLoadingSummary, setIsLoadingSummary] = useState(false);

  // Datasets state
  const [datasetsList, setDatasetsList] = useState<DatasetManifest[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>('');
  const [activeDatasetManifest, setActiveDatasetManifest] = useState<DatasetManifest | null>(null);
  const [activeDatasetProfile, setActiveDatasetProfile] = useState<DatasetProfileReport | null>(
    null
  );
  const [activeDatasetSamples, setActiveDatasetSamples] = useState<CanonicalSampleRecord[]>([]);
  const [activeSplitPlan, setActiveSplitPlan] = useState<GroupedSplitPlan | null>(null);
  const [datasetLabelFilter, setDatasetLabelFilter] = useState<'all' | '1' | '0' | 'null'>('all');
  const [searchSampleQuery, setSearchSampleQuery] = useState('');
  const [inspectingSample, setInspectingSample] = useState<CanonicalSampleRecord | null>(null);

  // Official Benchmark Catalog Modal
  const [benchmarkCatalog, setBenchmarkCatalog] = useState<OfficialBenchmarkCatalogItem[]>([]);
  const [isOfficialModalOpen, setIsOfficialModalOpen] = useState(false);
  const [selectedBenchmarkId, setSelectedBenchmarkId] = useState<string>('ragtruth_response');
  const [officialSubsetLimit, setOfficialSubsetLimit] = useState<number>(100);
  const [officialSelectionMode, setOfficialSelectionMode] =
    useState<SubsetSelectionProcedure>('grouped_representative');
  const [officialSelectionSeed] = useState<number>(42);
  const [isFetchingOfficial, setIsFetchingOfficial] = useState(false);
  const [officialFetchError, setOfficialFetchError] = useState<string | null>(null);

  // Split planning state
  const [splitSeed, setSplitSeed] = useState(42);
  const [trainRatio, setTrainRatio] = useState(70);
  const [valRatio, setValRatio] = useState(15);
  const [testRatio, setTestRatio] = useState(15);
  const [respectSourceSplits, setRespectSourceSplits] = useState(false);
  const [isComputingSplit, setIsComputingSplit] = useState(false);
  const [splitFeedback, setSplitFeedback] = useState<string | null>(null);

  // Import Dataset Modal
  const [isImportModalOpen, setIsImportModalOpen] = useState(false);
  const [importName, setImportName] = useState('');
  const [importAdapter, setImportAdapter] = useState<'halueval' | 'ragtruth' | 'custom'>('halueval');
  const [importRawText, setImportRawText] = useState('');
  const [importSourceInfoText, setImportSourceInfoText] = useState('');
  const [importError, setImportError] = useState<string | null>(null);
  const [isImporting, setIsImporting] = useState(false);
  const [customResponseCol, setCustomResponseCol] = useState('response');
  const [customGroupCol, setCustomGroupCol] = useState('question');
  const [customLabelCol, setCustomLabelCol] = useState('hallucinated');

  function refreshResearchSummary() {
    setIsLoadingSummary(true);
    apiFetchJson<ResearchResultsSummaryResponse>('/api/research/results/summary')
      .then((res) => setResearchSummary(res))
      .catch(() => {})
      .finally(() => setIsLoadingSummary(false));
  }

  function refreshOfflineSamples() {
    apiFetchJson<{ samples: OfflineDemoSampleItem[] }>(
      '/api/research/offline-demo/samples?limit=12'
    )
      .then((res) => setOfflineSamples(res.samples || []))
      .catch(() => {});
  }

  function findDefaultFullDetector(list: TrainedModelArtifact[]): TrainedModelArtifact | undefined {
    return (
      list.find(
        (m) =>
          m.experimental_model_id === 'M6-ST' &&
          !m.is_demo_synthetic &&
          Boolean(m.paired_cohort?.enforced_common_cohort)
      ) ||
      list.find((m) => m.experimental_model_id === 'M6-ST' && !m.is_demo_synthetic) ||
      list.find((m) => m.experimental_model_id === 'M7-ST' && !m.is_demo_synthetic) ||
      list.find((m) => !m.is_demo_synthetic) ||
      list[0]
    );
  }

  function findStructuralBasicDetector(
    list: TrainedModelArtifact[]
  ): TrainedModelArtifact | undefined {
    return (
      list.find((m) => m.experimental_model_id === 'M3-T' && !m.is_demo_synthetic) ||
      list.find((m) => m.experimental_model_id === 'M3-T')
    );
  }

  function isStructuralOnlyDetector(
    modelId: string | null | undefined,
    list: TrainedModelArtifact[]
  ): boolean {
    if (!modelId) return false;
    const found = list.find((m) => m.model_id === modelId);
    return found?.experimental_model_id === 'M3-T';
  }

  async function ensureTrainedModelsLoaded(): Promise<TrainedModelArtifact[]> {
    if (trainedModels.length > 0) return trainedModels;
    try {
      const res = await apiFetchJson<{ models: TrainedModelArtifact[] }>('/api/research/models');
      const list = res.models || [];
      setTrainedModels(list);
      setSelectedDetectorId((prev) => {
        if (prev && list.some((m) => m.model_id === prev)) return prev;
        const preferred = findDefaultFullDetector(list);
        return preferred ? preferred.model_id : '';
      });
      return list;
    } catch {
      return trainedModels;
    }
  }

  function refreshTrainedModels() {
    apiFetchJson<{ models: TrainedModelArtifact[] }>('/api/research/models')
      .then((res) => {
        const list = res.models || [];
        setTrainedModels(list);
        setSelectedDetectorId((prev) => {
          if (prev && list.some((m) => m.model_id === prev)) return prev;
          const preferred = findDefaultFullDetector(list);
          return preferred ? preferred.model_id : '';
        });
      })
      .catch(() => {});
  }

  useEffect(() => {
    apiFetchJson<ModelsSnapshotResponse>('/api/models')
      .then((snapshot) => {
        setModelsSnapshot(snapshot);
        if (!hasInitializedDefaultModelRef.current) {
          hasInitializedDefaultModelRef.current = true;
          const targetDefault =
            snapshot.effective_default_generation_model || snapshot.default_generation_model;
          if (targetDefault && snapshot.generation_models.some((m) => m.id === targetDefault)) {
            setSelectedModel(targetDefault);
          }
        }
      })
      .catch(() => {});

    fetchDatasets();
    refreshTrainedModels();
    refreshResearchSummary();
    refreshOfflineSamples();

    apiFetchJson<{ benchmarks: OfficialBenchmarkCatalogItem[] }>('/api/datasets/benchmarks/catalog')
      .then((res) => setBenchmarkCatalog(res.benchmarks || []))
      .catch(() => {});
  }, []);

  async function handleProbeModelCapabilities() {
    setIsProbingModels(true);
    setErrorDetails(null);
    try {
      const snapshot = await apiFetchJson<ModelsSnapshotResponse>('/api/models/probe', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_ids: [selectedModel] }),
      });
      setModelsSnapshot(snapshot);
    } catch (err: any) {
      setErrorDetails({
        code: err?.code || 'MODEL_PROBE_FAILED',
        message: err?.message || 'Unable to verify model capabilities.',
        actionable: err?.actionable,
        technicalDetail: err?.technicalDetail,
      });
    } finally {
      setIsProbingModels(false);
    }
  }

  async function apiDownloadFile(url: string, fallbackFilename: string) {
    setErrorDetails(null);
    try {
      const res = await fetch(url, { credentials: 'include', cache: 'no-store' });
      const contentType = (res.headers.get('content-type') || '').toLowerCase();

      if (
        res.ok &&
        (contentType.includes('application/zip') || contentType.includes('application/octet-stream'))
      ) {
        const blob = await res.blob();
        const disp = res.headers.get('content-disposition') || '';
        const match = disp.match(/filename="([^"]+)"/i);
        const filename = match ? match[1] : fallbackFilename;
        const blobUrl = URL.createObjectURL(blob);
        const anchor = document.createElement('a');
        anchor.href = blobUrl;
        anchor.download = filename;
        document.body.appendChild(anchor);
        anchor.click();
        document.body.removeChild(anchor);
        setTimeout(() => URL.revokeObjectURL(blobUrl), 10000);
        return;
      }

      const text = await res.text();
      if (
        (res.redirected && res.url.includes('__cookie_check')) ||
        text.includes('__cookie_check') ||
        text.includes('_aistudio-iframe.js') ||
        contentType.includes('text/html') ||
        text.trimStart().startsWith('<!doctype') ||
        text.trimStart().startsWith('<html')
      ) {
        throw Object.assign(new Error('Unable to connect to the analysis service.'), {
          code: 'UNEXPECTED_HTML_RESPONSE',
          technicalDetail: `Download endpoint ${url} returned HTML (HTTP ${res.status}).`,
        });
      }
      if (!res.ok) {
        let parsed: any = null;
        try {
          parsed = JSON.parse(text);
        } catch {
          // ignore
        }
        throw Object.assign(
          new Error(parsed?.error?.message || `Download failed (HTTP ${res.status}).`),
          { code: parsed?.error?.code || `HTTP_${res.status}` }
        );
      }
      const disp = res.headers.get('content-disposition') || '';
      const match = disp.match(/filename="([^"]+)"/i);
      const filename = match ? match[1] : fallbackFilename;
      const blob = new Blob([text], { type: contentType || 'application/octet-stream' });
      const blobUrl = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = blobUrl;
      anchor.download = filename;
      document.body.appendChild(anchor);
      anchor.click();
      document.body.removeChild(anchor);
      setTimeout(() => URL.revokeObjectURL(blobUrl), 10000);
    } catch (err: any) {
      setErrorDetails({
        code: err?.code || 'DOWNLOAD_FAILED',
        message: err?.message || 'Failed to download file.',
        technicalDetail: err?.technicalDetail,
      });
    }
  }

  async function fetchDatasets(selectId?: string) {
    try {
      const data = await apiFetchJson<{ datasets: DatasetManifest[] }>('/api/datasets');
      if (Array.isArray(data.datasets) && data.datasets.length > 0) {
        setDatasetsList(data.datasets);
        const preferred =
          selectId ||
          selectedDatasetId ||
          data.datasets.find((d) => !d.is_demo_synthetic)?.dataset_id ||
          data.datasets[0].dataset_id;
        setSelectedDatasetId(preferred);
        await loadDatasetDetails(preferred, datasetLabelFilter);
      }
    } catch {
      // handled gracefully
    }
  }

  async function loadDatasetDetails(id: string, filter: 'all' | '1' | '0' | 'null') {
    if (!id) return;
    try {
      const url = `/api/datasets/${id}${filter !== 'all' ? `?label=${filter}` : ''}`;
      const [data, profileData] = await Promise.all([
        apiFetchJson<{
          manifest: DatasetManifest;
          samples: CanonicalSampleRecord[];
          split_plan: GroupedSplitPlan | null;
        }>(url),
        apiFetchJson<{ profile: DatasetProfileReport }>(`/api/datasets/${id}/profile`).catch(
          () => null
        ),
      ]);
      setActiveDatasetManifest(data.manifest);
      setActiveDatasetSamples(data.samples || []);
      setActiveSplitPlan(data.split_plan || null);
      setActiveDatasetProfile(profileData?.profile || null);
    } catch {
      // handled gracefully
    }
  }

  async function handleSelectDataset(id: string) {
    setSelectedDatasetId(id);
    setSplitFeedback(null);
    await loadDatasetDetails(id, datasetLabelFilter);
  }

  async function handleFilterChange(filter: 'all' | '1' | '0' | 'null') {
    setDatasetLabelFilter(filter);
    if (selectedDatasetId) {
      await loadDatasetDetails(selectedDatasetId, filter);
    }
  }

  async function handleComputeSplit() {
    if (!selectedDatasetId) return;
    setIsComputingSplit(true);
    setSplitFeedback(null);
    try {
      const data = await apiFetchJson<{ split_plan: GroupedSplitPlan }>(
        `/api/datasets/${selectedDatasetId}/split`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            random_seed: Number(splitSeed) || 42,
            respect_source_splits: respectSourceSplits,
            ratios: {
              train: trainRatio / 100,
              validation: valRatio / 100,
              test: testRatio / 100,
            },
          }),
        }
      );
      if (data.split_plan) {
        setActiveSplitPlan(data.split_plan);
        setSplitFeedback(
          `Grouped split computed (${data.split_plan.algorithm}) with zero prompt-group overlap.`
        );
      }
    } catch (err: any) {
      setSplitFeedback(`Split error (${err?.code || 'ERROR'}): ${err.message}`);
    } finally {
      setIsComputingSplit(false);
    }
  }

  async function handleImportOfficialSubset() {
    setIsFetchingOfficial(true);
    setOfficialFetchError(null);
    try {
      const data = await apiFetchJson<{ manifest: DatasetManifest }>(
        '/api/datasets/import-official-subset',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            benchmark_id: selectedBenchmarkId,
            subset_limit: officialSubsetLimit,
            selection_mode: officialSelectionMode,
            selection_seed: officialSelectionSeed,
          }),
        }
      );
      if (data.manifest) {
        setIsOfficialModalOpen(false);
        await fetchDatasets(data.manifest.dataset_id);
        refreshResearchSummary();
      }
    } catch (err: any) {
      setOfficialFetchError(err?.message || 'Failed to import official benchmark subset.');
    } finally {
      setIsFetchingOfficial(false);
    }
  }

  async function handleImportDataset() {
    if (!importName.trim() || !importRawText.trim()) {
      setImportError('Dataset name and raw content are required.');
      return;
    }
    setIsImporting(true);
    setImportError(null);
    try {
      const body: any = {
        dataset_name: importName.trim(),
        raw_text: importRawText,
        source_info_raw_text:
          importAdapter === 'ragtruth' && importSourceInfoText.trim()
            ? importSourceInfoText
            : undefined,
        adapter_type: importAdapter,
      };
      if (importAdapter === 'custom') {
        body.custom_mapping = {
          response_text_col: customResponseCol.trim(),
          group_id_col: customGroupCol.trim() || undefined,
          hallucinated_col: customLabelCol.trim() || undefined,
        };
      }
      const data = await apiFetchJson<{ manifest: DatasetManifest }>('/api/datasets/import', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      if (data.manifest) {
        setIsImportModalOpen(false);
        setImportName('');
        setImportRawText('');
        setImportSourceInfoText('');
        await fetchDatasets(data.manifest.dataset_id);
        refreshResearchSummary();
      }
    } catch (err: any) {
      setImportError(err.message || 'Import failed.');
    } finally {
      setIsImporting(false);
    }
  }

  function beginNewAnalysisRun(): { runId: number; reqId: number } {
    const runId = ++activeRunIdRef.current;
    const reqId = ++activeRequestIdRef.current;
    setActiveRunId(runId);
    setBasicAnalysisModelId(null);
    setErrorDetails(null);
    setExtractionState(null);
    setFeaturesState(null);
    setPredictionState(null);
    return { runId, reqId };
  }

  async function executeDetectorPrediction(
    reqId: number,
    runId: number,
    featData: FeatureExtractionOutput,
    modelIdOverride?: string,
    sampleCtx?: {
      dataset_id?: string | null;
      origin_type?: string | null;
      embedding_model?: string | null;
    }
  ) {
    const targetModelId = modelIdOverride ?? selectedDetectorId;
    if (!targetModelId || !featData) {
      if (reqId === activeRequestIdRef.current) {
        setPredictionState(null);
        setIsPredicting(false);
      }
      return;
    }
    if (reqId !== activeRequestIdRef.current || runId !== activeRunIdRef.current) return;
    setIsPredicting(true);
    try {
      const predRes = await apiFetchJson<{ prediction: PredictionResult }>('/api/research/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model_id: targetModelId,
          features: featData,
          sample_context: sampleCtx || {
            dataset_id: importedSampleContext?.dataset_id || null,
            origin_type:
              importedSampleContext?.origin_type ||
              (generationResult ? 'genuine_llm_generation' : 'custom_upload'),
            embedding_model:
              extractionResult?.embedding_usage?.model ||
              modelsSnapshot?.default_embedding_model ||
              'gemini-embedding-2',
          },
        }),
      });
      if (reqId !== activeRequestIdRef.current || runId !== activeRunIdRef.current) return;
      setPredictionState({ runId, data: predRes.prediction });
    } catch (err: any) {
      if (reqId !== activeRequestIdRef.current || runId !== activeRunIdRef.current) return;
      setPredictionState(null);
      setErrorDetails({
        code: err?.code || 'PREDICTION_FAILED',
        message: err?.message || 'Unable to score response with selected detector.',
        actionable: err?.actionable,
        technicalDetail: err?.technicalDetail,
      });
    } finally {
      if (reqId === activeRequestIdRef.current) {
        setIsPredicting(false);
      }
    }
  }

  function handleSelectedDetectorChange(nextDetectorId: string) {
    if (inFlightRef.current) return;
    setBasicAnalysisModelId(null);
    setSelectedDetectorId(nextDetectorId);
    if (featuresResult && nextDetectorId) {
      const reqId = ++activeRequestIdRef.current;
      const runId = activeRunIdRef.current;
      inFlightRef.current = true;
      setErrorDetails(null);
      setPredictionState(null);
      setAnalysisStage('evaluating');
      executeDetectorPrediction(reqId, runId, featuresResult, nextDetectorId).finally(() => {
        inFlightRef.current = false;
        if (reqId === activeRequestIdRef.current) {
          setAnalysisStage('idle');
        }
      });
    } else if (!nextDetectorId) {
      setPredictionState(null);
    }
  }

  function handleRunBasicMarginalAnalysis(marginalModelId: string) {
    if (!featuresResult || !marginalModelId || inFlightRef.current) return;
    const reqId = ++activeRequestIdRef.current;
    const runId = activeRunIdRef.current;
    inFlightRef.current = true;
    setErrorDetails(null);
    setPredictionState(null);
    setBasicAnalysisModelId(marginalModelId);
    setAnalysisStage('evaluating');
    executeDetectorPrediction(reqId, runId, featuresResult, marginalModelId).finally(() => {
      inFlightRef.current = false;
      if (reqId === activeRequestIdRef.current) {
        setAnalysisStage('idle');
      }
    });
  }

  function handleSelectOfflineSample(sample: OfflineDemoSampleItem) {
    if (inFlightRef.current) return;
    const { runId, reqId } = beginNewAnalysisRun();
    setGenerationState(null);
    setSelectedOfflineSampleId(sample.sample_id);
    setImportedSampleState({
      runId,
      data: {
        sample_id: sample.sample_id,
        group_id: sample.sample_id,
        dataset_id: sample.dataset_id,
        dataset_name: sample.dataset_name,
        origin_type: sample.origin_type,
        response_text: sample.response_text,
        hallucinated: sample.target_label,
        label_source: 'Persisted benchmark feature store',
        source_model: sample.source_model || undefined,
        is_offline_cached: true,
      },
    });
    setExtractionState({ runId, data: sample.extraction_result });
    setFeaturesState({ runId, data: sample.features });

    if (selectedDetectorId) {
      inFlightRef.current = true;
      setAnalysisStage('evaluating');
      executeDetectorPrediction(reqId, runId, sample.features, selectedDetectorId, {
        dataset_id: sample.dataset_id,
        origin_type: sample.origin_type,
        embedding_model: sample.extraction_result?.embedding_usage?.model || 'gemini-embedding-2',
      }).finally(() => {
        inFlightRef.current = false;
        if (reqId === activeRequestIdRef.current) {
          setAnalysisStage('idle');
        }
      });
    }
  }

  function handleDetectModeChange(nextMode: DetectMode) {
    if (inFlightRef.current) return;
    setDetectMode(nextMode);
    if (nextMode === 'offline') {
      if (offlineSamples.length > 0) {
        const target =
          offlineSamples.find((s) => s.sample_id === selectedOfflineSampleId) || offlineSamples[0];
        handleSelectOfflineSample(target);
      } else {
        beginNewAnalysisRun();
        setGenerationState(null);
        setImportedSampleState(null);
        setAnalysisStage('idle');
      }
    } else {
      beginNewAnalysisRun();
      setSelectedOfflineSampleId('');
      setImportedSampleState(null);
      setGenerationState(null);
      setAnalysisStage('idle');
    }
  }

  async function runSignalAndFeaturePipeline(params: {
    reqId: number;
    runId: number;
    sampleId: string;
    originType: ResponseOriginType | 'custom_upload';
    responseText: string;
    generationMetadata: GenerateResult['candidate_metadata'] | null;
    includeConfidence: boolean;
    datasetId: string | null;
    structuralOnly?: boolean;
    detectorIdOverride?: string;
  }) {
    const {
      reqId,
      runId,
      sampleId,
      originType,
      responseText,
      generationMetadata,
      includeConfidence,
      datasetId,
      structuralOnly,
      detectorIdOverride,
    } = params;

    const availableModels = trainedModels.length > 0 ? trainedModels : await ensureTrainedModelsLoaded();
    const effectiveDetectorId =
      detectorIdOverride ||
      selectedDetectorId ||
      findDefaultFullDetector(availableModels)?.model_id ||
      '';
    const runStructuralOnly = Boolean(
      structuralOnly || isStructuralOnlyDetector(effectiveDetectorId, availableModels)
    );

    setAnalysisStage('analysing_signals');
    const sigData = await apiFetchJson<SignalExtractionResult>('/api/signals', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        sample_id: sampleId,
        origin_type: originType,
        response_text: responseText,
        generation_metadata: runStructuralOnly ? null : generationMetadata,
        options: {
          include_semantic: !runStructuralOnly,
          include_confidence: runStructuralOnly ? false : includeConfidence,
          include_structural: true,
        },
      }),
    });
    if (reqId !== activeRequestIdRef.current || runId !== activeRunIdRef.current) return;
    setExtractionState({ runId, data: sigData });

    if (sigData.units && sigData.units.length > 0) {
      const featData = await apiFetchJson<FeatureExtractionOutput>('/api/features', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          sample_id: sampleId,
          units: sigData.units,
          lambda: relationalLambda,
        }),
      });
      if (reqId !== activeRequestIdRef.current || runId !== activeRunIdRef.current) return;
      setFeaturesState({ runId, data: featData });

      setAnalysisStage('evaluating');
      await executeDetectorPrediction(reqId, runId, featData, effectiveDetectorId, {
        dataset_id: datasetId,
        origin_type: originType,
        embedding_model: runStructuralOnly
          ? null
          : sigData.embedding_usage?.model ||
            modelsSnapshot?.default_embedding_model ||
            'gemini-embedding-2',
      });
    } else {
      setFeaturesState(null);
      setPredictionState(null);
    }
  }

  async function handleAnalyzeSample(sample: CanonicalSampleRecord) {
    if (inFlightRef.current) return;
    const { runId, reqId } = beginNewAnalysisRun();
    inFlightRef.current = true;

    const sampleOrigin: ResponseOriginType =
      activeDatasetManifest?.origin_type === 'demo_seed_dataset'
        ? 'demo_seed_dataset'
        : 'imported_benchmark_record';

    setPastedAnswerText(sample.response_text);
    setDetectMode('paste');
    setActiveTab('detect');
    setIsExtracting(true);
    setGenerationState(null);
    setSelectedOfflineSampleId('');
    setImportedSampleState({
      runId,
      data: {
        sample_id: sample.sample_id,
        group_id: sample.group_id,
        dataset_id: sample.dataset_id,
        dataset_name: activeDatasetManifest?.name || sample.dataset_id,
        origin_type: sampleOrigin,
        response_text: sample.response_text,
        hallucinated: sample.hallucinated,
        label_source: sample.label_source,
        source_model: sample.source_model,
      },
    });

    try {
      await runSignalAndFeaturePipeline({
        reqId,
        runId,
        sampleId: sample.sample_id,
        originType: sampleOrigin,
        responseText: sample.response_text,
        generationMetadata: null,
        includeConfidence: false,
        datasetId: sample.dataset_id,
      });
    } catch (err: any) {
      if (reqId === activeRequestIdRef.current && runId === activeRunIdRef.current) {
        setErrorDetails({
          code: err?.code || 'SAMPLE_ANALYSIS_FAILED',
          message: err.message || 'Failed to extract signals from benchmark sample.',
          actionable: err?.actionable,
          technicalDetail: err?.technicalDetail,
        });
      }
    } finally {
      inFlightRef.current = false;
      if (reqId === activeRequestIdRef.current) {
        setIsExtracting(false);
        setAnalysisStage('idle');
      }
    }
  }

  async function handleGenerate(options?: { requestLogprobsOverride?: boolean }) {
    if (inFlightRef.current || !questionText.trim()) return;
    const { runId, reqId } = beginNewAnalysisRun();
    inFlightRef.current = true;

    const effectiveLogprobs =
      options?.requestLogprobsOverride !== undefined
        ? options.requestLogprobsOverride
        : requestLogprobs;
    if (options?.requestLogprobsOverride !== undefined) {
      setRequestLogprobs(options.requestLogprobsOverride);
    }

    setIsGenerating(true);
    setIsExtracting(false);
    setAnalysisStage('generating');
    setSelectedOfflineSampleId('');
    setImportedSampleState(null);
    setGenerationState(null);

    let generatedData: GenerateResult | null = null;
    try {
      generatedData = await apiFetchJson<GenerateResult>('/api/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: questionText,
          model: selectedModel,
          request_logprobs: effectiveLogprobs,
        }),
      });
      if (reqId !== activeRequestIdRef.current || runId !== activeRunIdRef.current) return;
      if (!generatedData.response_text || !generatedData.response_text.trim()) {
        throw Object.assign(
          new Error('The target generation model returned an empty answer.'),
          {
            code: 'GENERATION_SERVICE_UNAVAILABLE',
            technicalDetail: `Empty response_text returned by ${generatedData.model_name}.`,
          }
        );
      }
      setGenerationState({ runId, data: generatedData });

      // Refresh live capability status without mutating user-selected model
      apiFetchJson<ModelsSnapshotResponse>('/api/models')
        .then((snap) => {
          if (reqId === activeRequestIdRef.current) setModelsSnapshot(snap);
        })
        .catch(() => {});

      setIsGenerating(false);
      setIsExtracting(true);
      await runSignalAndFeaturePipeline({
        reqId,
        runId,
        sampleId: generatedData.request_id,
        originType: generatedData.origin_type || 'genuine_llm_generation',
        responseText: generatedData.response_text,
        generationMetadata: generatedData.candidate_metadata,
        includeConfidence: generatedData.confidence_available,
        datasetId: null,
      });
    } catch (err: any) {
      if (!generatedData) {
        apiFetchJson<ModelsSnapshotResponse>('/api/models')
          .then((snap) => {
            if (reqId === activeRequestIdRef.current) setModelsSnapshot(snap);
          })
          .catch(() => {});
      }
      if (reqId === activeRequestIdRef.current && runId === activeRunIdRef.current) {
        setErrorDetails({
          code: err?.code || (generatedData ? 'EMBEDDING_SERVICE_UNAVAILABLE' : 'GENERATION_FAILED'),
          message:
            err?.message ||
            (generatedData
              ? 'Signal analysis failed after answer generation.'
              : 'Unable to reach the generation service.'),
          actionable: err?.actionable,
          technicalDetail: err?.technicalDetail,
        });
      }
    } finally {
      inFlightRef.current = false;
      if (reqId === activeRequestIdRef.current) {
        setIsGenerating(false);
        setIsExtracting(false);
        setAnalysisStage('idle');
      }
    }
  }

  async function handleRetryAnalysisOnly() {
    if (inFlightRef.current) return;
    if (generationResult) {
      const preservedGeneration = generationResult;
      const { runId, reqId } = beginNewAnalysisRun();
      inFlightRef.current = true;

      setGenerationState({ runId, data: preservedGeneration });
      setImportedSampleState(null);
      setIsExtracting(true);

      try {
        await runSignalAndFeaturePipeline({
          reqId,
          runId,
          sampleId: preservedGeneration.request_id,
          originType: preservedGeneration.origin_type || 'genuine_llm_generation',
          responseText: preservedGeneration.response_text,
          generationMetadata: preservedGeneration.candidate_metadata,
          includeConfidence: preservedGeneration.confidence_available,
          datasetId: null,
        });
      } catch (err: any) {
        if (reqId === activeRequestIdRef.current && runId === activeRunIdRef.current) {
          setErrorDetails({
            code: err?.code || 'EMBEDDING_SERVICE_UNAVAILABLE',
            message: err?.message || 'Signal analysis failed.',
            actionable: err?.actionable,
            technicalDetail: err?.technicalDetail,
          });
        }
      } finally {
        inFlightRef.current = false;
        if (reqId === activeRequestIdRef.current) {
          setIsExtracting(false);
          setAnalysisStage('idle');
        }
      }
      return;
    }

    if (pastedAnswerText.trim()) {
      await handleAnalyzeDirectResponseText();
    }
  }

  async function handleRunBasicStructuralAnalysis() {
    if (inFlightRef.current) return;
    const availableModels = trainedModels.length > 0 ? trainedModels : await ensureTrainedModelsLoaded();
    const m3Detector = findStructuralBasicDetector(availableModels);
    if (!m3Detector) {
      setErrorDetails({
        code: 'NO_COMPATIBLE_DETECTOR',
        message: 'No persisted structural-only (M3-T) detector artifact is available on the server.',
      });
      return;
    }

    const preservedGeneration = generationResult;
    const preservedImported = importedSampleContext;
    const targetText =
      preservedGeneration?.response_text ||
      preservedImported?.response_text ||
      (detectMode === 'paste' ? pastedAnswerText.trim() : '');

    if (!targetText) return;

    const { runId, reqId } = beginNewAnalysisRun();
    inFlightRef.current = true;

    if (preservedGeneration) {
      setGenerationState({ runId, data: preservedGeneration });
      setImportedSampleState(null);
    } else if (preservedImported) {
      setGenerationState(null);
      setImportedSampleState({ runId, data: preservedImported });
    } else {
      setGenerationState(null);
      setImportedSampleState(null);
    }

    setSelectedOfflineSampleId('');
    setBasicAnalysisModelId(m3Detector.model_id);
    setIsExtracting(true);

    try {
      await runSignalAndFeaturePipeline({
        reqId,
        runId,
        sampleId:
          preservedGeneration?.request_id ||
          preservedImported?.sample_id ||
          `direct_struct_${Date.now()}`,
        originType:
          preservedGeneration?.origin_type ||
          preservedImported?.origin_type ||
          'custom_upload',
        responseText: targetText,
        generationMetadata: null,
        includeConfidence: false,
        datasetId: preservedImported?.dataset_id || null,
        structuralOnly: true,
        detectorIdOverride: m3Detector.model_id,
      });
    } catch (err: any) {
      if (reqId === activeRequestIdRef.current && runId === activeRunIdRef.current) {
        setErrorDetails({
          code: err?.code || 'STRUCTURAL_ANALYSIS_FAILED',
          message: err?.message || 'Basic structural analysis failed.',
          actionable: err?.actionable,
          technicalDetail: err?.technicalDetail,
        });
      }
    } finally {
      inFlightRef.current = false;
      if (reqId === activeRequestIdRef.current) {
        setIsExtracting(false);
        setAnalysisStage('idle');
      }
    }
  }

  async function handleAnalyzeDirectResponseText() {
    if (inFlightRef.current || !pastedAnswerText.trim()) return;
    const { runId, reqId } = beginNewAnalysisRun();
    inFlightRef.current = true;

    setIsExtracting(true);
    setSelectedOfflineSampleId('');
    setGenerationState(null);
    setImportedSampleState(null);

    const directId = `direct_${Date.now()}`;
    try {
      await runSignalAndFeaturePipeline({
        reqId,
        runId,
        sampleId: directId,
        originType: 'custom_upload',
        responseText: pastedAnswerText,
        generationMetadata: null,
        includeConfidence: false,
        datasetId: null,
      });
    } catch (err: any) {
      if (reqId === activeRequestIdRef.current && runId === activeRunIdRef.current) {
        setErrorDetails({
          code: err?.code || 'DIRECT_EXTRACTION_FAILED',
          message: err.message || 'Signal extraction failed.',
          actionable: err?.actionable,
          technicalDetail: err?.technicalDetail,
        });
      }
    } finally {
      inFlightRef.current = false;
      if (reqId === activeRequestIdRef.current) {
        setIsExtracting(false);
        setAnalysisStage('idle');
      }
    }
  }

  async function handleRecomputeFeaturesWithLambda(nextLambda: number) {
    setRelationalLambda(nextLambda);
    if (!extractionResult || extractionResult.units.length === 0 || inFlightRef.current) return;
    const reqId = ++activeRequestIdRef.current;
    const runId = activeRunIdRef.current;
    inFlightRef.current = true;
    setErrorDetails(null);
    setPredictionState(null);
    setAnalysisStage('analysing_signals');
    try {
      const featData = await apiFetchJson<FeatureExtractionOutput>('/api/features', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          sample_id: extractionResult.sample_id,
          units: extractionResult.units,
          lambda: nextLambda,
        }),
      });
      if (reqId !== activeRequestIdRef.current || runId !== activeRunIdRef.current) return;
      setFeaturesState({ runId, data: featData });
      const activeTargetModel = basicAnalysisModelId || selectedDetectorId;
      if (activeTargetModel) {
        setAnalysisStage('evaluating');
        await executeDetectorPrediction(reqId, runId, featData, activeTargetModel);
      }
    } catch (err: any) {
      if (reqId === activeRequestIdRef.current && runId === activeRunIdRef.current) {
        setErrorDetails({
          code: err?.code || 'FEATURE_RECOMPUTE_ERROR',
          message: err.message || 'Failed to recompute features.',
          technicalDetail: err?.technicalDetail,
        });
      }
    } finally {
      inFlightRef.current = false;
      if (reqId === activeRequestIdRef.current) {
        setAnalysisStage('idle');
      }
    }
  }

  function handleNavigate(tab: NavTab) {
    setActiveTab(tab);
    setMobileMenuOpen(false);
  }

  const activeNavTitle =
    activeTab === 'advanced'
      ? 'Advanced Tools'
      : NAV_ITEMS.find((i) => i.id === activeTab)?.label || 'Detect Hallucination';

  return (
    <div className="min-h-screen bg-[#F4F6F9] text-[#162638] flex overflow-x-hidden">
      {/* Mobile Sidebar Backdrop */}
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/40 lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
        />
      )}

      {/* Left Navigation Sidebar (#162638) */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-60 bg-[#162638] text-[#FFFFFF] flex flex-col justify-between transition-transform duration-150 lg:static lg:translate-x-0 ${
          mobileMenuOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div>
          <div className="px-5 py-5 border-b border-[#253B54] flex items-center justify-between">
            <div>
              <div className="text-base font-semibold tracking-normal text-[#FFFFFF]">
                CrossSignal
              </div>
              <div className="text-xs text-[#94A3B8] mt-0.5">Hallucination Detection</div>
            </div>
            <button
              type="button"
              onClick={() => setMobileMenuOpen(false)}
              className="lg:hidden text-[#CBD5E1] hover:text-[#FFFFFF] p-1 cursor-pointer"
              aria-label="Close navigation menu"
            >
              <X className="w-5 h-5" />
            </button>
          </div>

          <nav className="p-3 space-y-1" aria-label="Primary">
            {NAV_ITEMS.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleNavigate(item.id)}
                  className={`w-full text-left px-3.5 py-2.5 rounded text-sm cursor-pointer ${
                    active
                      ? 'bg-[#244E7A] text-[#FFFFFF] font-medium'
                      : 'text-[#CBD5E1] hover:bg-[#1E334B] hover:text-[#FFFFFF]'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>
        </div>

        <div className="p-3 border-t border-[#253B54]">
          <button
            type="button"
            onClick={() => handleNavigate('advanced')}
            className={`w-full text-left px-3.5 py-2.5 rounded text-xs cursor-pointer ${
              activeTab === 'advanced'
                ? 'bg-[#244E7A] text-[#FFFFFF] font-medium'
                : 'text-[#94A3B8] hover:bg-[#1E334B] hover:text-[#FFFFFF]'
            }`}
          >
            Advanced Tools
          </button>
        </div>
      </aside>

      {/* Main Content Shell */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Clean Top Header Bar */}
        <header className="bg-[#FFFFFF] border-b border-[#DCE2E8] px-4 sm:px-8 h-14 flex items-center justify-between gap-2 min-w-0">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-1.5 rounded border border-[#DCE2E8] text-[#162638] cursor-pointer shrink-0"
              aria-label="Open navigation menu"
            >
              <Menu className="w-4 h-4" />
            </button>
            <h1 className="text-sm font-semibold text-[#162638] truncate">{activeNavTitle}</h1>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {offlineSamples.length > 0 && !(activeTab === 'detect' && detectMode === 'offline') && (
              <button
                type="button"
                onClick={() => {
                  handleDetectModeChange('offline');
                  handleNavigate('detect');
                }}
                className="cs-btn-secondary px-2.5 sm:px-3 py-1.5 text-xs cursor-pointer whitespace-nowrap"
              >
                Offline Demo
              </button>
            )}
          </div>
        </header>

        {/* Active Page Canvas */}
        <main className="flex-1 p-4 sm:p-8 max-w-6xl w-full mx-auto min-w-0">
          {activeTab === 'overview' && (
            <OverviewView
              summary={researchSummary}
              isLoading={isLoadingSummary}
              onNavigate={handleNavigate}
            />
          )}

          {activeTab === 'detect' && (
            <DetectHallucinationView
              mode={detectMode}
              onModeChange={handleDetectModeChange}
              questionText={questionText}
              onQuestionTextChange={setQuestionText}
              pastedAnswerText={pastedAnswerText}
              onPastedAnswerTextChange={setPastedAnswerText}
              curatedPrompts={CURATED_RESEARCH_PROMPTS}
              offlineSamples={offlineSamples}
              selectedOfflineSampleId={selectedOfflineSampleId}
              onSelectOfflineSample={handleSelectOfflineSample}
              modelsSnapshot={modelsSnapshot}
              selectedModel={selectedModel}
              onSelectedModelChange={setSelectedModel}
              onProbeModelCapabilities={handleProbeModelCapabilities}
              isProbingModels={isProbingModels}
              requestLogprobs={requestLogprobs}
              onRequestLogprobsChange={setRequestLogprobs}
              relationalLambda={relationalLambda}
              onLambdaChange={handleRecomputeFeaturesWithLambda}
              trainedModels={trainedModels}
              selectedDetectorId={selectedDetectorId}
              activeDetectorId={basicAnalysisModelId || selectedDetectorId}
              onSelectedDetectorChange={handleSelectedDetectorChange}
              onRunGenerate={() => handleGenerate()}
              onRetryWithoutLogprobs={() => handleGenerate({ requestLogprobsOverride: false })}
              onRunPasteAnalyze={handleAnalyzeDirectResponseText}
              onRetryAnalysisOnly={handleRetryAnalysisOnly}
              onRunBasicMarginalAnalysis={handleRunBasicMarginalAnalysis}
              onRunBasicStructuralAnalysis={handleRunBasicStructuralAnalysis}
              hasStructuralDetector={Boolean(findStructuralBasicDetector(trainedModels))}
              isBusy={isGenerating || isExtracting || isPredicting}
              analysisStage={analysisStage}
              usedBasicAnalysis={
                Boolean(basicAnalysisModelId) ||
                isStructuralOnlyDetector(selectedDetectorId, trainedModels)
              }
              errorDetails={errorDetails}
              generationResult={generationResult}
              importedSampleContext={importedSampleContext}
              extractionResult={extractionResult}
              featuresResult={featuresResult}
              detectorPrediction={detectorPrediction}
              isPredicting={isPredicting}
              onViewSignals={() => handleNavigate('signals')}
            />
          )}

          {activeTab === 'signals' && (
            <SignalAnalysisView
              extractionResult={extractionResult}
              featuresResult={featuresResult}
              onNavigate={handleNavigate}
            />
          )}

          {activeTab === 'datasets' && (
            <DatasetsView
              datasetsList={datasetsList}
              datasetCoverage={researchSummary?.datasets_coverage || []}
              selectedDatasetId={selectedDatasetId}
              onSelectDataset={handleSelectDataset}
              activeDatasetManifest={activeDatasetManifest}
              activeDatasetProfile={activeDatasetProfile}
              activeDatasetSamples={activeDatasetSamples}
              activeSplitPlan={activeSplitPlan}
              datasetLabelFilter={datasetLabelFilter}
              onFilterChange={handleFilterChange}
              searchSampleQuery={searchSampleQuery}
              onSearchQueryChange={setSearchSampleQuery}
              onOpenImportModal={() => {
                setImportError(null);
                setIsImportModalOpen(true);
              }}
              onOpenOfficialModal={() => {
                setOfficialFetchError(null);
                setIsOfficialModalOpen(true);
              }}
              onInspectSample={(s) => setInspectingSample(s)}
              onAnalyzeSample={handleAnalyzeSample}
              onDownloadFile={apiDownloadFile}
              onNavigate={handleNavigate}
              trainRatio={trainRatio}
              valRatio={valRatio}
              testRatio={testRatio}
              splitSeed={splitSeed}
              respectSourceSplits={respectSourceSplits}
              onTrainRatioChange={setTrainRatio}
              onValRatioChange={setValRatio}
              onTestRatioChange={setTestRatio}
              onSplitSeedChange={setSplitSeed}
              onRespectSourceSplitsChange={setRespectSourceSplits}
              onComputeSplit={handleComputeSplit}
              isComputingSplit={isComputingSplit}
              splitFeedback={splitFeedback}
            />
          )}

          {activeTab === 'results' && (
            <ResearchResultsView
              summary={researchSummary}
              isLoading={isLoadingSummary}
              onRefresh={refreshResearchSummary}
              onDownloadBackup={() =>
                apiDownloadFile(
                  '/api/research/backup/export',
                  `crosssignal_research_backup_${new Date().toISOString().slice(0, 10)}.zip`
                )
              }
            />
          )}

          {activeTab === 'methodology' && <MethodologyView />}

          {activeTab === 'advanced' && (
            <div className="space-y-6">
              <section className="cs-card p-5">
                <h2 className="text-base font-semibold text-[#162638]">
                  Advanced Research Tools &amp; Pipeline Operations
                </h2>
                <p className="text-xs text-[#64748B] mt-0.5">
                  Batch feature extraction, mathematical diagnostics, detector training, portable ZIP
                  research backups, and offline verification checks.
                </p>
              </section>

              <ResearchLabPanel
                datasetsList={datasetsList}
                embeddingModels={modelsSnapshot?.embedding_models || []}
                defaultEmbeddingModel={modelsSnapshot?.default_embedding_model || 'gemini-embedding-2'}
                apiFetchJson={apiFetchJson}
                apiDownloadFile={apiDownloadFile}
                onModelsUpdated={() => {
                  refreshTrainedModels();
                  refreshResearchSummary();
                  refreshOfflineSamples();
                }}
              />

              <section className="cs-card p-5 space-y-3">
                <details>
                  <summary className="text-xs font-medium text-[#244E7A] cursor-pointer select-none">
                    Verification Test Suites Checklist
                  </summary>
                  <div className="mt-4 grid grid-cols-1 md:grid-cols-2 gap-2.5 text-xs">
                    {TEST_SUITE_CHECKLIST.map((suite) => (
                      <div
                        key={suite.name}
                        className="p-3 bg-[#F4F6F9] border border-[#DCE2E8] rounded flex items-center justify-between gap-2"
                      >
                        <span className="text-[#162638]">{suite.name}</span>
                        <span className="text-[#328467] font-medium tabular-nums shrink-0">
                          {suite.count}
                        </span>
                      </div>
                    ))}
                  </div>
                </details>
              </section>
            </div>
          )}
        </main>
      </div>

      {/* MODAL 1: Import Custom Dataset */}
      {isImportModalOpen && (
        <div className="fixed inset-0 z-50 bg-black/45 flex items-center justify-center p-3 sm:p-4 overflow-y-auto">
          <div className="bg-[#FFFFFF] border border-[#DCE2E8] rounded-md max-w-2xl w-full p-4 sm:p-6 space-y-4 my-4 max-h-[90vh] overflow-y-auto">
            <div className="flex items-center justify-between pb-3 border-b border-[#DCE2E8]">
              <h3 className="text-base font-semibold text-[#162638]">Import Benchmark Dataset</h3>
              <button
                type="button"
                onClick={() => setIsImportModalOpen(false)}
                className="text-[#64748B] hover:text-[#162638] p-1 cursor-pointer"
                aria-label="Close modal"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {importError && (
              <div className="p-3 rounded bg-[#FEF2F2] border border-[#FECACA] text-[#991B1B] text-xs">
                {importError}
              </div>
            )}

            <div className="space-y-4 text-xs">
              <div>
                <label className="text-[#162638] font-medium block mb-1">Dataset Name</label>
                <input
                  type="text"
                  placeholder="e.g. BioMed_Factuality_Benchmark"
                  value={importName}
                  onChange={(e) => setImportName(e.target.value)}
                  className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-3 py-2 text-[#162638] focus:outline-none focus:border-[#244E7A]"
                />
              </div>

              <div>
                <label className="text-[#162638] font-medium block mb-1">Ingestion Adapter</label>
                <select
                  value={importAdapter}
                  onChange={(e) => setImportAdapter(e.target.value as any)}
                  className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-3 py-2 text-[#162638] focus:outline-none focus:border-[#244E7A]"
                >
                  <option value="halueval">
                    HaluEval Adapter (user_query, chatgpt_response, hallucination)
                  </option>
                  <option value="ragtruth">
                    RAGTruth Adapter (source_id, response, labels with spans)
                  </option>
                  <option value="custom">Custom Column Mapping</option>
                </select>
              </div>

              {importAdapter === 'custom' && (
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 p-3 rounded bg-[#F4F6F9] border border-[#DCE2E8]">
                  <div>
                    <label className="text-[11px] text-[#64748B] block mb-1">
                      Response Text Column
                    </label>
                    <input
                      type="text"
                      value={customResponseCol}
                      onChange={(e) => setCustomResponseCol(e.target.value)}
                      className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2 py-1 text-[#162638]"
                    />
                  </div>
                  <div>
                    <label className="text-[11px] text-[#64748B] block mb-1">Group ID Column</label>
                    <input
                      type="text"
                      value={customGroupCol}
                      onChange={(e) => setCustomGroupCol(e.target.value)}
                      className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2 py-1 text-[#162638]"
                    />
                  </div>
                  <div>
                    <label className="text-[11px] text-[#64748B] block mb-1">
                      Hallucination Column
                    </label>
                    <input
                      type="text"
                      value={customLabelCol}
                      onChange={(e) => setCustomLabelCol(e.target.value)}
                      className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-2 py-1 text-[#162638]"
                    />
                  </div>
                </div>
              )}

              <div>
                <div className="flex items-center justify-between mb-1">
                  <label className="text-[#162638] font-medium">
                    Raw Content (JSON, JSONL, or CSV)
                  </label>
                  <div className="flex space-x-2 text-[11px]">
                    <button
                      type="button"
                      onClick={() =>
                        setImportRawText(
                          JSON.stringify(
                            [
                              {
                                id: 'sample_01',
                                question: 'What is photosynthesis?',
                                response: 'Photosynthesis converts sunlight into chemical energy.',
                                hallucinated: 'no',
                              },
                              {
                                id: 'sample_02',
                                question: 'What is photosynthesis?',
                                response: 'Photosynthesis uses nuclear fusion to make gold.',
                                hallucinated: 'yes',
                              },
                            ],
                            null,
                            2
                          )
                        )
                      }
                      className="text-[#244E7A] underline cursor-pointer"
                    >
                      Insert Example JSON
                    </button>
                    <span className="text-[#64748B]">|</span>
                    <button
                      type="button"
                      onClick={() =>
                        setImportRawText(
                          'id,question,response,hallucinated\ns_1,"What is DNA?","DNA encodes genetic instructions.","0"\ns_2,"What is DNA?","DNA was made of steel in 1910.","1"'
                        )
                      }
                      className="text-[#244E7A] underline cursor-pointer"
                    >
                      Insert Example CSV
                    </button>
                  </div>
                </div>
                <textarea
                  rows={8}
                  placeholder="Paste raw dataset content here..."
                  value={importRawText}
                  onChange={(e) => setImportRawText(e.target.value)}
                  className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded p-3 font-mono text-xs text-[#162638] focus:outline-none focus:border-[#244E7A]"
                />
              </div>

              {importAdapter === 'ragtruth' && (
                <div>
                  <label className="text-[#162638] font-medium block mb-1">
                    Optional RAGTruth source_info.jsonl
                  </label>
                  <textarea
                    rows={4}
                    placeholder="Optional: paste source_info.jsonl lines matching source_id..."
                    value={importSourceInfoText}
                    onChange={(e) => setImportSourceInfoText(e.target.value)}
                    className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded p-3 font-mono text-xs text-[#162638] focus:outline-none focus:border-[#244E7A]"
                  />
                </div>
              )}
            </div>

            <div className="flex items-center justify-end space-x-3 pt-3 border-t border-[#DCE2E8]">
              <button
                type="button"
                onClick={() => setIsImportModalOpen(false)}
                className="cs-btn-secondary px-4 py-2 text-xs cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleImportDataset}
                disabled={isImporting}
                className="cs-btn-primary px-4 py-2 text-xs cursor-pointer"
              >
                {isImporting ? 'Ingesting...' : 'Validate & Ingest Dataset'}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* MODAL 2: Sample Schema & Spans Inspector */}
      {inspectingSample && (
        <div className="fixed inset-0 z-50 bg-black/45 flex items-center justify-center p-3 sm:p-4 overflow-y-auto">
          <div className="bg-[#FFFFFF] border border-[#DCE2E8] rounded-md max-w-2xl w-full p-4 sm:p-6 space-y-4 my-4 max-h-[90vh] overflow-y-auto">
            <div className="flex items-center justify-between pb-3 border-b border-[#DCE2E8]">
              <h3 className="text-base font-semibold text-[#162638]">
                Record Details: {inspectingSample.sample_id}
              </h3>
              <button
                type="button"
                onClick={() => setInspectingSample(null)}
                className="text-[#64748B] hover:text-[#162638] p-1 cursor-pointer"
                aria-label="Close modal"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="space-y-4 text-xs">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 tabular-nums">
                <div className="bg-[#F4F6F9] p-2.5 rounded border border-[#DCE2E8]">
                  <span className="text-[11px] text-[#64748B] block">Reference Label</span>
                  <span
                    className={`font-medium ${
                      inspectingSample.hallucinated === 1
                        ? 'text-[#B91C1C]'
                        : inspectingSample.hallucinated === 0
                        ? 'text-[#328467]'
                        : 'text-[#64748B]'
                    }`}
                  >
                    {inspectingSample.hallucinated === 1
                      ? 'Hallucinated (H = 1)'
                      : inspectingSample.hallucinated === 0
                      ? 'Faithful (H = 0)'
                      : 'Excluded (H = null)'}
                  </span>
                </div>
                <div className="bg-[#F4F6F9] p-2.5 rounded border border-[#DCE2E8]">
                  <span className="text-[11px] text-[#64748B] block">Group ID</span>
                  <span className="text-[#162638] truncate block font-mono">
                    {inspectingSample.group_id}
                  </span>
                </div>
                <div className="bg-[#F4F6F9] p-2.5 rounded border border-[#DCE2E8]">
                  <span className="text-[11px] text-[#64748B] block">Source Model</span>
                  <span className="text-[#162638]">
                    {inspectingSample.source_model || 'Unspecified'}
                  </span>
                </div>
                <div className="bg-[#F4F6F9] p-2.5 rounded border border-[#DCE2E8]">
                  <span className="text-[11px] text-[#64748B] block">Domain</span>
                  <span className="text-[#162638]">{inspectingSample.domain || 'Unspecified'}</span>
                </div>
              </div>

              <div>
                <label className="text-[#162638] font-medium block mb-1">Response Text</label>
                <div className="p-3 rounded bg-[#F4F6F9] border border-[#DCE2E8] text-xs text-[#162638] leading-relaxed max-h-48 overflow-y-auto">
                  {inspectingSample.response_text}
                </div>
              </div>

              {inspectingSample.hallucination_spans &&
                inspectingSample.hallucination_spans.length > 0 && (
                  <div>
                    <label className="text-[#991B1B] font-medium block mb-1">
                      Annotated Hallucination Spans ({inspectingSample.hallucination_spans.length})
                    </label>
                    <div className="space-y-1.5 p-3 rounded bg-[#FEF2F2] border border-[#FECACA] text-xs">
                      {inspectingSample.hallucination_spans.map((sp, idx) => (
                        <div
                          key={idx}
                          className="flex items-center justify-between p-1.5 rounded bg-[#FFFFFF] border border-[#FECACA]"
                        >
                          <div>
                            <span className="text-[#991B1B] font-medium">"{sp.text}"</span>
                            <span className="text-[#64748B] text-[11px] ml-2 tabular-nums">
                              [{sp.start_char}&ndash;{sp.end_char}]
                            </span>
                          </div>
                          <span className="text-[#64748B] uppercase text-[10px]">
                            {sp.label_type}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

              <div className="p-3 rounded bg-[#F4F6F9] border border-[#DCE2E8] space-y-1 text-[11px] text-[#64748B]">
                <div>
                  <strong className="text-[#162638]">Label Source:</strong>{' '}
                  {inspectingSample.label_source}
                </div>
                <div>
                  <strong className="text-[#162638]">Label Definition:</strong>{' '}
                  {inspectingSample.label_definition}
                </div>
              </div>
            </div>

            <div className="flex items-center justify-between pt-3 border-t border-[#DCE2E8]">
              <button
                type="button"
                onClick={() => setInspectingSample(null)}
                className="cs-btn-secondary px-4 py-2 text-xs cursor-pointer"
              >
                Close
              </button>
              <button
                type="button"
                onClick={() => {
                  const s = inspectingSample;
                  setInspectingSample(null);
                  handleAnalyzeSample(s);
                }}
                className="cs-btn-primary px-4 py-2 text-xs cursor-pointer"
              >
                Analyse in detector
              </button>
            </div>
          </div>
        </div>
      )}

      {/* MODAL 3: Fetch Official Benchmark Subset */}
      {isOfficialModalOpen && (
        <div className="fixed inset-0 z-50 bg-black/45 flex items-center justify-center p-3 sm:p-4 overflow-y-auto">
          <div className="bg-[#FFFFFF] border border-[#DCE2E8] rounded-md max-w-2xl w-full p-4 sm:p-6 space-y-4 my-4 max-h-[90vh] overflow-y-auto">
            <div className="flex items-center justify-between pb-3 border-b border-[#DCE2E8]">
              <h3 className="text-base font-semibold text-[#162638]">
                Import Official Benchmark Subset
              </h3>
              <button
                type="button"
                onClick={() => setIsOfficialModalOpen(false)}
                className="text-[#64748B] hover:text-[#162638] p-1 cursor-pointer"
                aria-label="Close modal"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {officialFetchError && (
              <div className="p-3 rounded bg-[#FEF2F2] border border-[#FECACA] text-[#991B1B] text-xs">
                {officialFetchError}
              </div>
            )}

            <div className="space-y-4 text-xs">
              <div>
                <label className="text-[#162638] font-medium block mb-1">
                  Official Benchmark Source
                </label>
                <select
                  value={selectedBenchmarkId}
                  onChange={(e) => {
                    setSelectedBenchmarkId(e.target.value);
                    const found = benchmarkCatalog.find((b) => b.benchmark_id === e.target.value);
                    if (found) setOfficialSubsetLimit(found.default_subset_limit);
                  }}
                  className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-3 py-2 text-[#162638]"
                >
                  {benchmarkCatalog.map((b) => (
                    <option key={b.benchmark_id} value={b.benchmark_id}>
                      {b.display_name}
                    </option>
                  ))}
                </select>
              </div>

              {(() => {
                const activeItem = benchmarkCatalog.find(
                  (b) => b.benchmark_id === selectedBenchmarkId
                );
                if (!activeItem) return null;
                return (
                  <div className="p-3.5 rounded bg-[#F4F6F9] border border-[#DCE2E8] space-y-1.5 text-[11px] text-[#64748B]">
                    <div>
                      <strong className="text-[#162638]">Repository:</strong>{' '}
                      {activeItem.repository_url}
                    </div>
                    <div>
                      <strong className="text-[#162638]">Scale:</strong>{' '}
                      {activeItem.estimated_full_size_notes}
                    </div>
                    <div>
                      <strong className="text-[#162638]">Schema:</strong>{' '}
                      {activeItem.source_info.schema_notes}
                    </div>
                  </div>
                );
              })()}

              {(() => {
                const activeItem = benchmarkCatalog.find(
                  (b) => b.benchmark_id === selectedBenchmarkId
                );
                const maxLimit = activeItem?.max_subset_limit ?? 1000;
                return (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 tabular-nums">
                    <div>
                      <label className="text-[#162638] font-medium block mb-1">
                        Subset Size (4 &ndash; {maxLimit})
                      </label>
                      <input
                        type="number"
                        min={4}
                        max={maxLimit}
                        value={officialSubsetLimit}
                        onChange={(e) => setOfficialSubsetLimit(Number(e.target.value))}
                        className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-3 py-2 text-[#162638]"
                      />
                    </div>

                    <div>
                      <label className="text-[#162638] font-medium block mb-1">
                        Group Selection Strategy (Seed {officialSelectionSeed})
                      </label>
                      <select
                        value={officialSelectionMode}
                        onChange={(e) =>
                          setOfficialSelectionMode(e.target.value as SubsetSelectionProcedure)
                        }
                        className="w-full bg-[#FFFFFF] border border-[#DCE2E8] rounded px-3 py-2 text-[#162638]"
                      >
                        <option value="grouped_representative">
                          Representative (Natural prevalence)
                        </option>
                        <option value="grouped_balanced">Balanced (Stratified diversity)</option>
                        <option value="head_stream">Sequential stream prefix</option>
                      </select>
                    </div>
                  </div>
                );
              })()}
            </div>

            <div className="flex items-center justify-end space-x-3 pt-3 border-t border-[#DCE2E8]">
              <button
                type="button"
                onClick={() => setIsOfficialModalOpen(false)}
                className="cs-btn-secondary px-4 py-2 text-xs cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleImportOfficialSubset}
                disabled={isFetchingOfficial}
                className="cs-btn-primary px-4 py-2 text-xs inline-flex items-center gap-1.5 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                <span>
                  {isFetchingOfficial ? 'Downloading Subset...' : 'Download & Ingest Subset'}
                </span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
