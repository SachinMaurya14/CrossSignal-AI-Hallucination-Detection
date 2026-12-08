/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * CrossSignal REST API Route Handlers
 * Secure server-side routes mounted under /api with strict JSON 404 & error boundaries.
 */

import { NextFunction, Request, Response, Router } from 'express';
import {
  discoverAvailableGeminiModels,
  executeSinglePassGeneration,
  probeAllowlistedModelCapabilities,
  validateGenerateRequest,
} from './gemini.ts';
import {
  ALLOWED_EMBEDDING_MODEL_IDS,
  getEffectiveModelsSnapshot,
} from './models.config.ts';
import { extractSignalsFromResponse } from './signals/index.ts';
import {
  DEFAULT_RELATIONAL_LAMBDA,
  extractSampleFeatures,
  FeatureConfigurationId,
} from './features.ts';
import { ApiError, SignalExtractionRequest } from './types.ts';
import { MAX_RAW_TEXT_SIZE_BYTES } from './dataset/parsers.ts';
import { resolveServerGeminiApiKey } from './credentials.ts';

export const apiRouter = Router();

/**
 * GET /api/health
 * Returns service status and environment diagnostics without exposing secrets.
 */
apiRouter.get('/health', (_req: Request, res: Response) => {
  res.json({
    status: 'ok',
    service: 'CrossSignal Research Backend',
    timestamp: new Date().toISOString(),
    api_key_configured: Boolean(resolveServerGeminiApiKey()),
    node_version: process.version,
    dataset_upload_limit_bytes: MAX_RAW_TEXT_SIZE_BYTES,
  });
});

/**
 * GET /api/models
 * Returns the central allowlisted model configurations with live-observed capability states.
 */
apiRouter.get('/models', (_req: Request, res: Response) => {
  res.json(getEffectiveModelsSnapshot());
});

/**
 * GET /api/models/discover
 * Lists Gemini API models currently visible to the configured server API key (0 generation tokens).
 */
apiRouter.get('/models/discover', async (_req: Request, res: Response) => {
  try {
    const models = await discoverAvailableGeminiModels();
    res.status(200).json({
      total_discovered: models.length,
      generation_candidates: models.filter((m) => m.supports_generate_content),
      embedding_candidates: models.filter((m) => m.supports_embed_content),
    });
  } catch (err: unknown) {
    const errorObj = err as any;
    const statusCode = typeof errorObj?.statusCode === 'number' ? errorObj.statusCode : 500;
    res.status(statusCode).json({
      error: {
        code: errorObj?.code || 'MODEL_DISCOVERY_FAILED',
        message: errorObj?.message || 'Failed to list available Gemini models.',
      },
    });
  }
});

/**
 * POST /api/models/probe
 * Explicitly executes minimal capability probes on allowlisted generation models.
 * Never invoked automatically without caller intent.
 */
apiRouter.post('/models/probe', async (req: Request, res: Response) => {
  try {
    const modelIds = Array.isArray(req.body?.model_ids)
      ? req.body.model_ids.filter((x: unknown): x is string => typeof x === 'string')
      : undefined;
    const forceReprobeLogprobs = Boolean(
      req.body?.force_reprobe_logprobs ?? req.body?.forceReprobeLogprobs
    );
    const snapshot = await probeAllowlistedModelCapabilities({ modelIds, forceReprobeLogprobs });
    res.status(200).json(snapshot);
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: errorObj?.code || 'MODEL_PROBE_FAILED',
        message: errorObj?.message || 'Failed to probe model capabilities.',
      },
    });
  }
});

/**
 * POST /api/generate
 * Single-pass frozen LLM generation with complete audit trail and log-probability capture.
 */
apiRouter.post('/generate', async (req: Request, res: Response) => {
  const validation = validateGenerateRequest(req.body);
  if (!validation.valid || !validation.data) {
    const errorResponse: ApiError = {
      error: {
        code: validation.code || 'INVALID_REQUEST',
        message: validation.error || 'Invalid generation request.',
      },
    };
    res.status(400).json(errorResponse);
    return;
  }

  try {
    const result = await executeSinglePassGeneration(validation.data);
    res.status(200).json(result);
  } catch (err: unknown) {
    const errorObj = err as any;
    const statusCode =
      typeof errorObj?.statusCode === 'number'
        ? errorObj.statusCode
        : errorObj?.code === 'LOGPROBS_REJECTED' || errorObj?.code === 'UNSUPPORTED_MODEL'
        ? 400
        : 500;
    const errorResponse: ApiError = {
      error: {
        code: errorObj?.code || 'GENERATION_FAILED',
        message: errorObj?.message || 'Gemini single-pass generation failed.',
        actionable_guidance: errorObj?.actionable_guidance,
      },
    };
    res.status(statusCode).json(errorResponse);
  }
});

/**
 * POST /api/signals
 * Signal extraction from an existing generated response text.
 * Strictly does not re-generate, rewrite, or resample the answer.
 */
apiRouter.post('/signals', async (req: Request, res: Response) => {
  const body = req.body as Partial<SignalExtractionRequest>;

  if (!body || typeof body !== 'object' || Array.isArray(body)) {
    const errorResponse: ApiError = {
      error: {
        code: 'INVALID_REQUEST_BODY',
        message: 'Request body must be a JSON object.',
      },
    };
    res.status(400).json(errorResponse);
    return;
  }

  if (typeof body.response_text !== 'string') {
    const errorResponse: ApiError = {
      error: {
        code: 'MISSING_RESPONSE_TEXT',
        message: 'Field "response_text" is required and must be a string.',
      },
    };
    res.status(400).json(errorResponse);
    return;
  }

  const embeddingModel = body.options?.embedding_model;
  if (
    embeddingModel !== undefined &&
    (typeof embeddingModel !== 'string' || !ALLOWED_EMBEDDING_MODEL_IDS.has(embeddingModel.trim()))
  ) {
    res.status(400).json({
      error: {
        code: 'UNSUPPORTED_EMBEDDING_MODEL',
        message: `Embedding model "${String(embeddingModel)}" is not in the server-side allowlist (${Array.from(ALLOWED_EMBEDDING_MODEL_IDS).join(', ')}).`,
      },
    });
    return;
  }

  const sampleId =
    typeof body.sample_id === 'string' && body.sample_id.trim().length > 0
      ? body.sample_id.trim()
      : `sample_${Date.now()}`;

  try {
    const extractionResult = await extractSignalsFromResponse(
      {
        sample_id: sampleId,
        response_text: body.response_text,
        origin_type: body.origin_type,
        generation_metadata: body.generation_metadata,
        options: body.options,
      },
      { throwOnSemanticError: true }
    );

    res.status(200).json(extractionResult);
  } catch (err: unknown) {
    const errorObj = err as any;
    const statusCode = typeof errorObj?.statusCode === 'number' ? errorObj.statusCode : 500;
    const errorResponse: ApiError = {
      error: {
        code: errorObj?.code || 'SIGNAL_EXTRACTION_FAILED',
        message: errorObj?.message || 'Failed to extract signals from response.',
        actionable_guidance: errorObj?.actionable_guidance,
      },
    };
    res.status(statusCode).json(errorResponse);
  }
});

/**
 * POST /api/features
 * Computes marginal summaries (B) and relational features (R) from unit signals.
 * Forwards `preferred_config` and `lambda` cleanly with validation.
 */
apiRouter.post('/features', (req: Request, res: Response) => {
  const { sample_id, units, preferred_config, lambda, options } = req.body || {};
  if (!Array.isArray(units)) {
    const errorResponse: ApiError = {
      error: {
        code: 'INVALID_UNITS',
        message: 'Field "units" must be an array of UnitSignals.',
      },
    };
    res.status(400).json(errorResponse);
    return;
  }

  const rawPreferred = preferred_config ?? options?.preferred_config;
  if (rawPreferred !== undefined && rawPreferred !== 'sct' && rawPreferred !== 'st') {
    res.status(400).json({
      error: {
        code: 'INVALID_FEATURE_CONFIG',
        message: `preferred_config must be "sct" or "st", received "${String(rawPreferred)}".`,
      },
    });
    return;
  }

  const rawLambda = lambda ?? options?.lambda;
  if (rawLambda !== undefined && (typeof rawLambda !== 'number' || !Number.isFinite(rawLambda) || rawLambda < 0)) {
    res.status(400).json({
      error: {
        code: 'INVALID_LAMBDA',
        message: 'Field "lambda" must be a finite non-negative number.',
      },
    });
    return;
  }

  try {
    const features = extractSampleFeatures(sample_id || `sample_${Date.now()}`, units, {
      preferred_config: rawPreferred as FeatureConfigurationId | undefined,
      lambda: rawLambda ?? DEFAULT_RELATIONAL_LAMBDA,
    });
    res.status(200).json(features);
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: errorObj?.code || 'FEATURE_EXTRACTION_FAILED',
        message: errorObj?.message || 'Failed to extract sample features B and R.',
      },
    });
  }
});

// ==========================================
// Phase 5: Dataset Engineering & Benchmark Routes
// ==========================================

apiRouter.get('/datasets', async (_req: Request, res: Response) => {
  try {
    const { listDatasets } = await import('./dataset/manager.ts');
    const datasets = listDatasets();
    res.status(200).json({ datasets });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: 'DATASET_LIST_FAILED',
        message: errorObj?.message || 'Failed to list datasets.',
      },
    });
  }
});

apiRouter.get('/datasets/benchmarks/catalog', async (_req: Request, res: Response) => {
  try {
    const { OFFICIAL_BENCHMARK_CATALOG } = await import('./dataset/benchmarks.ts');
    res.status(200).json({ benchmarks: OFFICIAL_BENCHMARK_CATALOG });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: 'BENCHMARK_CATALOG_FAILED',
        message: errorObj?.message || 'Failed to load benchmark catalog.',
      },
    });
  }
});

apiRouter.post('/datasets/import-official-subset', async (req: Request, res: Response) => {
  try {
    const { fetchOfficialBenchmarkSubset } = await import('./dataset/benchmarks.ts');
    const {
      benchmark_id,
      subset_limit,
      dataset_name,
      selection_mode,
      selection_seed,
      exclude_dataset_ids,
      max_pool_lines,
    } = req.body || {};
    if (!benchmark_id || typeof benchmark_id !== 'string') {
      res.status(400).json({
        error: {
          code: 'INVALID_BENCHMARK_ID',
          message: 'Field "benchmark_id" is required.',
        },
      });
      return;
    }

    const validModes = ['head_stream', 'grouped_representative', 'grouped_balanced'];
    if (selection_mode !== undefined && !validModes.includes(selection_mode)) {
      res.status(400).json({
        error: {
          code: 'INVALID_SELECTION_MODE',
          message: `selection_mode must be one of: ${validModes.join(', ')}`,
        },
      });
      return;
    }

    const result = await fetchOfficialBenchmarkSubset({
      benchmark_id: benchmark_id as any,
      subset_limit: typeof subset_limit === 'number' ? subset_limit : undefined,
      dataset_name: typeof dataset_name === 'string' ? dataset_name : undefined,
      selection_mode: selection_mode as any,
      selection_seed: typeof selection_seed === 'number' ? selection_seed : undefined,
      exclude_dataset_ids: Array.isArray(exclude_dataset_ids)
        ? exclude_dataset_ids.filter((x: unknown): x is string => typeof x === 'string')
        : undefined,
      max_pool_lines: typeof max_pool_lines === 'number' ? max_pool_lines : undefined,
    });

    res.status(201).json({
      manifest: result.manifest,
      record_count: result.records.length,
      bytes_fetched: result.bytes_fetched,
      source_info_matched_count: result.source_info_matched_count,
      catalog_item: result.catalog_item,
      sample_preview: result.records.slice(0, 5),
    });
  } catch (err: unknown) {
    const errorObj = err as any;
    const isUnknown = /Unknown official benchmark|SSRF Guard/i.test(errorObj?.message || '');
    res.status(isUnknown ? 400 : 502).json({
      error: {
        code: isUnknown ? 'INVALID_OFFICIAL_BENCHMARK' : 'OFFICIAL_BENCHMARK_FETCH_FAILED',
        message: errorObj?.message || 'Failed to fetch official benchmark subset.',
      },
    });
  }
});

apiRouter.post('/datasets/import', async (req: Request, res: Response) => {
  try {
    const { importDatasetFromRawText } = await import('./dataset/manager.ts');
    const {
      dataset_name,
      raw_text,
      source_info_raw_text,
      filename_hint,
      adapter_type,
      custom_mapping,
      dataset_version,
    } = req.body || {};

    if (!dataset_name || typeof dataset_name !== 'string' || !dataset_name.trim()) {
      res.status(400).json({
        error: {
          code: 'INVALID_DATASET_NAME',
          message: 'Field "dataset_name" is required.',
        },
      });
      return;
    }

    if (!raw_text || typeof raw_text !== 'string' || !raw_text.trim()) {
      res.status(400).json({
        error: {
          code: 'INVALID_RAW_TEXT',
          message: 'Field "raw_text" is required.',
        },
      });
      return;
    }

    const validAdapters = ['halueval', 'ragtruth', 'custom'];
    if (!validAdapters.includes(adapter_type)) {
      res.status(400).json({
        error: {
          code: 'INVALID_ADAPTER',
          message: `adapter_type must be one of: ${validAdapters.join(', ')}`,
        },
      });
      return;
    }

    const result = importDatasetFromRawText({
      dataset_name: dataset_name.trim(),
      raw_text,
      source_info_raw_text: typeof source_info_raw_text === 'string' ? source_info_raw_text : undefined,
      filename_hint,
      adapter_type,
      custom_mapping,
      dataset_version: typeof dataset_version === 'string' ? dataset_version : undefined,
    });

    res.status(201).json({
      manifest: result.manifest,
      record_count: result.records.length,
      sample_preview: result.records.slice(0, 5),
    });
  } catch (err: unknown) {
    const errorObj = err as any;
    const isSizeErr = /exceeds the maximum allowed size/i.test(errorObj?.message || '');
    res.status(isSizeErr ? 413 : 400).json({
      error: {
        code: isSizeErr ? 'PAYLOAD_TOO_LARGE' : 'DATASET_IMPORT_FAILED',
        message: errorObj?.message || 'Failed to import dataset.',
      },
    });
  }
});

apiRouter.get('/datasets/:id', async (req: Request, res: Response) => {
  try {
    const { getDataset } = await import('./dataset/manager.ts');
    const item = getDataset(req.params.id);
    if (!item) {
      res.status(404).json({
        error: {
          code: 'DATASET_NOT_FOUND',
          message: `Dataset "${req.params.id}" was not found.`,
        },
      });
      return;
    }

    const limit = Math.min(Math.max(parseInt(req.query.limit as string, 10) || 50, 1), 200);
    const offset = Math.max(parseInt(req.query.offset as string, 10) || 0, 0);
    const labelFilter = req.query.label as string;

    let filteredRecords = item.records;
    if (labelFilter === '1') {
      filteredRecords = item.records.filter((r) => r.hallucinated === 1);
    } else if (labelFilter === '0') {
      filteredRecords = item.records.filter((r) => r.hallucinated === 0);
    } else if (labelFilter === 'null') {
      filteredRecords = item.records.filter((r) => r.hallucinated === null);
    }

    const pagedSamples = filteredRecords.slice(offset, offset + limit);

    res.status(200).json({
      manifest: item.manifest,
      split_plan: item.splitPlan || null,
      total_filtered_records: filteredRecords.length,
      offset,
      limit,
      samples: pagedSamples,
    });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: 'DATASET_FETCH_FAILED',
        message: errorObj?.message || 'Failed to fetch dataset.',
      },
    });
  }
});

apiRouter.get('/datasets/:id/profile', async (req: Request, res: Response) => {
  try {
    const { getDataset } = await import('./dataset/manager.ts');
    const { validateAndProfileDataset } = await import('./dataset/validator.ts');
    const item = getDataset(req.params.id);
    if (!item) {
      res.status(404).json({
        error: {
          code: 'DATASET_NOT_FOUND',
          message: `Dataset "${req.params.id}" was not found.`,
        },
      });
      return;
    }
    const profile = validateAndProfileDataset(item.records, item.manifest);
    res.status(200).json({ profile });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: 'DATASET_PROFILE_FAILED',
        message: errorObj?.message || 'Failed to profile dataset.',
      },
    });
  }
});

apiRouter.post('/datasets/:id/split', async (req: Request, res: Response) => {
  try {
    const { planDatasetSplit } = await import('./dataset/manager.ts');
    const random_seed = typeof req.body?.random_seed === 'number' ? req.body.random_seed : 42;
    const ratios = req.body?.ratios;
    const respect_source_splits = Boolean(req.body?.respect_source_splits);
    const exclude_from_test_dataset_ids = Array.isArray(req.body?.exclude_from_test_dataset_ids)
      ? req.body.exclude_from_test_dataset_ids.filter((x: unknown): x is string => typeof x === 'string')
      : undefined;
    const lock_test_partition = req.body?.lock_test_partition !== undefined
      ? Boolean(req.body.lock_test_partition)
      : undefined;

    const splitPlan = planDatasetSplit({
      dataset_id: req.params.id,
      random_seed,
      ratios,
      respect_source_splits,
      exclude_from_test_dataset_ids,
      lock_test_partition,
    });

    res.status(200).json({ split_plan: splitPlan });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(400).json({
      error: {
        code: 'SPLIT_PLANNING_FAILED',
        message: errorObj?.message || 'Failed to plan dataset split.',
      },
    });
  }
});

apiRouter.get('/datasets/:id/export', async (req: Request, res: Response) => {
  try {
    const { exportDataset } = await import('./dataset/manager.ts');
    const format = req.query.format === 'csv' ? 'csv' : 'jsonl';
    const content = exportDataset(req.params.id, format);

    res.setHeader('Content-Type', format === 'csv' ? 'text/csv' : 'application/x-ndjson');
    res.setHeader('Content-Disposition', `attachment; filename="${req.params.id}.${format}"`);
    res.status(200).send(content);
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(404).json({
      error: {
        code: 'EXPORT_FAILED',
        message: errorObj?.message || 'Failed to export dataset.',
      },
    });
  }
});

apiRouter.get('/datasets/:id/manifest', async (req: Request, res: Response) => {
  try {
    const { generateReproducibilityManifest } = await import('./dataset/manager.ts');
    const manifest = generateReproducibilityManifest(req.params.id);
    const isDownload = req.query.download === 'true';

    if (isDownload) {
      res.setHeader('Content-Type', 'application/json');
      res.setHeader('Content-Disposition', `attachment; filename="reproducibility_manifest_${req.params.id}.json"`);
    }

    res.status(200).json(manifest);
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(404).json({
      error: {
        code: 'MANIFEST_NOT_FOUND',
        message: errorObj?.message || 'Failed to generate reproducibility manifest.',
      },
    });
  }
});

// ==========================================
// Phase 6.1: Batch Feature Extraction & Research Store Routes
// ==========================================

apiRouter.get('/research/jobs', async (_req: Request, res: Response) => {
  try {
    const { listBatchJobs } = await import('./research/jobRunner.ts');
    res.status(200).json({ jobs: listBatchJobs() });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: 'JOB_LIST_FAILED',
        message: errorObj?.message || 'Failed to list research extraction jobs.',
      },
    });
  }
});

apiRouter.post('/research/jobs', async (req: Request, res: Response) => {
  try {
    const { startBatchExtractionJob } = await import('./research/jobRunner.ts');
    const body = req.body || {};

    if (!body.dataset_id || typeof body.dataset_id !== 'string') {
      res.status(400).json({
        error: {
          code: 'MISSING_DATASET_ID',
          message: 'Field "dataset_id" is required.',
        },
      });
      return;
    }

    if (
      body.feature_config_id !== undefined &&
      body.feature_config_id !== 'st' &&
      body.feature_config_id !== 'sct'
    ) {
      res.status(400).json({
        error: {
          code: 'INVALID_FEATURE_CONFIG',
          message: 'Field "feature_config_id" must be "st" or "sct".',
        },
      });
      return;
    }

    const result = await startBatchExtractionJob({
      dataset_id: body.dataset_id,
      feature_config_id: body.feature_config_id,
      embedding_model: body.embedding_model,
      lambda: typeof body.lambda === 'number' ? body.lambda : undefined,
      pilot_limit: typeof body.pilot_limit === 'number' ? body.pilot_limit : null,
      pilot_seed: typeof body.pilot_seed === 'number' ? body.pilot_seed : undefined,
      include_unlabeled: Boolean(body.include_unlabeled),
      allow_demo_dataset: Boolean(body.allow_demo_dataset),
      force_reprocess: Boolean(body.force_reprocess),
      concurrency: typeof body.concurrency === 'number' ? body.concurrency : undefined,
      request_delay_ms: typeof body.request_delay_ms === 'number' ? body.request_delay_ms : undefined,
      max_retries: typeof body.max_retries === 'number' ? body.max_retries : undefined,
    });

    res.status(result.reused_existing_job ? 200 : 202).json(result);
  } catch (err: unknown) {
    const errorObj = err as any;
    const statusCode = typeof errorObj?.statusCode === 'number' ? errorObj.statusCode : 400;
    res.status(statusCode).json({
      error: {
        code: errorObj?.code || 'JOB_START_FAILED',
        message: errorObj?.message || 'Failed to start batch feature extraction job.',
      },
    });
  }
});

apiRouter.get('/research/jobs/:id', async (req: Request, res: Response) => {
  try {
    const { getBatchJob } = await import('./research/jobRunner.ts');
    const found = getBatchJob(req.params.id);
    if (!found) {
      res.status(404).json({
        error: {
          code: 'JOB_NOT_FOUND',
          message: `Research job "${req.params.id}" was not found.`,
        },
      });
      return;
    }
    res.status(200).json(found);
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: 'JOB_FETCH_FAILED',
        message: errorObj?.message || 'Failed to inspect batch job.',
      },
    });
  }
});

apiRouter.post('/research/jobs/:id/pause', async (req: Request, res: Response) => {
  try {
    const { pauseBatchJob } = await import('./research/jobRunner.ts');
    const job = pauseBatchJob(req.params.id);
    res.status(200).json({ job });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(404).json({
      error: {
        code: 'JOB_PAUSE_FAILED',
        message: errorObj?.message || 'Failed to pause batch job.',
      },
    });
  }
});

apiRouter.post('/research/jobs/:id/resume', async (req: Request, res: Response) => {
  try {
    const { resumeBatchJob } = await import('./research/jobRunner.ts');
    const body = req.body || {};
    const job = await resumeBatchJob(req.params.id, {
      retry_failed_only: Boolean(body.retry_failed_only),
      include_recovery_required:
        body.include_recovery_required !== undefined ? Boolean(body.include_recovery_required) : undefined,
      concurrency: typeof body.concurrency === 'number' ? body.concurrency : undefined,
      request_delay_ms: typeof body.request_delay_ms === 'number' ? body.request_delay_ms : undefined,
      max_retries: typeof body.max_retries === 'number' ? body.max_retries : undefined,
      max_retry_wait_ms: typeof body.max_retry_wait_ms === 'number' ? body.max_retry_wait_ms : undefined,
    });
    res.status(200).json({ job });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(400).json({
      error: {
        code: 'JOB_RESUME_FAILED',
        message: errorObj?.message || 'Failed to resume batch job.',
      },
    });
  }
});

apiRouter.post('/research/jobs/:id/cancel', async (req: Request, res: Response) => {
  try {
    const { cancelBatchJob } = await import('./research/jobRunner.ts');
    const job = cancelBatchJob(req.params.id);
    res.status(200).json({ job });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(404).json({
      error: {
        code: 'JOB_CANCEL_FAILED',
        message: errorObj?.message || 'Failed to cancel batch job.',
      },
    });
  }
});

apiRouter.post('/research/jobs/:id/retry-failed', async (req: Request, res: Response) => {
  try {
    const { resumeBatchJob } = await import('./research/jobRunner.ts');
    const job = await resumeBatchJob(req.params.id, { retry_failed_only: true });
    res.status(200).json({ job });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(400).json({
      error: {
        code: 'JOB_RETRY_FAILED',
        message: errorObj?.message || 'Failed to retry failed job samples.',
      },
    });
  }
});

apiRouter.post('/research/jobs/:id/recover', async (req: Request, res: Response) => {
  try {
    const { recoverJobArtifactsFromCache } = await import('./research/jobRunner.ts');
    const recovery = recoverJobArtifactsFromCache(req.params.id);
    res.status(200).json({ recovery });
  } catch (err: unknown) {
    const errorObj = err as any;
    const statusCode = typeof errorObj?.statusCode === 'number' ? errorObj.statusCode : 400;
    res.status(statusCode).json({
      error: {
        code: errorObj?.code || 'JOB_RECOVERY_FAILED',
        message: errorObj?.message || 'Failed to recover missing job artifacts from cache.',
      },
    });
  }
});

apiRouter.post('/research/jobs/:id/recover-dev', async (req: Request, res: Response) => {
  try {
    const { recoverJobDevCohortWithBatchedEmbeddings } = await import('./research/jobRunner.ts');
    const batchSize = typeof req.body?.batch_size === 'number' ? req.body.batch_size : 80;
    const recovery = await recoverJobDevCohortWithBatchedEmbeddings(req.params.id, { batchSize });
    res.status(200).json({ recovery });
  } catch (err: unknown) {
    const errorObj = err as any;
    const statusCode = typeof errorObj?.statusCode === 'number' ? errorObj.statusCode : 400;
    res.status(statusCode).json({
      error: {
        code: errorObj?.code || 'DEV_RECOVERY_FAILED',
        message: errorObj?.message || 'Failed to recover dev cohort artifacts.',
      },
    });
  }
});

apiRouter.get('/research/jobs/:id/report', async (req: Request, res: Response) => {
  try {
    const { getBatchJob, getJobReadinessReport } = await import('./research/jobRunner.ts');
    const found = getBatchJob(req.params.id);
    if (!found) {
      res.status(404).json({
        error: {
          code: 'JOB_NOT_FOUND',
          message: `Research job "${req.params.id}" was not found.`,
        },
      });
      return;
    }
    const report = getJobReadinessReport(req.params.id);
    res.status(200).json({ job: found.job, readiness: report });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: 'JOB_REPORT_FAILED',
        message: errorObj?.message || 'Failed to compute training readiness report.',
      },
    });
  }
});

apiRouter.get('/research/jobs/:id/features', async (req: Request, res: Response) => {
  try {
    const { getBatchJob } = await import('./research/jobRunner.ts');
    const { loadJobFeatureRecords, loadPersistedFeatureRecord } = await import('./research/featureStore.ts');
    const found = getBatchJob(req.params.id);
    if (!found) {
      res.status(404).json({
        error: {
          code: 'JOB_NOT_FOUND',
          message: `Research job "${req.params.id}" was not found.`,
        },
      });
      return;
    }

    const sampleIdQuery = req.query.sample_id as string | undefined;
    if (sampleIdQuery) {
      const rec = loadPersistedFeatureRecord(req.params.id, sampleIdQuery);
      if (!rec) {
        res.status(404).json({
          error: {
            code: 'FEATURE_RECORD_NOT_FOUND',
            message: `Feature record "${sampleIdQuery}" was not found in job "${req.params.id}".`,
          },
        });
        return;
      }
      res.status(200).json({ record: rec });
      return;
    }

    let records = loadJobFeatureRecords(req.params.id);
    if (req.query.eligible_only === 'true') {
      records = records.filter((r) => r.eligibility.active_config_eligible);
    }
    const splitFilter = req.query.split as string | undefined;
    if (splitFilter && ['train', 'validation', 'test', 'unassigned'].includes(splitFilter)) {
      records = records.filter((r) => r.split_assignment === splitFilter);
    }
    const labelFilter = req.query.label as string | undefined;
    if (labelFilter === '1') records = records.filter((r) => r.target_label === 1);
    else if (labelFilter === '0') records = records.filter((r) => r.target_label === 0);

    const limit = Math.min(Math.max(parseInt(req.query.limit as string, 10) || 50, 1), 200);
    const offset = Math.max(parseInt(req.query.offset as string, 10) || 0, 0);

    res.status(200).json({
      total_filtered: records.length,
      offset,
      limit,
      records: records.slice(offset, offset + limit),
    });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: 'FEATURES_QUERY_FAILED',
        message: errorObj?.message || 'Failed to query persisted research features.',
      },
    });
  }
});

apiRouter.get('/research/relational-versions', async (_req: Request, res: Response) => {
  try {
    const { RELATIONAL_VERSION_REGISTRY } = await import('./research/relationalMath.ts');
    res.status(200).json({
      versions: Object.values(RELATIONAL_VERSION_REGISTRY),
    });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: 'RELATIONAL_VERSIONS_FAILED',
        message: errorObj?.message || 'Failed to load relational version registry.',
      },
    });
  }
});

apiRouter.get('/research/jobs/:id/diagnostics', async (req: Request, res: Response) => {
  try {
    const { getBatchJob } = await import('./research/jobRunner.ts');
    const { loadJobFeatureRecords } = await import('./research/featureStore.ts');
    const { computeFeatureDiagnostics } = await import('./research/diagnostics.ts');
    const { isValidRelationalVersionId } = await import('./research/relationalMath.ts');

    const rawVersion = (req.query.version as string) || 'rv1';
    if (!isValidRelationalVersionId(rawVersion)) {
      res.status(400).json({
        error: {
          code: 'INVALID_RELATIONAL_VERSION',
          message: `Unknown relational version "${rawVersion}".`,
        },
      });
      return;
    }

    const found = getBatchJob(req.params.id);
    if (!found) {
      res.status(404).json({
        error: {
          code: 'JOB_NOT_FOUND',
          message: `Research job "${req.params.id}" was not found.`,
        },
      });
      return;
    }

    const records = loadJobFeatureRecords(req.params.id);
    if (records.length === 0) {
      res.status(400).json({
        error: {
          code: 'NO_FEATURE_RECORDS',
          message: `No persisted feature records found for job "${req.params.id}".`,
        },
      });
      return;
    }

    const eligibleOnly = req.query.eligible_only === 'true';
    const diagnostics = computeFeatureDiagnostics({
      records,
      job: found.job,
      eligibleOnly,
      versionId: rawVersion,
    });

    res.status(200).json({ diagnostics });
  } catch (err: unknown) {
    const errorObj = err as any;
    const isClientErr =
      typeof errorObj?.statusCode === 'number' ||
      /0 training records|Cannot fit training-reference|LEAKAGE_VIOLATION/i.test(errorObj?.message || '');
    res.status(isClientErr ? (errorObj?.statusCode || 400) : 500).json({
      error: {
        code: errorObj?.code || 'FEATURE_DIAGNOSTICS_FAILED',
        message: errorObj?.message || 'Failed to compute mathematical feature diagnostics.',
      },
    });
  }
});

apiRouter.get('/research/backup/export', async (_req: Request, res: Response) => {
  try {
    const { exportResearchBackupArchive } = await import('./research/backup.ts');
    const { listBatchJobs } = await import('./research/jobRunner.ts');
    const { loadJobFeatureRecords } = await import('./research/featureStore.ts');
    const { computeFeatureDiagnostics } = await import('./research/diagnostics.ts');

    const extraVirtualJsonFiles: Array<{
      archivePath: string;
      category: 'diagnostics';
      json: unknown;
    }> = [];

    for (const j of listBatchJobs()) {
      const recs = loadJobFeatureRecords(j.job_id);
      if (recs.length === 0) continue;
      try {
        const diag = computeFeatureDiagnostics({
          records: recs,
          job: j,
          eligibleOnly: true,
          versionId: 'rv1',
        });
        extraVirtualJsonFiles.push({
          archivePath: `research/diagnostics/diag_${j.job_id}_rv1.json`,
          category: 'diagnostics',
          json: diag,
        });
      } catch {
        // skip if diagnostics unavailable for partial job
      }
    }

    const exported = exportResearchBackupArchive({ extraVirtualJsonFiles });
    res.setHeader('Content-Type', 'application/zip');
    res.setHeader('Content-Disposition', `attachment; filename="${exported.suggestedFilename}"`);
    res.setHeader('X-Backup-File-Count', String(exported.manifest.total_files));
    res.setHeader('X-Backup-Schema-Version', exported.manifest.backup_schema_version);
    res.status(200).send(exported.zipBuffer);
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: errorObj?.code || 'BACKUP_EXPORT_FAILED',
        message: errorObj?.message || 'Failed to generate portable research backup ZIP.',
      },
    });
  }
});

apiRouter.post('/research/backup/import', async (req: Request, res: Response) => {
  try {
    const { importResearchBackupArchive } = await import('./research/backup.ts');

    let zipBuffer: Buffer | null = null;
    let dryRun = req.query.dry_run === 'true';
    let conflictPolicy: 'skip_existing' | 'fail_on_conflict' =
      req.query.conflict_policy === 'fail_on_conflict' ? 'fail_on_conflict' : 'skip_existing';

    if (Buffer.isBuffer(req.body)) {
      zipBuffer = req.body;
    } else if (req.body && typeof req.body === 'object' && typeof req.body.archive_base64 === 'string') {
      const cleanB64 = req.body.archive_base64.replace(/^data:[^;]+;base64,/, '');
      zipBuffer = Buffer.from(cleanB64, 'base64');
      if (req.body.dry_run !== undefined) dryRun = Boolean(req.body.dry_run);
      if (req.body.conflict_policy === 'fail_on_conflict') conflictPolicy = 'fail_on_conflict';
      else if (req.body.conflict_policy === 'skip_existing') conflictPolicy = 'skip_existing';
    }

    if (!zipBuffer || zipBuffer.length === 0) {
      res.status(400).json({
        error: {
          code: 'MISSING_BACKUP_ARCHIVE',
          message: 'Provide a valid ZIP binary body or JSON { archive_base64 } payload.',
        },
      });
      return;
    }

    const importResult = importResearchBackupArchive(zipBuffer, {
      conflictPolicy,
      dryRun,
    });

    if (!dryRun && importResult.restored_count > 0) {
      const { loadPersistedDatasetsFromDisk } = await import('./dataset/manager.ts');
      const { recoverPersistedJobsFromDisk } = await import('./research/jobRunner.ts');
      const { recoverTrainingStateFromDisk } = await import('./ml/trainer.ts');
      loadPersistedDatasetsFromDisk();
      recoverPersistedJobsFromDisk();
      recoverTrainingStateFromDisk();
    }

    res.status(200).json({ import_result: importResult });
  } catch (err: unknown) {
    const errorObj = err as any;
    const msg = errorObj?.message || 'Backup import verification failed.';
    const code = /CHECKSUM_MISMATCH/.test(msg)
      ? 'CHECKSUM_MISMATCH'
      : /ARCHIVE_SECURITY_ERROR/.test(msg)
      ? 'ARCHIVE_SECURITY_ERROR'
      : /ZIP_/.test(msg)
      ? 'INVALID_ZIP_ARCHIVE'
      : /RESTORE_CONFLICT/.test(msg)
      ? 'RESTORE_CONFLICT'
      : 'BACKUP_IMPORT_FAILED';
    res.status(400).json({
      error: {
        code,
        message: msg,
      },
    });
  }
});

apiRouter.get('/research/jobs/:id/export', async (req: Request, res: Response) => {
  try {
    const { getBatchJob, getJobReadinessReport } = await import('./research/jobRunner.ts');
    const {
      exportJobFeaturesCsv,
      exportJobFeaturesJsonl,
      loadJobFeatureRecords,
    } = await import('./research/featureStore.ts');
    const { generateReproducibilityManifest } = await import('./dataset/manager.ts');

    const found = getBatchJob(req.params.id);
    if (!found) {
      res.status(404).json({
        error: {
          code: 'JOB_NOT_FOUND',
          message: `Research job "${req.params.id}" was not found.`,
        },
      });
      return;
    }

    const records = loadJobFeatureRecords(req.params.id);
    const format = (req.query.format as string) || 'jsonl';

    if (format === 'manifest') {
      let datasetManifest: any = null;
      try {
        datasetManifest = generateReproducibilityManifest(found.job.dataset_id);
      } catch {
        datasetManifest = null;
      }
      const readiness = getJobReadinessReport(req.params.id);
      res.setHeader('Content-Type', 'application/json');
      res.setHeader(
        'Content-Disposition',
        `attachment; filename="research_manifest_${found.job.job_id}.json"`
      );
      res.status(200).json({
        research_export_manifest_version: '1.0.0',
        exported_at: new Date().toISOString(),
        job: found.job,
        readiness,
        dataset_reproducibility_manifest: datasetManifest,
      });
      return;
    }

    if (format === 'csv') {
      const csv = exportJobFeaturesCsv(records, found.job.feature_config_id);
      res.setHeader('Content-Type', 'text/csv');
      res.setHeader(
        'Content-Disposition',
        `attachment; filename="features_${found.job.job_id}.csv"`
      );
      res.status(200).send(csv);
      return;
    }

    const jsonl = exportJobFeaturesJsonl(records);
    res.setHeader('Content-Type', 'application/x-ndjson');
    res.setHeader(
      'Content-Disposition',
      `attachment; filename="features_${found.job.job_id}.jsonl"`
    );
    res.status(200).send(jsonl);
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: 'RESEARCH_EXPORT_FAILED',
        message: errorObj?.message || 'Failed to export research feature dataset.',
      },
    });
  }
});

// ==========================================
// Phase 6.2: ML Hallucination Detector Training, Artifact & Prediction Routes
// ==========================================

apiRouter.get('/research/training/readiness', async (req: Request, res: Response) => {
  try {
    const jobId = String(req.query.job_id || '').trim();
    if (!jobId) {
      res.status(400).json({
        error: {
          code: 'MISSING_JOB_ID',
          message: 'Query parameter "job_id" (extraction job ID) is required.',
        },
      });
      return;
    }
    const { buildTrainingReadinessForJob } = await import('./ml/trainer.ts');
    const result = buildTrainingReadinessForJob(jobId);
    res.status(200).json({ readiness: result.readiness });
  } catch (err: unknown) {
    const errorObj = err as any;
    const statusCode = typeof errorObj?.statusCode === 'number' ? errorObj.statusCode : 400;
    res.status(statusCode).json({
      error: {
        code: errorObj?.code || 'TRAINING_READINESS_FAILED',
        message: errorObj?.message || 'Failed to assess training readiness.',
      },
    });
  }
});

apiRouter.post('/research/training/jobs', async (req: Request, res: Response) => {
  try {
    const { startTrainingJob } = await import('./ml/trainer.ts');
    const body = req.body || {};
    if (!body.extraction_job_id || typeof body.extraction_job_id !== 'string') {
      res.status(400).json({
        error: {
          code: 'MISSING_EXTRACTION_JOB_ID',
          message: 'Field "extraction_job_id" is required.',
        },
      });
      return;
    }

    const result = await startTrainingJob({
      extraction_job_id: body.extraction_job_id,
      model_ids: Array.isArray(body.model_ids) ? body.model_ids : undefined,
      alpha_grid: Array.isArray(body.alpha_grid) ? body.alpha_grid : undefined,
      class_weight_policy: body.class_weight_policy,
      threshold_policy: body.threshold_policy,
      missing_value_policy: body.missing_value_policy,
      paired_comparison_mode: body.paired_comparison_mode,
      relational_version_id: body.relational_version_id,
      development_only: Boolean(body.development_only),
      allow_smoke_test_training: Boolean(body.allow_smoke_test_training),
      force_retrain: Boolean(body.force_retrain),
    });

    res.status(result.reused_existing_job ? 200 : 202).json(result);
  } catch (err: unknown) {
    const errorObj = err as any;
    const statusCode = typeof errorObj?.statusCode === 'number' ? errorObj.statusCode : 400;
    res.status(statusCode).json({
      error: {
        code: errorObj?.code || 'TRAINING_JOB_START_FAILED',
        message: errorObj?.message || 'Failed to start training job.',
      },
    });
  }
});

apiRouter.get('/research/training/jobs', async (_req: Request, res: Response) => {
  try {
    const { listTrainingJobs } = await import('./ml/trainer.ts');
    res.status(200).json({ training_jobs: listTrainingJobs() });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: 'TRAINING_JOB_LIST_FAILED',
        message: errorObj?.message || 'Failed to list training jobs.',
      },
    });
  }
});

apiRouter.get('/research/training/jobs/:id', async (req: Request, res: Response) => {
  try {
    const { getTrainingJob } = await import('./ml/trainer.ts');
    const found = getTrainingJob(req.params.id);
    if (!found) {
      res.status(404).json({
        error: {
          code: 'TRAINING_JOB_NOT_FOUND',
          message: `Training job "${req.params.id}" was not found.`,
        },
      });
      return;
    }
    res.status(200).json({ training_job: found });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: 'TRAINING_JOB_FETCH_FAILED',
        message: errorObj?.message || 'Failed to load training job.',
      },
    });
  }
});

apiRouter.get('/research/models', async (_req: Request, res: Response) => {
  try {
    const { listTrainedModels } = await import('./ml/trainer.ts');
    const { EXPERIMENTAL_MODEL_REGISTRY } = await import('./ml/registry.ts');
    res.status(200).json({
      models: listTrainedModels(),
      registry: EXPERIMENTAL_MODEL_REGISTRY,
    });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: 'MODELS_LIST_FAILED',
        message: errorObj?.message || 'Failed to list trained models.',
      },
    });
  }
});

apiRouter.get('/research/models/compare', async (req: Request, res: Response) => {
  try {
    const m4Id = String(req.query.m4_id || '').trim();
    const m6Id = String(req.query.m6_id || '').trim();
    if (!m4Id || !m6Id) {
      res.status(400).json({
        error: {
          code: 'MISSING_MODEL_IDS',
          message: 'Query parameters "m4_id" and "m6_id" are required.',
        },
      });
      return;
    }

    const { loadTrainedModelArtifact } = await import('./ml/trainer.ts');
    const { verifyPairedModelComparison } = await import('./ml/pairedComparison.ts');

    const m4 = loadTrainedModelArtifact(m4Id);
    const m6 = loadTrainedModelArtifact(m6Id);
    if (!m4 || !m6) {
      res.status(404).json({
        error: {
          code: 'MODEL_ARTIFACT_NOT_FOUND',
          message: `One or both model artifacts not found (m4_id="${m4Id}", m6_id="${m6Id}").`,
        },
      });
      return;
    }

    const comparison = verifyPairedModelComparison(m4, m6);
    res.status(200).json({ comparison });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: 'MODEL_COMPARISON_FAILED',
        message: errorObj?.message || 'Failed to compare paired model artifacts.',
      },
    });
  }
});

apiRouter.get('/research/models/:id', async (req: Request, res: Response) => {
  try {
    const { loadTrainedModelArtifact } = await import('./ml/trainer.ts');
    const model = loadTrainedModelArtifact(req.params.id);
    if (!model) {
      res.status(404).json({
        error: {
          code: 'MODEL_ARTIFACT_NOT_FOUND',
          message: `Trained model artifact "${req.params.id}" was not found.`,
        },
      });
      return;
    }
    res.status(200).json({ model });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: 'MODEL_FETCH_FAILED',
        message: errorObj?.message || 'Failed to load model artifact.',
      },
    });
  }
});

apiRouter.get('/research/models/:id/report', async (req: Request, res: Response) => {
  try {
    const { loadTrainedModelArtifact } = await import('./ml/trainer.ts');
    const model = loadTrainedModelArtifact(req.params.id);
    if (!model) {
      res.status(404).json({
        error: {
          code: 'MODEL_ARTIFACT_NOT_FOUND',
          message: `Trained model artifact "${req.params.id}" was not found.`,
        },
      });
      return;
    }
    res.status(200).json({
      model_id: model.model_id,
      experimental_model_id: model.experimental_model_id,
      config_id: model.config_id,
      family: model.family,
      algorithm: model.algorithm,
      research_readiness_status: model.research_readiness_status,
      dataset_id: model.dataset_id,
      dataset_name: model.dataset_name,
      dataset_origin_type: model.dataset_origin_type,
      split_fingerprint: model.split_fingerprint,
      training_hyperparameters: model.training_hyperparameters,
      optimization: model.optimization,
      calibration: model.calibration,
      threshold: model.threshold,
      validation_metrics: model.validation_metrics,
      validation_calibrated_metrics: model.validation_calibrated_metrics,
      baselines_validation: model.baselines_validation,
      test_evaluation_separated: model.test_evaluation_separated,
      coefficient_table: model.coefficient_table,
      intercept: model.intercept,
      limitations: model.limitations,
      model_artifact_fingerprint: model.model_artifact_fingerprint,
      llm_generation_calls: model.llm_generation_calls,
      embedding_api_calls: model.embedding_api_calls,
    });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: 'MODEL_REPORT_FAILED',
        message: errorObj?.message || 'Failed to build model evaluation report.',
      },
    });
  }
});

apiRouter.get('/research/models/:id/export', async (req: Request, res: Response) => {
  try {
    const { loadTrainedModelArtifact } = await import('./ml/trainer.ts');
    const model = loadTrainedModelArtifact(req.params.id);
    if (!model) {
      res.status(404).json({
        error: {
          code: 'MODEL_ARTIFACT_NOT_FOUND',
          message: `Trained model artifact "${req.params.id}" was not found.`,
        },
      });
      return;
    }
    res.setHeader('Content-Type', 'application/json');
    res.setHeader(
      'Content-Disposition',
      `attachment; filename="model_artifact_${model.model_id}.json"`
    );
    res.status(200).send(JSON.stringify(model, null, 2));
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: 'MODEL_EXPORT_FAILED',
        message: errorObj?.message || 'Failed to export trained model artifact.',
      },
    });
  }
});

apiRouter.post('/research/models/:id/evaluate-test', async (req: Request, res: Response) => {
  try {
    const { evaluateModelOnTestPartition } = await import('./ml/trainer.ts');
    const updated = evaluateModelOnTestPartition(req.params.id);
    res.status(200).json({ model: updated });
  } catch (err: unknown) {
    const errorObj = err as any;
    const statusCode = typeof errorObj?.statusCode === 'number' ? errorObj.statusCode : 400;
    res.status(statusCode).json({
      error: {
        code: errorObj?.code || 'TEST_EVALUATION_FAILED',
        message: errorObj?.message || 'Failed to evaluate model on held-out test split.',
      },
    });
  }
});

// ==========================================
// Phase 6.3C: Development-Only Candidate Suite & Locked Research Protocols
// ==========================================

apiRouter.post('/research/candidates/evaluate', async (req: Request, res: Response) => {
  try {
    const { evaluateDevelopmentCandidates } = await import('./ml/candidateEvaluation.ts');
    const body = req.body || {};
    if (!body.extraction_job_id || typeof body.extraction_job_id !== 'string') {
      res.status(400).json({
        error: {
          code: 'MISSING_EXTRACTION_JOB_ID',
          message: 'Field "extraction_job_id" is required.',
        },
      });
      return;
    }

    const report = evaluateDevelopmentCandidates({
      extraction_job_id: body.extraction_job_id,
      lambda: typeof body.lambda === 'number' ? body.lambda : undefined,
      threshold_policy: body.threshold_policy,
      alpha_grid: Array.isArray(body.alpha_grid) ? body.alpha_grid : undefined,
    });
    res.status(200).json({ evaluation_report: report });
  } catch (err: unknown) {
    const errorObj = err as any;
    const statusCode = typeof errorObj?.statusCode === 'number' ? errorObj.statusCode : 400;
    res.status(statusCode).json({
      error: {
        code: errorObj?.code || 'CANDIDATE_EVALUATION_FAILED',
        message: errorObj?.message || 'Failed to run development-only candidate evaluation.',
      },
    });
  }
});

apiRouter.get('/research/protocols', async (_req: Request, res: Response) => {
  try {
    const { listResearchProtocols } = await import('./ml/candidateEvaluation.ts');
    res.status(200).json({ protocols: listResearchProtocols() });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: 'PROTOCOL_LIST_FAILED',
        message: errorObj?.message || 'Failed to list locked research protocols.',
      },
    });
  }
});

apiRouter.post('/research/protocols/lock', async (req: Request, res: Response) => {
  try {
    const {
      evaluateDevelopmentCandidates,
      lockResearchProtocol,
    } = await import('./ml/candidateEvaluation.ts');
    const body = req.body || {};
    let evalReport = body.evaluation_report;

    if (!evalReport) {
      if (!body.extraction_job_id || typeof body.extraction_job_id !== 'string') {
        res.status(400).json({
          error: {
            code: 'MISSING_EXTRACTION_JOB_ID',
            message: 'Provide either "evaluation_report" or "extraction_job_id".',
          },
        });
        return;
      }
      evalReport = evaluateDevelopmentCandidates({
        extraction_job_id: body.extraction_job_id,
        lambda: typeof body.lambda === 'number' ? body.lambda : undefined,
        threshold_policy: body.threshold_policy,
        alpha_grid: Array.isArray(body.alpha_grid) ? body.alpha_grid : undefined,
      });
    }

    const protocol = lockResearchProtocol({ evaluation_report: evalReport });
    res.status(201).json({ protocol });
  } catch (err: unknown) {
    const errorObj = err as any;
    const statusCode = typeof errorObj?.statusCode === 'number' ? errorObj.statusCode : 400;
    res.status(statusCode).json({
      error: {
        code: errorObj?.code || 'PROTOCOL_LOCK_FAILED',
        message: errorObj?.message || 'Failed to lock research protocol.',
      },
    });
  }
});

apiRouter.get('/research/protocols/:id/export', async (req: Request, res: Response) => {
  try {
    const { getResearchProtocol } = await import('./ml/candidateEvaluation.ts');
    const protocol = getResearchProtocol(req.params.id);
    if (!protocol) {
      res.status(404).json({
        error: {
          code: 'PROTOCOL_NOT_FOUND',
          message: `Locked protocol "${req.params.id}" not found.`,
        },
      });
      return;
    }
    res.setHeader('Content-Type', 'application/json');
    res.setHeader(
      'Content-Disposition',
      `attachment; filename="locked_protocol_${protocol.protocol_id}.json"`
    );
    res.status(200).send(JSON.stringify(protocol, null, 2));
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: 'PROTOCOL_EXPORT_FAILED',
        message: errorObj?.message || 'Failed to export locked research protocol.',
      },
    });
  }
});

apiRouter.post('/research/predict', async (req: Request, res: Response) => {
  try {
    const { predictWithModelId } = await import('./ml/predictor.ts');
    const { model_id, features, extraction_job_id, sample_id, sample_context } = req.body || {};
    if (!model_id || typeof model_id !== 'string') {
      res.status(400).json({
        error: {
          code: 'MISSING_MODEL_ID',
          message: 'Field "model_id" is required.',
        },
      });
      return;
    }

    let featureRecord = undefined;
    if (extraction_job_id && sample_id) {
      const { loadPersistedFeatureRecord } = await import('./research/featureStore.ts');
      featureRecord = loadPersistedFeatureRecord(String(extraction_job_id), String(sample_id)) || undefined;
      if (!featureRecord) {
        res.status(404).json({
          error: {
            code: 'FEATURE_RECORD_NOT_FOUND',
            message: `Feature record "${sample_id}" in job "${extraction_job_id}" was not found.`,
          },
        });
        return;
      }
    } else if (!features || typeof features !== 'object') {
      res.status(400).json({
        error: {
          code: 'MISSING_PREDICTION_INPUT',
          message: 'Provide either "features" (FeatureExtractionOutput) or ("extraction_job_id" + "sample_id").',
        },
      });
      return;
    }

    const prediction = predictWithModelId({
      modelId: model_id,
      featureRecord,
      featuresOutput: features,
      sampleContext: sample_context,
    });
    res.status(200).json({ prediction });
  } catch (err: unknown) {
    const errorObj = err as any;
    const statusCode = typeof errorObj?.statusCode === 'number' ? errorObj.statusCode : 400;
    res.status(statusCode).json({
      error: {
        code: errorObj?.code || 'PREDICTION_FAILED',
        message: errorObj?.message || 'Failed to score sample with trained model.',
      },
    });
  }
});

apiRouter.get('/research/results/summary', async (_req: Request, res: Response) => {
  try {
    const { buildResearchResultsSummary } = await import('./research/resultsSummary.ts');
    const summary = buildResearchResultsSummary();
    res.status(200).json(summary);
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: errorObj?.code || 'RESULTS_SUMMARY_FAILED',
        message: errorObj?.message || 'Failed to build research results summary.',
      },
    });
  }
});

apiRouter.get('/research/offline-demo/samples', async (req: Request, res: Response) => {
  try {
    const { getOfflineDemoSamples } = await import('./research/resultsSummary.ts');
    const limit = Math.min(Math.max(parseInt(String(req.query.limit || '12'), 10) || 12, 2), 30);
    const samples = getOfflineDemoSamples(limit);
    res.status(200).json({ samples });
  } catch (err: unknown) {
    const errorObj = err as any;
    res.status(500).json({
      error: {
        code: errorObj?.code || 'OFFLINE_DEMO_SAMPLES_FAILED',
        message: errorObj?.message || 'Failed to load offline benchmark demo samples.',
      },
    });
  }
});

/**
 * Unmatched /api/* JSON 404 boundary.
 * Ensures unknown /api paths NEVER fall through to Vite SPA index.html.
 */
apiRouter.use((req: Request, res: Response) => {
  res.status(404).json({
    error: {
      code: 'API_ROUTE_NOT_FOUND',
      message: `API endpoint ${req.method} ${req.originalUrl} does not exist.`,
    },
  });
});

/**
 * Express error middleware for /api requests (body-parser 413/400 JSON errors, etc.).
 * Ensures upstream middleware failures on /api/* return structured JSON instead of HTML.
 */
export function apiJsonErrorMiddleware(
  err: any,
  req: Request,
  res: Response,
  next: NextFunction
): void {
  if (!req.path.startsWith('/api') && !req.originalUrl.startsWith('/api')) {
    next(err);
    return;
  }

  if (err?.type === 'entity.too.large' || err?.status === 413) {
    res.status(413).json({
      error: {
        code: 'PAYLOAD_TOO_LARGE',
        message: 'Request payload exceeds the server JSON upload limit (25 MB for dataset import, 2 MB for standard API requests).',
      },
    });
    return;
  }

  if (err instanceof SyntaxError && (err as any)?.status === 400 && 'body' in err) {
    res.status(400).json({
      error: {
        code: 'INVALID_JSON',
        message: 'Request body contains malformed JSON.',
      },
    });
    return;
  }

  const statusCode = typeof err?.status === 'number' ? err.status : 500;
  res.status(statusCode).json({
    error: {
      code: err?.code || 'INTERNAL_API_ERROR',
      message: err?.message || 'Unexpected API server error.',
    },
  });
}
