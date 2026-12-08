/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Research Feature Store, Atomic Disk Persistence, Training Readiness & Exporters (Phase 6.1)
 * Guarantees strict separation of predictors (B, R) from labels/splits,
 * preserves missingness without coercing nulls to zero, and verifies paired cohort alignment.
 */

import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import {
  FeatureConfigurationId,
  FeatureExtractionOutput,
  MarginalFeaturesB,
  RelationalFeaturesR,
} from '../features.ts';
import { UnitSignals } from '../types.ts';
import { CanonicalSampleRecord, DatasetManifest, RESEARCH_SCHEMA_VERSION } from '../dataset/types.ts';
import { computeTextSha256, sanitizePathSegment } from './embeddingCache.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
export const DEFAULT_FEATURES_DIR = path.resolve(__dirname, '../../../data/research/features');
export const FEATURE_PIPELINE_VERSION = 'phase6.1-v1';

// Explicit deterministic predictor schemas separated from target & split metadata
export const ST_B_COLUMNS: (keyof MarginalFeaturesB)[] = [
  'B_semantic_mean',
  'B_semantic_std',
  'B_semantic_q90',
  'B_semantic_min',
  'B_semantic_max',
  'B_structural_mean',
  'B_structural_std',
  'B_structural_q90',
  'B_structural_min',
  'B_structural_max',
];

export const SCT_B_COLUMNS: (keyof MarginalFeaturesB)[] = [
  ...ST_B_COLUMNS,
  'B_confidence_mean',
  'B_confidence_std',
  'B_confidence_q90',
  'B_confidence_min',
  'B_confidence_max',
  'B_confidence_low_unit_rate',
];

export const ST_R_COLUMNS: (keyof RelationalFeaturesR)[] = [
  'R_mismatch_mean',
  'R_mismatch_median',
  'R_mismatch_q90',
  'R_mismatch_max',
  'R_directional_conflict_mean',
  'R_directional_conflict_q90',
  'R_directional_conflict_rate',
  'R_composite_mean',
  'R_composite_median',
  'R_composite_q90',
  'R_composite_max',
];

export const SCT_R_COLUMNS: (keyof RelationalFeaturesR)[] = [
  ...ST_R_COLUMNS,
  'R_high_conflict_rate',
];

export function getPredictorColumnsForConfig(configId: FeatureConfigurationId): {
  b_columns: (keyof MarginalFeaturesB)[];
  r_columns: (keyof RelationalFeaturesR)[];
  all_predictors: string[];
} {
  const b_columns = configId === 'sct' ? [...SCT_B_COLUMNS] : [...ST_B_COLUMNS];
  const r_columns = configId === 'sct' ? [...SCT_R_COLUMNS] : [...ST_R_COLUMNS];
  return {
    b_columns,
    r_columns,
    all_predictors: [...b_columns, ...r_columns],
  };
}

export interface SampleEligibilitySummary {
  st_eligible: boolean;
  sct_eligible: boolean;
  active_config_eligible: boolean;
  exclusion_reason: string | null;
}

export interface PersistedFeatureRecord {
  research_schema_version: string;
  job_id: string;
  sample_id: string;
  group_id: string;
  dataset_id: string;
  dataset_version: string | null;
  origin_type: string;
  is_demo_synthetic: boolean;
  split_assignment: 'train' | 'validation' | 'test' | 'unassigned';
  source_model: string | null;
  domain: string | null;
  task_type: string | null;
  response_sha256: string;
  response_text_preview: string;
  target_label: 0 | 1 | null;
  feature_config_id: FeatureConfigurationId;
  embedding_model: string;
  relational_lambda: number;
  feature_fingerprint: string;
  extraction_timestamp: string;
  eligibility: SampleEligibilitySummary;
  missing_value_mask: Record<string, boolean>;
  predictors_B: Record<string, number | null>;
  predictors_R: Record<string, number | null>;
  features: FeatureExtractionOutput;
  units: UnitSignals[];
}

export interface ModelReadinessRow {
  model_id: string;
  description: string;
  config_required: FeatureConfigurationId;
  required_columns: string[];
  eligible_samples: number;
  eligible_groups: number;
  split_counts: {
    train: number;
    validation: number;
    test: number;
    unassigned: number;
  };
  ready_for_training: boolean;
  blocking_reason: string | null;
}

export interface TrainingReadinessReport {
  generated_at: string;
  feature_config_id: FeatureConfigurationId;
  total_processed_records: number;
  st_eligible_count: number;
  sct_eligible_count: number;
  active_config_eligible_count: number;
  ineligible_count: number;
  ineligible_breakdown: Record<string, number>;
  split_breakdown: {
    train: { total: number; eligible: number; positive: number; negative: number };
    validation: { total: number; eligible: number; positive: number; negative: number };
    test: { total: number; eligible: number; positive: number; negative: number };
    unassigned: { total: number; eligible: number; positive: number; negative: number };
  };
  models: ModelReadinessRow[];
  paired_cohort_m4_vs_m6: {
    config_id: FeatureConfigurationId;
    m4_eligible_count: number;
    m6_eligible_count: number;
    paired_overlap_count: number;
    paired_overlap_groups: number;
    paired_sample_ids: string[];
    strict_identical_cohort: boolean;
  };
}

export function computeFeatureFingerprint(params: {
  sample_id: string;
  response_sha256: string;
  embedding_model: string;
  config_id: FeatureConfigurationId;
  lambda: number;
  schema_version?: string;
}): string {
  return crypto
    .createHash('sha256')
    .update(
      JSON.stringify({
        sample_id: params.sample_id,
        response_sha256: params.response_sha256,
        embedding_model: params.embedding_model,
        config_id: params.config_id,
        lambda: params.lambda,
        schema_version: params.schema_version || RESEARCH_SCHEMA_VERSION,
        pipeline_version: FEATURE_PIPELINE_VERSION,
      })
    )
    .digest('hex');
}

function writeFileAtomic(targetPath: string, content: string): void {
  const dir = path.dirname(targetPath);
  fs.mkdirSync(dir, { recursive: true });
  const tmpPath = `${targetPath}.tmp.${process.pid}.${crypto.randomBytes(4).toString('hex')}`;
  fs.writeFileSync(tmpPath, content, 'utf8');
  fs.renameSync(tmpPath, targetPath);
}

function resolveFeatureRecordPath(
  jobId: string,
  sampleId: string,
  baseDir: string = DEFAULT_FEATURES_DIR
): string {
  const resolvedBase = path.resolve(baseDir);
  const safeJob = sanitizePathSegment(jobId);
  const safeSample = sanitizePathSegment(sampleId);
  const target = path.resolve(resolvedBase, safeJob, `${safeSample}.json`);
  if (!target.startsWith(resolvedBase + path.sep)) {
    throw new Error('Path traversal rejected in feature store resolution.');
  }
  return target;
}

export function buildPersistedFeatureRecord(params: {
  job_id: string;
  record: CanonicalSampleRecord;
  manifest: DatasetManifest;
  split_assignment: 'train' | 'validation' | 'test' | 'unassigned';
  config_id: FeatureConfigurationId;
  embedding_model: string;
  units: UnitSignals[];
  features: FeatureExtractionOutput;
}): PersistedFeatureRecord {
  const { job_id, record, manifest, split_assignment, config_id, embedding_model, units, features } = params;
  const cols = getPredictorColumnsForConfig(config_id);

  const predictors_B: Record<string, number | null> = {};
  const predictors_R: Record<string, number | null> = {};
  const missing_value_mask: Record<string, boolean> = {};

  for (const col of cols.b_columns) {
    const raw = features.B[col];
    const numVal = typeof raw === 'number' && Number.isFinite(raw) ? raw : null;
    predictors_B[col] = numVal;
    missing_value_mask[col] = numVal === null;
  }

  for (const col of cols.r_columns) {
    const raw = features.R[col];
    const numVal = typeof raw === 'number' && Number.isFinite(raw) ? raw : null;
    predictors_R[col] = numVal;
    missing_value_mask[col] = numVal === null;
  }

  const allSTBPresent = ST_B_COLUMNS.every(
    (c) => typeof features.B[c] === 'number' && Number.isFinite(features.B[c] as number)
  );
  const allSTRPresent = ST_R_COLUMNS.every(
    (c) => typeof features.R[c] === 'number' && Number.isFinite(features.R[c] as number)
  );
  const allSCTBPresent = SCT_B_COLUMNS.every(
    (c) => typeof features.B[c] === 'number' && Number.isFinite(features.B[c] as number)
  );
  const allSCTRPresent = SCT_R_COLUMNS.every(
    (c) => typeof features.R[c] === 'number' && Number.isFinite(features.R[c] as number)
  );

  const hasValidLabel = record.hallucinated === 0 || record.hallucinated === 1;
  const st_eligible = hasValidLabel && allSTBPresent && allSTRPresent;
  const sct_eligible = hasValidLabel && features.confidence_available && allSCTBPresent && allSCTRPresent;
  const active_config_eligible = config_id === 'sct' ? sct_eligible : st_eligible;

  let exclusion_reason: string | null = null;
  if (!hasValidLabel) {
    exclusion_reason = 'MISSING_OR_AMBIGUOUS_LABEL';
  } else if (config_id === 'sct' && !features.confidence_available) {
    exclusion_reason = 'CONFIDENCE_UNAVAILABLE_FOR_SCT';
  } else if (!active_config_eligible) {
    if (features.unit_count <= 1) {
      exclusion_reason = 'INSUFFICIENT_UNITS_SINGLE_OR_EMPTY';
    } else if (features.unit_count === 2) {
      exclusion_reason = 'INSUFFICIENT_TRANSITIONS_TWO_UNITS';
    } else if (features.normalization_status.semantic.status === 'DEGENERATE_SCALE_ZERO_MAD') {
      exclusion_reason = 'DEGENERATE_SEMANTIC_MAD_ZERO';
    } else if (features.normalization_status.structural.status === 'DEGENERATE_SCALE_ZERO_MAD') {
      exclusion_reason = 'DEGENERATE_STRUCTURAL_MAD_ZERO';
    } else if (config_id === 'sct' && features.normalization_status.confidence.status === 'DEGENERATE_SCALE_ZERO_MAD') {
      exclusion_reason = 'DEGENERATE_CONFIDENCE_MAD_ZERO';
    } else {
      exclusion_reason = features.R.composite_status || 'INCOMPLETE_PREDICTOR_VECTOR';
    }
  }

  const responseSha = computeTextSha256(record.response_text);
  const fingerprint = computeFeatureFingerprint({
    sample_id: record.sample_id,
    response_sha256: responseSha,
    embedding_model,
    config_id,
    lambda: features.relational_lambda,
  });

  return {
    research_schema_version: RESEARCH_SCHEMA_VERSION,
    job_id,
    sample_id: record.sample_id,
    group_id: record.group_id,
    dataset_id: manifest.dataset_id,
    dataset_version: manifest.dataset_version || record.dataset_version || null,
    origin_type: record.origin_type || manifest.origin_type,
    is_demo_synthetic: Boolean(manifest.is_demo_synthetic || manifest.origin_type === 'demo_seed_dataset'),
    split_assignment,
    source_model: record.source_model || null,
    domain: record.domain || null,
    task_type: record.task_type || null,
    response_sha256: responseSha,
    response_text_preview:
      record.response_text.length > 220
        ? `${record.response_text.slice(0, 220)}...`
        : record.response_text,
    target_label: record.hallucinated,
    feature_config_id: config_id,
    embedding_model,
    relational_lambda: features.relational_lambda,
    feature_fingerprint: fingerprint,
    extraction_timestamp: new Date().toISOString(),
    eligibility: {
      st_eligible,
      sct_eligible,
      active_config_eligible,
      exclusion_reason,
    },
    missing_value_mask,
    predictors_B,
    predictors_R,
    features,
    units,
  };
}

export interface PersistedRecordValidationResult {
  valid: boolean;
  reason: string | null;
}

export function validatePersistedFeatureRecord(rec: unknown): PersistedRecordValidationResult {
  if (!rec || typeof rec !== 'object' || Array.isArray(rec)) {
    return { valid: false, reason: 'Record is not a JSON object.' };
  }
  const r = rec as Partial<PersistedFeatureRecord>;
  if (typeof r.sample_id !== 'string' || !r.sample_id.trim()) {
    return { valid: false, reason: 'Missing or invalid sample_id.' };
  }
  if (typeof r.feature_fingerprint !== 'string' || !r.feature_fingerprint.trim()) {
    return { valid: false, reason: 'Missing or invalid feature_fingerprint.' };
  }
  if (typeof r.job_id !== 'string' || !r.job_id.trim()) {
    return { valid: false, reason: 'Missing or invalid job_id.' };
  }
  if (typeof r.response_sha256 !== 'string' || !r.response_sha256.trim()) {
    return { valid: false, reason: 'Missing or invalid response_sha256.' };
  }
  if (
    !r.eligibility ||
    typeof r.eligibility.st_eligible !== 'boolean' ||
    typeof r.eligibility.sct_eligible !== 'boolean' ||
    typeof r.eligibility.active_config_eligible !== 'boolean'
  ) {
    return { valid: false, reason: 'Missing or invalid eligibility block.' };
  }
  if (!r.predictors_B || typeof r.predictors_B !== 'object' || !r.predictors_R || typeof r.predictors_R !== 'object') {
    return { valid: false, reason: 'Missing predictors_B or predictors_R objects.' };
  }
  for (const [k, v] of Object.entries(r.predictors_B)) {
    if (v !== null && (typeof v !== 'number' || !Number.isFinite(v))) {
      return { valid: false, reason: `Non-finite value in predictors_B.${k}.` };
    }
  }
  for (const [k, v] of Object.entries(r.predictors_R)) {
    if (v !== null && (typeof v !== 'number' || !Number.isFinite(v))) {
      return { valid: false, reason: `Non-finite value in predictors_R.${k}.` };
    }
  }
  if (!r.features || typeof r.features !== 'object' || !r.features.normalization_status) {
    return { valid: false, reason: 'Missing features or normalization_status block.' };
  }
  if (!Array.isArray(r.units) || r.units.length !== r.features.unit_count) {
    return { valid: false, reason: 'Units array missing or length disagrees with features.unit_count.' };
  }
  return { valid: true, reason: null };
}

export const FEATURE_BUNDLE_SCHEMA_VERSION = '1.0.0';

interface ConsolidatedFeatureBundle {
  bundle_schema_version: typeof FEATURE_BUNDLE_SCHEMA_VERSION;
  job_id: string;
  updated_at: string;
  records: Record<string, PersistedFeatureRecord>;
}

function resolveFeatureBundlePath(
  jobId: string,
  baseDir: string = DEFAULT_FEATURES_DIR
): string {
  const resolvedBase = path.resolve(baseDir);
  const safeJob = sanitizePathSegment(jobId);
  const target = path.resolve(resolvedBase, `${safeJob}.bundle.json`);
  if (!target.startsWith(resolvedBase + path.sep)) {
    throw new Error('Path traversal rejected in feature bundle resolution.');
  }
  return target;
}

function readFeatureBundleMap(
  jobId: string,
  baseDir: string = DEFAULT_FEATURES_DIR
): {
  records: Map<string, PersistedFeatureRecord>;
  corruptEntries: Array<{ filename: string; sample_id_guess: string; reason: string }>;
} {
  const records = new Map<string, PersistedFeatureRecord>();
  const corruptEntries: Array<{ filename: string; sample_id_guess: string; reason: string }> = [];
  const bundlePath = resolveFeatureBundlePath(jobId, baseDir);
  if (!fs.existsSync(bundlePath)) {
    return { records, corruptEntries };
  }
  try {
    const parsed = JSON.parse(fs.readFileSync(bundlePath, 'utf8')) as Partial<ConsolidatedFeatureBundle>;
    const rawMap = parsed?.records;
    if (!rawMap || typeof rawMap !== 'object' || Array.isArray(rawMap)) {
      corruptEntries.push({
        filename: path.basename(bundlePath),
        sample_id_guess: jobId,
        reason: 'Consolidated feature bundle missing records map.',
      });
      return { records, corruptEntries };
    }
    for (const [sid, rawRec] of Object.entries(rawMap)) {
      const check = validatePersistedFeatureRecord(rawRec);
      if (check.valid) {
        const rec = rawRec as PersistedFeatureRecord;
        records.set(rec.sample_id, rec);
      } else {
        corruptEntries.push({
          filename: `${path.basename(bundlePath)}#${sid}`,
          sample_id_guess: sid,
          reason: check.reason || 'Schema validation failed inside feature bundle.',
        });
      }
    }
  } catch (err: any) {
    corruptEntries.push({
      filename: path.basename(bundlePath),
      sample_id_guess: jobId,
      reason: err?.message || 'Malformed JSON in consolidated feature bundle.',
    });
  }
  return { records, corruptEntries };
}

function writeFeatureBundleMap(
  jobId: string,
  recordsMap: Map<string, PersistedFeatureRecord>,
  baseDir: string = DEFAULT_FEATURES_DIR
): void {
  const bundlePath = resolveFeatureBundlePath(jobId, baseDir);
  const sortedEntries: Record<string, PersistedFeatureRecord> = {};
  for (const sid of Array.from(recordsMap.keys()).sort((a, b) => a.localeCompare(b))) {
    sortedEntries[sid] = recordsMap.get(sid)!;
  }
  const payload: ConsolidatedFeatureBundle = {
    bundle_schema_version: FEATURE_BUNDLE_SCHEMA_VERSION,
    job_id: jobId,
    updated_at: new Date().toISOString(),
    records: sortedEntries,
  };
  writeFileAtomic(bundlePath, JSON.stringify(payload));
}

export function savePersistedFeatureRecord(
  featureRecord: PersistedFeatureRecord,
  baseDir: string = DEFAULT_FEATURES_DIR,
  options?: { storageMode?: 'bundle' | 'per_file' }
): void {
  const resolvedBase = path.resolve(baseDir);
  const isDefaultStore = resolvedBase === path.resolve(DEFAULT_FEATURES_DIR);
  const useBundle =
    options?.storageMode === 'bundle' ||
    (options?.storageMode !== 'per_file' && isDefaultStore);

  if (useBundle) {
    const existing = inspectJobFeatureDirectory(featureRecord.job_id, baseDir).validBySampleId;
    existing.set(featureRecord.sample_id, featureRecord);
    writeFeatureBundleMap(featureRecord.job_id, existing, baseDir);
    return;
  }

  const filePath = resolveFeatureRecordPath(featureRecord.job_id, featureRecord.sample_id, baseDir);
  writeFileAtomic(filePath, JSON.stringify(featureRecord, null, 2));
}

/**
 * Compacts legacy per-sample feature JSON files under <baseDir>/<jobId>/*.json
 * into a single atomic <baseDir>/<jobId>.bundle.json file to minimize workspace file count.
 */
export function compactJobFeatureStore(
  jobId: string,
  baseDir: string = DEFAULT_FEATURES_DIR
): {
  job_id: string;
  bundled_records: number;
  removed_legacy_files: number;
  bundle_path: string;
} {
  const inspection = inspectJobFeatureDirectory(jobId, baseDir);
  const bundlePath = resolveFeatureBundlePath(jobId, baseDir);
  if (inspection.validBySampleId.size > 0) {
    writeFeatureBundleMap(jobId, inspection.validBySampleId, baseDir);
  }

  const resolvedBase = path.resolve(baseDir);
  const jobDir = path.resolve(resolvedBase, sanitizePathSegment(jobId));
  let removed = 0;
  if (jobDir.startsWith(resolvedBase + path.sep) && fs.existsSync(jobDir)) {
    const files = fs.readdirSync(jobDir).filter((f) => f.endsWith('.json') && !f.includes('.tmp.'));
    for (const file of files) {
      const full = path.resolve(jobDir, file);
      if (!full.startsWith(jobDir + path.sep)) continue;
      // Only remove legacy file if its record is safely present in the verified bundle
      try {
        const parsed = JSON.parse(fs.readFileSync(full, 'utf8'));
        const sid = typeof parsed?.sample_id === 'string' ? parsed.sample_id : file.replace(/\.json$/i, '');
        if (inspection.validBySampleId.has(sid)) {
          fs.unlinkSync(full);
          removed++;
        }
      } catch {
        // Leave corrupt legacy file untouched for explicit inspection
      }
    }
    try {
      if (fs.readdirSync(jobDir).length === 0) {
        fs.rmdirSync(jobDir);
      }
    } catch {
      // Non-fatal
    }
  }

  return {
    job_id: jobId,
    bundled_records: inspection.validBySampleId.size,
    removed_legacy_files: removed,
    bundle_path: bundlePath,
  };
}

export function loadPersistedFeatureRecord(
  jobId: string,
  sampleId: string,
  baseDir: string = DEFAULT_FEATURES_DIR
): PersistedFeatureRecord | null {
  try {
    const bundle = readFeatureBundleMap(jobId, baseDir);
    const fromBundle = bundle.records.get(sampleId);
    if (fromBundle) return fromBundle;

    const filePath = resolveFeatureRecordPath(jobId, sampleId, baseDir);
    if (!fs.existsSync(filePath)) return null;
    const parsed = JSON.parse(fs.readFileSync(filePath, 'utf8'));
    if (!validatePersistedFeatureRecord(parsed).valid) return null;
    return parsed as PersistedFeatureRecord;
  } catch {
    return null;
  }
}

export interface JobFeatureDirectoryInspection {
  validRecords: PersistedFeatureRecord[];
  validBySampleId: Map<string, PersistedFeatureRecord>;
  corruptFiles: Array<{ filename: string; sample_id_guess: string; reason: string }>;
}

export function inspectJobFeatureDirectory(
  jobId: string,
  baseDir: string = DEFAULT_FEATURES_DIR
): JobFeatureDirectoryInspection {
  const resolvedBase = path.resolve(baseDir);
  const jobDir = path.resolve(resolvedBase, sanitizePathSegment(jobId));
  const validBySampleId = new Map<string, PersistedFeatureRecord>();
  const corruptFiles: Array<{ filename: string; sample_id_guess: string; reason: string }> = [];

  // 1. Load consolidated bundle first (if present)
  const bundleResult = readFeatureBundleMap(jobId, baseDir);
  for (const [sid, rec] of bundleResult.records.entries()) {
    validBySampleId.set(sid, rec);
  }
  corruptFiles.push(...bundleResult.corruptEntries);

  // 2. Also scan legacy per-sample JSON directory (if present)
  if (jobDir.startsWith(resolvedBase + path.sep) && fs.existsSync(jobDir)) {
    const files = fs.readdirSync(jobDir).filter((f) => f.endsWith('.json') && !f.includes('.tmp.'));
    for (const file of files) {
      const full = path.resolve(jobDir, file);
      if (!full.startsWith(jobDir + path.sep)) continue;
      const sampleGuess = file.replace(/\.json$/i, '');
      try {
        const parsed = JSON.parse(fs.readFileSync(full, 'utf8'));
        const check = validatePersistedFeatureRecord(parsed);
        if (check.valid) {
          const rec = parsed as PersistedFeatureRecord;
          if (!validBySampleId.has(rec.sample_id)) {
            validBySampleId.set(rec.sample_id, rec);
          }
        } else {
          corruptFiles.push({
            filename: file,
            sample_id_guess: typeof parsed?.sample_id === 'string' ? parsed.sample_id : sampleGuess,
            reason: check.reason || 'Schema validation failed.',
          });
        }
      } catch (err: any) {
        corruptFiles.push({
          filename: file,
          sample_id_guess: sampleGuess,
          reason: err?.message || 'Malformed JSON.',
        });
      }
    }
  }

  const validRecords = Array.from(validBySampleId.values()).sort((a, b) =>
    a.sample_id.localeCompare(b.sample_id)
  );
  return { validRecords, validBySampleId, corruptFiles };
}

export function loadJobFeatureRecords(
  jobId: string,
  baseDir: string = DEFAULT_FEATURES_DIR
): PersistedFeatureRecord[] {
  return inspectJobFeatureDirectory(jobId, baseDir).validRecords;
}

/**
 * Computes readiness counts across the model hierarchy M1–M7 under ST or SCT,
 * strictly tracking paired cohort overlap between M4 (B only) and M6 (B + R).
 */
export function computeTrainingReadinessReport(
  records: PersistedFeatureRecord[],
  configId: FeatureConfigurationId
): TrainingReadinessReport {
  const stCount = records.filter((r) => r.eligibility.st_eligible).length;
  const sctCount = records.filter((r) => r.eligibility.sct_eligible).length;
  const activeCount = records.filter((r) => r.eligibility.active_config_eligible).length;

  const ineligibleBreakdown: Record<string, number> = {};
  for (const r of records) {
    if (!r.eligibility.active_config_eligible) {
      const reason = r.eligibility.exclusion_reason || 'UNSPECIFIED_INELIGIBLE';
      ineligibleBreakdown[reason] = (ineligibleBreakdown[reason] || 0) + 1;
    }
  }

  const splitBreakdown = {
    train: { total: 0, eligible: 0, positive: 0, negative: 0 },
    validation: { total: 0, eligible: 0, positive: 0, negative: 0 },
    test: { total: 0, eligible: 0, positive: 0, negative: 0 },
    unassigned: { total: 0, eligible: 0, positive: 0, negative: 0 },
  };

  for (const r of records) {
    const bucket = splitBreakdown[r.split_assignment];
    bucket.total++;
    if (r.eligibility.active_config_eligible) {
      bucket.eligible++;
      if (r.target_label === 1) bucket.positive++;
      else if (r.target_label === 0) bucket.negative++;
    }
  }

  const hasAll = (r: PersistedFeatureRecord, cols: string[]): boolean => {
    if (r.target_label !== 0 && r.target_label !== 1) return false;
    return cols.every((c) => {
      const val = c.startsWith('B_') ? r.predictors_B[c] : r.predictors_R[c];
      return typeof val === 'number' && Number.isFinite(val);
    });
  };

  const sOnlyCols = ST_B_COLUMNS.filter((c) => c.startsWith('B_semantic_'));
  const tOnlyCols = ST_B_COLUMNS.filter((c) => c.startsWith('B_structural_'));
  const cOnlyCols = SCT_B_COLUMNS.filter((c) => c.startsWith('B_confidence_'));
  const activeBCols = configId === 'sct' ? SCT_B_COLUMNS : ST_B_COLUMNS;
  const activeRCols = configId === 'sct' ? SCT_R_COLUMNS : ST_R_COLUMNS;

  const evalSpec = (
    model_id: string,
    description: string,
    reqConfig: FeatureConfigurationId,
    requiredColumns: string[]
  ): ModelReadinessRow => {
    const matching = records.filter((r) => {
      if (reqConfig === 'sct' && !r.features.confidence_available) return false;
      return hasAll(r, requiredColumns);
    });
    const gSet = new Set(matching.map((m) => m.group_id));
    const splits = { train: 0, validation: 0, test: 0, unassigned: 0 };
    for (const m of matching) splits[m.split_assignment]++;

    const ready = matching.length > 0 && gSet.size >= 3;
    const blocking =
      matching.length === 0
        ? reqConfig === 'sct'
          ? '0 samples contain genuine token confidence log-probabilities.'
          : '0 samples have complete finite values for all required predictors.'
        : gSet.size < 3
        ? `Insufficient distinct groups (${gSet.size}; min 3 required for grouped evaluation).`
        : null;

    return {
      model_id,
      description,
      config_required: reqConfig,
      required_columns: requiredColumns,
      eligible_samples: matching.length,
      eligible_groups: gSet.size,
      split_counts: splits,
      ready_for_training: ready,
      blocking_reason: blocking,
    };
  };

  const m4Cols = [...activeBCols];
  const m6Cols = [...activeBCols, ...activeRCols];

  const m4Row = evalSpec(
    configId === 'sct' ? 'M4-SCT' : 'M4-ST',
    configId === 'sct' ? 'B(S, C, T) Marginal Baseline' : 'B(S, T) Reduced Marginal Baseline',
    configId,
    m4Cols
  );
  const m6Row = evalSpec(
    configId === 'sct' ? 'M6-SCT' : 'M6-ST',
    configId === 'sct' ? 'B(S, C, T) + R_SCT Full Cross-Signal' : 'B(S, T) + R_ST Confidence-Free Relational',
    configId,
    m6Cols
  );

  const models: ModelReadinessRow[] = [
    evalSpec('M1-C', 'Confidence Marginals Only B(C)', 'sct', cOnlyCols),
    evalSpec('M2-S', 'Semantic Marginals Only B(S)', configId, sOnlyCols),
    evalSpec('M3-T', 'Structural Marginals Only B(T)', configId, tOnlyCols),
    m4Row,
    evalSpec(configId === 'sct' ? 'M5-SCT' : 'M5-ST', 'Relational Features Only R', configId, activeRCols),
    m6Row,
    evalSpec(
      configId === 'sct' ? 'M7-SCT' : 'M7-ST',
      'B + R + Calibrated Classifier',
      configId,
      m6Cols
    ),
  ];

  // Paired overlap strictly filters to samples eligible for BOTH M4 and M6
  const m4EligibleIds = new Set(records.filter((r) => hasAll(r, m4Cols)).map((r) => r.sample_id));
  const pairedRecords = records.filter(
    (r) => m4EligibleIds.has(r.sample_id) && hasAll(r, m6Cols) && (configId === 'st' || r.features.confidence_available)
  );
  const pairedGroups = new Set(pairedRecords.map((r) => r.group_id));

  return {
    generated_at: new Date().toISOString(),
    feature_config_id: configId,
    total_processed_records: records.length,
    st_eligible_count: stCount,
    sct_eligible_count: sctCount,
    active_config_eligible_count: activeCount,
    ineligible_count: records.length - activeCount,
    ineligible_breakdown: ineligibleBreakdown,
    split_breakdown: splitBreakdown,
    models,
    paired_cohort_m4_vs_m6: {
      config_id: configId,
      m4_eligible_count: m4Row.eligible_samples,
      m6_eligible_count: m6Row.eligible_samples,
      paired_overlap_count: pairedRecords.length,
      paired_overlap_groups: pairedGroups.size,
      paired_sample_ids: pairedRecords.map((r) => r.sample_id),
      strict_identical_cohort: pairedRecords.length === m6Row.eligible_samples && pairedRecords.length > 0,
    },
  };
}

/**
 * Exports clean JSONL research feature matrix (preserving null values explicitly, never coercing to 0).
 */
export function exportJobFeaturesJsonl(records: PersistedFeatureRecord[]): string {
  return records
    .map((r) =>
      JSON.stringify({
        research_schema_version: r.research_schema_version,
        sample_id: r.sample_id,
        group_id: r.group_id,
        dataset_id: r.dataset_id,
        dataset_version: r.dataset_version,
        origin_type: r.origin_type,
        is_demo_synthetic: r.is_demo_synthetic,
        split_assignment: r.split_assignment,
        target_label: r.target_label,
        feature_config_id: r.feature_config_id,
        embedding_model: r.embedding_model,
        relational_lambda: r.relational_lambda,
        feature_fingerprint: r.feature_fingerprint,
        eligibility: r.eligibility,
        predictors_B: r.predictors_B,
        predictors_R: r.predictors_R,
        missing_value_mask: r.missing_value_mask,
      })
    )
    .join('\n');
}

/**
 * Exports RFC-4180 CSV feature matrix with metadata, target label, predictor B, predictor R,
 * and missingness columns clearly separated. Nulls render as empty cells (never "0").
 */
export function exportJobFeaturesCsv(
  records: PersistedFeatureRecord[],
  configId: FeatureConfigurationId
): string {
  const cols = getPredictorColumnsForConfig(configId);
  const metaHeaders = [
    'sample_id',
    'group_id',
    'dataset_id',
    'origin_type',
    'is_demo_synthetic',
    'split_assignment',
    'target_label',
    'feature_config_id',
    'embedding_model',
    'relational_lambda',
    'active_config_eligible',
    'exclusion_reason',
    'feature_fingerprint',
  ];
  const maskHeaders = cols.all_predictors.map((c) => `missing__${c}`);
  const headers = [...metaHeaders, ...cols.b_columns, ...cols.r_columns, ...maskHeaders];

  const esc = (v: unknown): string => {
    if (v === null || v === undefined) return '';
    const s = String(v);
    if (s.includes(',') || s.includes('"') || s.includes('\n')) {
      return `"${s.replace(/"/g, '""')}"`;
    }
    return s;
  };

  const lines = [headers.join(',')];
  for (const r of records) {
    const metaVals = [
      r.sample_id,
      r.group_id,
      r.dataset_id,
      r.origin_type,
      r.is_demo_synthetic,
      r.split_assignment,
      r.target_label,
      r.feature_config_id,
      r.embedding_model,
      r.relational_lambda,
      r.eligibility.active_config_eligible,
      r.eligibility.exclusion_reason,
      r.feature_fingerprint,
    ].map(esc);

    const bVals = cols.b_columns.map((c) => {
      const val = r.predictors_B[c];
      return val === null || val === undefined ? '' : String(val);
    });
    const rVals = cols.r_columns.map((c) => {
      const val = r.predictors_R[c];
      return val === null || val === undefined ? '' : String(val);
    });
    const mVals = cols.all_predictors.map((c) => (r.missing_value_mask[c] ? '1' : '0'));

    lines.push([...metaVals, ...bVals, ...rVals, ...mVals].join(','));
  }

  return lines.join('\n');
}
