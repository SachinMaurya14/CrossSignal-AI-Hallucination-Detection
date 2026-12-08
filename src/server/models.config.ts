/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Central Model Configuration & Runtime Capability Registry
 * Defines allowlisted models, default configurations, and live-observed capabilities.
 *
 * SCIENTIFIC INTEGRITY POLICY:
 * - Static registry entries MUST NOT be misrepresented as live-verified capabilities.
 * - `verifiedInEnvironment` is strictly true ONLY when verified in the current server process.
 * - Historical disk observations preserve timestamps separately via `observationScope: 'historical'`.
 */

import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
export const DEFAULT_CAPABILITY_CACHE_PATH = path.resolve(
  __dirname,
  '../../data/runtime/model_capabilities.json'
);

export type CapabilityState =
  | 'unverified'
  | 'supported'
  | 'unsupported'
  | 'quota_blocked'
  | 'unavailable';

export type ObservationScope = 'unverified' | 'historical' | 'current_process';

export interface ModelDescriptor {
  id: string;
  name: string;
  description: string;
  type: 'generation' | 'embedding';
  supportsLogprobs: boolean | null;
  logprobsStatus: CapabilityState;
  generationStatus: CapabilityState;
  recommended: boolean;
  verifiedInEnvironment: boolean;
  observationScope: ObservationScope;
  lastProbedAt: string | null;
  historicalProbedAt: string | null;
  probeNotes: string | null;
}

export const DEFAULT_GENERATION_MODEL = 'gemini-3.5-flash';
export const DEFAULT_EMBEDDING_MODEL = 'gemini-embedding-2';

const BASE_GENERATION_MODELS: ModelDescriptor[] = [
  {
    id: 'gemini-3.5-flash',
    name: 'Gemini 3.5 Flash',
    description: 'Live-verified general-purpose Gemini 3.5 Flash generation model.',
    type: 'generation',
    supportsLogprobs: null,
    logprobsStatus: 'unverified',
    generationStatus: 'unverified',
    recommended: true,
    verifiedInEnvironment: false,
    observationScope: 'unverified',
    lastProbedAt: null,
    historicalProbedAt: null,
    probeNotes: 'Capability not yet probed in this server process.',
  },
  {
    id: 'gemini-3.5-flash-lite',
    name: 'Gemini 3.5 Flash Lite',
    description: 'Lightweight Gemini 3.5 Flash-Lite generation model.',
    type: 'generation',
    supportsLogprobs: null,
    logprobsStatus: 'unverified',
    generationStatus: 'unverified',
    recommended: false,
    verifiedInEnvironment: false,
    observationScope: 'unverified',
    lastProbedAt: null,
    historicalProbedAt: null,
    probeNotes: 'Capability not yet probed in this server process.',
  },
  {
    id: 'gemini-4-hydrogen',
    name: 'Gemini 4 Hydrogen (Flash)',
    description: 'Gemini 4 Flash generation model.',
    type: 'generation',
    supportsLogprobs: null,
    logprobsStatus: 'unverified',
    generationStatus: 'unverified',
    recommended: false,
    verifiedInEnvironment: false,
    observationScope: 'unverified',
    lastProbedAt: null,
    historicalProbedAt: null,
    probeNotes: 'Capability not yet probed in this server process.',
  },
  {
    id: 'gemini-3.1-flash-lite',
    name: 'Gemini 3.1 Flash Lite',
    description: 'Lightweight high-throughput generation model.',
    type: 'generation',
    supportsLogprobs: null,
    logprobsStatus: 'unverified',
    generationStatus: 'unverified',
    recommended: false,
    verifiedInEnvironment: false,
    observationScope: 'unverified',
    lastProbedAt: null,
    historicalProbedAt: null,
    probeNotes: 'Capability not yet probed in this server process.',
  },
  {
    id: 'gemini-3.8-flash',
    name: 'Gemini 3.8 Flash',
    description: 'Gemini 3.8 Flash generation model. Capability reflects live observations.',
    type: 'generation',
    supportsLogprobs: null,
    logprobsStatus: 'unverified',
    generationStatus: 'unverified',
    recommended: false,
    verifiedInEnvironment: false,
    observationScope: 'unverified',
    lastProbedAt: null,
    historicalProbedAt: null,
    probeNotes: 'Capability not yet probed in this server process.',
  },
  {
    id: 'gemini-3.1-pro-preview',
    name: 'Gemini 3.1 Pro (Preview)',
    description: 'Advanced reasoning generation model (requires billing-enabled quota).',
    type: 'generation',
    supportsLogprobs: null,
    logprobsStatus: 'unverified',
    generationStatus: 'unverified',
    recommended: false,
    verifiedInEnvironment: false,
    observationScope: 'unverified',
    lastProbedAt: null,
    historicalProbedAt: null,
    probeNotes: 'Capability not yet probed in this server process.',
  },
];

const BASE_EMBEDDING_MODELS: ModelDescriptor[] = [
  {
    id: 'gemini-embedding-2',
    name: 'Gemini Embedding 2',
    description: 'Text/multimodal embedding model for sentence displacement (S_t).',
    type: 'embedding',
    supportsLogprobs: false,
    logprobsStatus: 'unsupported',
    generationStatus: 'unverified',
    recommended: true,
    verifiedInEnvironment: false,
    observationScope: 'unverified',
    lastProbedAt: null,
    historicalProbedAt: null,
    probeNotes: 'Capability not yet probed in this server process.',
  },
  {
    id: 'gemini-embedding-2-preview',
    name: 'Gemini Embedding 2 (Preview)',
    description: 'Preview variant of Gemini Embedding 2.',
    type: 'embedding',
    supportsLogprobs: false,
    logprobsStatus: 'unsupported',
    generationStatus: 'unverified',
    recommended: false,
    verifiedInEnvironment: false,
    observationScope: 'unverified',
    lastProbedAt: null,
    historicalProbedAt: null,
    probeNotes: 'Capability not yet probed in this server process.',
  },
];

export const SUPPORTED_GENERATION_MODELS: ModelDescriptor[] = BASE_GENERATION_MODELS;
export const SUPPORTED_EMBEDDING_MODELS: ModelDescriptor[] = BASE_EMBEDDING_MODELS;

export const ALLOWED_GENERATION_MODEL_IDS = new Set(
  SUPPORTED_GENERATION_MODELS.map((m) => m.id)
);

export const ALLOWED_EMBEDDING_MODEL_IDS = new Set(
  SUPPORTED_EMBEDDING_MODELS.map((m) => m.id)
);

interface RuntimeCapabilityObservation {
  supportsLogprobs?: boolean | null;
  logprobsStatus?: CapabilityState;
  generationStatus?: CapabilityState;
  verifiedInEnvironment?: boolean;
  observationScope: ObservationScope;
  lastProbedAt: string | null;
  historicalProbedAt: string | null;
  probeNotes?: string | null;
}

const runtimeObservations = new Map<string, RuntimeCapabilityObservation>();
let loadedHistoricalFromDisk = false;

function writeCapabilityCacheAtomic(cachePath: string, payload: Record<string, RuntimeCapabilityObservation>): void {
  try {
    const dir = path.dirname(cachePath);
    fs.mkdirSync(dir, { recursive: true });
    const tmpPath = `${cachePath}.tmp.${process.pid}.${crypto.randomBytes(4).toString('hex')}`;
    fs.writeFileSync(tmpPath, JSON.stringify(payload, null, 2), 'utf8');
    fs.renameSync(tmpPath, cachePath);
  } catch {
    // Non-fatal in read-only test sandboxes
  }
}

function ensureHistoricalCapabilitiesLoaded(cachePath: string = DEFAULT_CAPABILITY_CACHE_PATH): void {
  if (loadedHistoricalFromDisk) return;
  loadedHistoricalFromDisk = true;
  try {
    if (!fs.existsSync(cachePath)) return;
    const raw = JSON.parse(fs.readFileSync(cachePath, 'utf8')) as Record<string, any>;
    if (!raw || typeof raw !== 'object') return;
    for (const [modelId, entry] of Object.entries(raw)) {
      if (!entry || typeof entry !== 'object') continue;
      if (runtimeObservations.has(modelId)) continue;
      const histTs =
        typeof entry.lastProbedAt === 'string'
          ? entry.lastProbedAt
          : typeof entry.historicalProbedAt === 'string'
          ? entry.historicalProbedAt
          : null;
      const cleanedHistoricalNote =
        typeof entry.probeNotes === 'string'
          ? entry.probeNotes.replace(/^(?:\[Historical [^\]]+\]\s*)+/, '').trim()
          : '';
      // Preserve historical timestamp & rejected logprob knowledge while keeping
      // current-process verification strictly false until observed in this process.
      runtimeObservations.set(modelId, {
        supportsLogprobs:
          typeof entry.supportsLogprobs === 'boolean' ? entry.supportsLogprobs : null,
        logprobsStatus:
          entry.logprobsStatus === 'unsupported'
            ? 'unsupported'
            : entry.logprobsStatus === 'unavailable'
            ? 'unavailable'
            : 'unverified',
        generationStatus: 'unverified',
        verifiedInEnvironment: false,
        observationScope: histTs ? 'historical' : 'unverified',
        lastProbedAt: null,
        historicalProbedAt: histTs,
        probeNotes: histTs
          ? `[Historical ${histTs}] ${cleanedHistoricalNote || 'Previously observed.'}`
          : cleanedHistoricalNote || null,
      });
    }
  } catch {
    // Ignore corrupt historical file
  }
}

export function resetCapabilityObservationsForTests(): void {
  runtimeObservations.clear();
  loadedHistoricalFromDisk = true;
}

export function recordModelCapabilityObservation(
  modelId: string,
  obs: {
    supportsLogprobs?: boolean | null;
    logprobsStatus?: CapabilityState;
    generationStatus?: CapabilityState;
    verifiedInEnvironment?: boolean;
    probeNotes?: string | null;
  },
  options?: { persist?: boolean; cachePath?: string }
): void {
  ensureHistoricalCapabilitiesLoaded(options?.cachePath);
  const prev = runtimeObservations.get(modelId);
  const now = new Date().toISOString();
  const next: RuntimeCapabilityObservation = {
    supportsLogprobs:
      obs.supportsLogprobs !== undefined ? obs.supportsLogprobs : prev?.supportsLogprobs ?? null,
    logprobsStatus: obs.logprobsStatus ?? prev?.logprobsStatus ?? 'unverified',
    generationStatus: obs.generationStatus ?? prev?.generationStatus ?? 'unverified',
    verifiedInEnvironment:
      obs.verifiedInEnvironment !== undefined
        ? obs.verifiedInEnvironment
        : prev?.verifiedInEnvironment ?? false,
    observationScope: 'current_process',
    lastProbedAt: now,
    historicalProbedAt: prev?.historicalProbedAt ?? prev?.lastProbedAt ?? null,
    probeNotes: obs.probeNotes !== undefined ? obs.probeNotes : prev?.probeNotes ?? null,
  };
  runtimeObservations.set(modelId, next);

  if (options?.persist !== false) {
    const out: Record<string, RuntimeCapabilityObservation> = {};
    for (const [k, v] of runtimeObservations.entries()) {
      out[k] = v;
    }
    writeCapabilityCacheAtomic(options?.cachePath || DEFAULT_CAPABILITY_CACHE_PATH, out);
  }
}

export function getEffectiveModelsSnapshot(): {
  default_generation_model: string;
  effective_default_generation_model: string;
  default_embedding_model: string;
  generation_models: ModelDescriptor[];
  embedding_models: ModelDescriptor[];
  any_configured_model_supports_logprobs: boolean;
} {
  ensureHistoricalCapabilitiesLoaded();

  const merge = (list: ModelDescriptor[]): ModelDescriptor[] =>
    list.map((m) => {
      const obs = runtimeObservations.get(m.id);
      if (!obs) return { ...m };
      return {
        ...m,
        supportsLogprobs:
          obs.supportsLogprobs !== undefined ? obs.supportsLogprobs : m.supportsLogprobs,
        logprobsStatus: obs.logprobsStatus ?? m.logprobsStatus,
        generationStatus: obs.generationStatus ?? m.generationStatus,
        verifiedInEnvironment: obs.verifiedInEnvironment ?? m.verifiedInEnvironment,
        observationScope: obs.observationScope ?? m.observationScope,
        lastProbedAt: obs.lastProbedAt,
        historicalProbedAt: obs.historicalProbedAt,
        probeNotes: obs.probeNotes ?? m.probeNotes,
      };
    });

  const generation_models = merge(SUPPORTED_GENERATION_MODELS);
  const embedding_models = merge(SUPPORTED_EMBEDDING_MODELS);

  // Select preferred default generation model based on live or historical verification:
  // 1. Prefer a model verified supported in the current process (following preferredOrder).
  // 2. Otherwise, if DEFAULT_GENERATION_MODEL is unverified, prefer a historically verified
  //    responsive generation provider (e.g. gemini-4-hydrogen) without falsifying
  //    current-process verifiedInEnvironment flags.
  const preferredOrder = [
    'gemini-3.5-flash',
    'gemini-3.5-flash-lite',
    'gemini-4-hydrogen',
    'gemini-3.1-flash-lite',
    'gemini-3.8-flash',
    'gemini-3.1-pro-preview',
  ];
  const defaultEntry = generation_models.find((m) => m.id === DEFAULT_GENERATION_MODEL);
  let effectiveDefault = DEFAULT_GENERATION_MODEL;

  const currentVerified = preferredOrder
    .map((id) => generation_models.find((m) => m.id === id))
    .find((m) => m?.verifiedInEnvironment && m.generationStatus === 'supported');

  if (currentVerified) {
    effectiveDefault = currentVerified.id;
  } else if (!(defaultEntry?.verifiedInEnvironment && defaultEntry.generationStatus === 'supported')) {
    const historicallyVerified = preferredOrder
      .map((id) => generation_models.find((m) => m.id === id))
      .find(
        (m) =>
          m?.observationScope === 'historical' &&
          m.historicalProbedAt !== null &&
          typeof m.probeNotes === 'string' &&
          /verified/i.test(m.probeNotes) &&
          !/404|quota|failed|high demand|model unavailable/i.test(m.probeNotes)
      );
    if (historicallyVerified) {
      effectiveDefault = historicallyVerified.id;
    }
  }

  return {
    default_generation_model: DEFAULT_GENERATION_MODEL,
    effective_default_generation_model: effectiveDefault,
    default_embedding_model: DEFAULT_EMBEDDING_MODEL,
    generation_models,
    embedding_models,
    any_configured_model_supports_logprobs: generation_models.some(
      (m) => m.supportsLogprobs === true
    ),
  };
}
