/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Server-side Gemini API credential initialization helper.
 * Resolves configured environment secrets without ever logging or exposing values.
 */

const CANDIDATE_GEMINI_KEY_VARS = [
  'GEMINI_API_KEY',
  'GEMINI_API_KEY1',
  'GOOGLE_API_KEY',
  'API_KEY',
] as const;

const PLACEHOLDER_VALUES = new Set(['MY_GEMINI_API_KEY', 'YOUR_API_KEY', 'REPLACE_ME']);

/**
 * Resolves an explicit API key override or the first non-empty, non-placeholder
 * Gemini API secret configured in the server environment.
 */
export function resolveServerGeminiApiKey(explicitApiKey?: string): string | null {
  if (typeof explicitApiKey === 'string' && explicitApiKey.trim().length > 0) {
    return explicitApiKey.trim();
  }
  for (const envName of CANDIDATE_GEMINI_KEY_VARS) {
    const raw = process.env[envName];
    if (typeof raw === 'string') {
      const trimmed = raw.trim();
      if (trimmed.length > 0 && !PLACEHOLDER_VALUES.has(trimmed)) {
        return trimmed;
      }
    }
  }
  return null;
}

/**
 * Normalizes process.env.GEMINI_API_KEY at server startup when a configured
 * AI Studio secret alias (e.g., GEMINI_API_KEY1) is present.
 */
export function initializeServerGeminiCredentials(): boolean {
  const key = resolveServerGeminiApiKey();
  if (key && !process.env.GEMINI_API_KEY?.trim()) {
    process.env.GEMINI_API_KEY = key;
  }
  return Boolean(key);
}
