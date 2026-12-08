/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Structural Dynamics Signal Extractor (T_t)
 * Extracts deterministic linguistic and syntactic complexity proxies per sentence unit.
 *
 * IMPORTANT SCIENTIFIC CAVEAT:
 * Structural complexity, entity frequency, and syntactic metrics are heuristic proxies.
 * They DO NOT constitute evidence of factual correctness or truth.
 */

import { SentenceUnit, StructuralSignalValue } from '../types.ts';

/**
 * Extracts structural dynamics features for a given sentence unit.
 * Safe against zero-length texts or single-word phrases.
 */
export function extractUnitStructural(unit: SentenceUnit): StructuralSignalValue {
  const text = unit.text || '';
  const charCount = text.length;

  // Extract word tokens: alphanumeric sequences including internal hyphens or apostrophes
  const words = text.match(/\b[\w'-]+\b/g) || [];
  const wordCount = words.length;
  const safeWordDenom = Math.max(wordCount, 1);
  const safeCharDenom = Math.max(charCount, 1);

  // Numeric tokens: integers, decimals, percentages, dates
  const numericMatches = text.match(/\b\d+(?:[.,]\d+)?%?\b/g) || [];
  const numericTokenCount = numericMatches.length;
  const numericDensity = numericTokenCount / safeWordDenom;

  // Heuristic entity-like spans: capitalized words/phrases (excluding sentence-initial token)
  // Note: This is an observable syntactic heuristic, NOT a verified NER model.
  const entityMatches: string[] = [];
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    // Check if capitalized
    if (/^[A-Z][a-z]+/.test(w)) {
      // If first word of sentence, only treat as entity if followed by another capitalized word or matches acronym
      if (i === 0) {
        if (words.length > 1 && /^[A-Z][a-z]+/.test(words[1])) {
          entityMatches.push(w);
        }
      } else {
        entityMatches.push(w);
      }
    }
  }
  const entityLikeDensity = entityMatches.length / safeWordDenom;

  // Vocabulary repetition: 1 - (unique_words / total_words)
  const uniqueWords = new Set(words.map((w) => w.toLowerCase()));
  const repetition = wordCount > 0 ? 1.0 - uniqueWords.size / wordCount : 0.0;

  // Punctuation density: count of non-alphanumeric, non-whitespace characters
  const punctuationMatches = text.match(/[.,\/#!$%\^&\*;:{}=\-_`~()?"'\[\]]/g) || [];
  const punctuationDensity = punctuationMatches.length / safeCharDenom;

  // Raw composite metric as specified in the original research specification:
  // (entities + numbers) / wordCount + repetition
  const rawMetricComposite =
    (entityMatches.length + numericTokenCount) / safeWordDenom + repetition;

  return {
    char_count: charCount,
    word_count: wordCount,
    numeric_token_density: parseFloat(numericDensity.toFixed(4)),
    entity_like_density: parseFloat(entityLikeDensity.toFixed(4)),
    vocabulary_repetition: parseFloat(repetition.toFixed(4)),
    punctuation_density: parseFloat(punctuationDensity.toFixed(4)),
    raw_metric_composite: parseFloat(rawMetricComposite.toFixed(4)),
  };
}

/**
 * Extracts structural signals for an ordered sequence of sentence units.
 */
export function extractStructuralDynamics(units: SentenceUnit[]): StructuralSignalValue[] {
  return units.map(extractUnitStructural);
}
