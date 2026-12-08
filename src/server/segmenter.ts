/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Deterministic Sentence Segmenter
 * Splits generated LLM response into ordered sentence units with character offsets.
 * Strictly local, rule-governed, deterministic; does not query an LLM or alter response text.
 */

import { SentenceUnit } from './types.ts';

// Known abbreviations and honorifics where a trailing period does not terminate a sentence.
const KNOWN_ABBREVIATIONS = new Set([
  'mr', 'mrs', 'ms', 'dr', 'prof', 'sr', 'jr', 'gen', 'rep', 'sen', 'st',
  'vs', 'v', 'etc', 'al', 'eg', 'ie', 'no', 'fig', 'inc', 'ltd', 'co', 'dept',
  'jan', 'feb', 'mar', 'apr', 'jun', 'jul', 'aug', 'sep', 'sept', 'oct', 'nov', 'dec'
]);

/**
 * Deterministically segments text into ordered sentence units.
 * Returns an array of SentenceUnit records with exact substring preservation.
 */
export function segmentResponse(rawText: string): SentenceUnit[] {
  if (!rawText || !rawText.trim()) {
    return [];
  }

  const units: SentenceUnit[] = [];
  const text = rawText;
  const n = text.length;

  let unitIndex = 0;
  let startIdx = 0;

  // Advance past initial whitespace
  while (startIdx < n && /\s/.test(text[startIdx])) {
    startIdx++;
  }

  let i = startIdx;
  while (i < n) {
    const char = text[i];
    let isBoundary = false;
    let boundaryEnd = i + 1;
    let uncertainWarning: string | undefined = undefined;

    // Check for double newline (paragraph boundary)
    if (char === '\n' && i + 1 < n && text[i + 1] === '\n') {
      isBoundary = true;
      boundaryEnd = i;
    }
    // Check for sentence-ending punctuation: '.', '!', '?'
    else if (char === '.' || char === '!' || char === '?') {
      // Check for ellipsis (...)
      if (char === '.' && i + 2 < n && text[i + 1] === '.' && text[i + 2] === '.') {
        // Skip through the ellipsis dots
        let dotIdx = i;
        while (dotIdx < n && text[dotIdx] === '.') {
          dotIdx++;
        }
        // If followed by space and uppercase letter, or end of text, treat as sentence end
        if (dotIdx >= n || /\s/.test(text[dotIdx])) {
          isBoundary = true;
          boundaryEnd = dotIdx;
          i = dotIdx - 1;
        }
      } else if (char === '.') {
        // Inspect preceding token to check for numbers or abbreviations
        const prefix = text.slice(startIdx, i);
        const lastWordMatch = prefix.match(/([A-Za-z0-9_]+)$/);
        const lastWord = lastWordMatch ? lastWordMatch[1] : '';

        // Check if part of a number (e.g., 3.14 or 1.5)
        const isNumeric = /^\d+$/.test(lastWord) && i + 1 < n && /^\d/.test(text[i + 1]);

        // Check if acronym or initial (e.g., U.S. or J.K.)
        const isSingleInitial = /^[A-Z]$/.test(lastWord);
        const isAcronym = /^[A-Z](?:\.[A-Z])+$/.test(text.slice(Math.max(0, i - 4), i));

        // Check known abbreviations
        const isAbbreviation = KNOWN_ABBREVIATIONS.has(lastWord.toLowerCase());

        if (isNumeric || isAbbreviation || isSingleInitial || isAcronym) {
          // Not a sentence boundary
          isBoundary = false;
        } else {
          // Check following characters: must be whitespace or end of string
          if (i + 1 >= n) {
            isBoundary = true;
            boundaryEnd = n;
          } else if (/\s/.test(text[i + 1]) || /['"”’)]/.test(text[i + 1])) {
            let nextCharIdx = i + 1;
            // Include trailing quote or bracket if attached
            while (nextCharIdx < n && /['"”’)]/.test(text[nextCharIdx])) {
              nextCharIdx++;
            }
            if (nextCharIdx >= n || /\s/.test(text[nextCharIdx])) {
              isBoundary = true;
              boundaryEnd = nextCharIdx;
            }
          }
        }
      } else {
        // '!' or '?'
        if (i + 1 >= n) {
          isBoundary = true;
          boundaryEnd = n;
        } else if (/\s/.test(text[i + 1]) || /['"”’)]/.test(text[i + 1])) {
          let nextCharIdx = i + 1;
          while (nextCharIdx < n && /['"”’)]/.test(text[nextCharIdx])) {
            nextCharIdx++;
          }
          if (nextCharIdx >= n || /\s/.test(text[nextCharIdx])) {
            isBoundary = true;
            boundaryEnd = nextCharIdx;
          }
        }
      }
    }

    if (isBoundary) {
      const sentenceText = text.slice(startIdx, boundaryEnd).trim();
      if (sentenceText.length > 0) {
        const words = sentenceText.match(/\b[\w'-]+\b/g) || [];
        
        // Check for boundary uncertainty heuristic
        if (words.length <= 2 && !/[.!?]$/.test(sentenceText)) {
          uncertainWarning = 'Short phrase boundary without terminating punctuation.';
        }

        units.push({
          unit_index: unitIndex++,
          text: sentenceText,
          char_start: startIdx,
          char_end: startIdx + sentenceText.length,
          word_count: words.length,
          uncertain_boundary_warning: uncertainWarning,
        });
      }

      // Advance startIdx past whitespace for next unit
      startIdx = boundaryEnd;
      while (startIdx < n && /\s/.test(text[startIdx])) {
        startIdx++;
      }
      i = startIdx;
      continue;
    }

    i++;
  }

  // Handle remaining text at end
  if (startIdx < n) {
    const remainingText = text.slice(startIdx).trim();
    if (remainingText.length > 0) {
      const words = remainingText.match(/\b[\w'-]+\b/g) || [];
      const hasTerminator = /[.!?]$/.test(remainingText);
      units.push({
        unit_index: unitIndex++,
        text: remainingText,
        char_start: startIdx,
        char_end: startIdx + remainingText.length,
        word_count: words.length,
        uncertain_boundary_warning: !hasTerminator
          ? 'Final sentence unit lacks terminal punctuation.'
          : undefined,
      });
    }
  }

  return units;
}
