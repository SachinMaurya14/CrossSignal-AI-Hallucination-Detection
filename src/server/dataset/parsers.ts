/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Multi-Format Dataset Parser (CSV, JSON, JSONL)
 * Stateful RFC-4180 CSV parsing supporting quoted fields, escaped quotes,
 * embedded commas, and embedded multiline newlines inside quoted strings.
 */

export const MAX_RAW_TEXT_SIZE_BYTES = 20 * 1024 * 1024; // 20 MB ceiling
export const MAX_RECORDS_LIMIT = 50000;

export interface ParsedDatasetInput {
  format: 'csv' | 'json' | 'jsonl';
  fields: string[];
  rows: Record<string, unknown>[];
  total_rows: number;
  malformed_rows_count: number;
  warnings: string[];
}

/**
 * Detects delimiter from the first unquoted header line.
 */
function detectCsvDelimiter(text: string): string {
  let inQuotes = false;
  let firstLine = '';
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === '"') {
      inQuotes = !inQuotes;
    } else if ((ch === '\n' || ch === '\r') && !inQuotes) {
      break;
    }
    firstLine += ch;
  }
  if (firstLine.includes('\t') && !firstLine.includes(',')) return '\t';
  if (firstLine.includes(';') && !firstLine.includes(',')) return ';';
  return ',';
}

/**
 * Parses full CSV text as a 2D table of fields, strictly respecting
 * embedded commas, escaped quotes (""), and newlines inside quoted fields.
 */
export function parseCsvTable(text: string, delimiter?: string): string[][] {
  const sep = delimiter || detectCsvDelimiter(text);
  const rows: string[][] = [];
  let currentRow: string[] = [];
  let currentField = '';
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    const nextChar = i + 1 < text.length ? text[i + 1] : '';

    if (char === '"') {
      if (inQuotes && nextChar === '"') {
        currentField += '"';
        i++; // Skip escaped quote
      } else {
        inQuotes = !inQuotes;
      }
    } else if (char === sep && !inQuotes) {
      currentRow.push(currentField);
      currentField = '';
    } else if ((char === '\n' || char === '\r') && !inQuotes) {
      if (char === '\r' && nextChar === '\n') {
        i++; // Consume CRLF pair
      }
      currentRow.push(currentField);
      if (currentRow.some((cell) => cell.trim().length > 0)) {
        rows.push(currentRow);
      }
      currentRow = [];
      currentField = '';
    } else {
      currentField += char;
    }
  }

  // Final field/row if not terminated by newline
  if (currentField.length > 0 || currentRow.length > 0) {
    currentRow.push(currentField);
    if (currentRow.some((cell) => cell.trim().length > 0)) {
      rows.push(currentRow);
    }
  }

  return rows;
}

/**
 * Parses raw CSV text into an array of object records.
 */
export function parseCsv(text: string): {
  fields: string[];
  rows: Record<string, unknown>[];
  malformed_rows_count: number;
  warnings: string[];
} {
  const warnings: string[] = [];
  if (!text || !text.trim()) {
    return { fields: [], rows: [], malformed_rows_count: 0, warnings: ['Empty CSV file.'] };
  }

  const table = parseCsvTable(text);
  if (table.length === 0) {
    return { fields: [], rows: [], malformed_rows_count: 0, warnings: ['Empty CSV file.'] };
  }

  const headers = table[0].map((h) => h.trim());
  const rows: Record<string, unknown>[] = [];
  let malformedCount = 0;

  for (let i = 1; i < table.length; i++) {
    const vals = table[i];
    if (vals.length !== headers.length) {
      malformedCount++;
      if (malformedCount <= 3) {
        warnings.push(`Row ${i + 1} column count mismatch: expected ${headers.length}, found ${vals.length}.`);
      }
      continue;
    }

    const rowObj: Record<string, unknown> = {};
    for (let c = 0; c < headers.length; c++) {
      rowObj[headers[c]] = vals[c].trim();
    }
    rows.push(rowObj);

    if (rows.length >= MAX_RECORDS_LIMIT) {
      warnings.push(`Dataset truncated at maximum limit of ${MAX_RECORDS_LIMIT} records.`);
      break;
    }
  }

  return { fields: headers, rows, malformed_rows_count: malformedCount, warnings };
}

/**
 * Parses JSONL / NDJSON text (one JSON object per line).
 */
export function parseJsonl(text: string): {
  fields: string[];
  rows: Record<string, unknown>[];
  malformed_rows_count: number;
  warnings: string[];
} {
  const warnings: string[] = [];
  const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
  const rows: Record<string, unknown>[] = [];
  const fieldSet = new Set<string>();
  let malformedCount = 0;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;

    try {
      const parsed = JSON.parse(line);
      if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
        malformedCount++;
        continue;
      }
      rows.push(parsed);
      Object.keys(parsed).forEach((k) => fieldSet.add(k));

      if (rows.length >= MAX_RECORDS_LIMIT) {
        warnings.push(`Dataset truncated at maximum limit of ${MAX_RECORDS_LIMIT} records.`);
        break;
      }
    } catch {
      malformedCount++;
      if (malformedCount <= 3) {
        warnings.push(`Line ${i + 1} is not valid JSON.`);
      }
    }
  }

  return { fields: Array.from(fieldSet), rows, malformed_rows_count: malformedCount, warnings };
}

/**
 * Parses JSON text (array of records or wrapped object).
 */
export function parseJson(text: string): {
  fields: string[];
  rows: Record<string, unknown>[];
  malformed_rows_count: number;
  warnings: string[];
} {
  const warnings: string[] = [];
  let parsed: unknown;

  try {
    parsed = JSON.parse(text);
  } catch (err: any) {
    throw new Error(`Invalid JSON syntax: ${err.message}`);
  }

  let arrayRecords: unknown[] = [];
  if (Array.isArray(parsed)) {
    arrayRecords = parsed;
  } else if (parsed && typeof parsed === 'object') {
    const obj = parsed as Record<string, unknown>;
    if (Array.isArray(obj.data)) arrayRecords = obj.data;
    else if (Array.isArray(obj.records)) arrayRecords = obj.records;
    else if (Array.isArray(obj.samples)) arrayRecords = obj.samples;
    else if (Array.isArray(obj.items)) arrayRecords = obj.items;
    else {
      arrayRecords = [obj];
    }
  } else {
    throw new Error('JSON top-level structure must be an array of objects or an object containing an array.');
  }

  const fieldSet = new Set<string>();
  const rows: Record<string, unknown>[] = [];
  let malformedCount = 0;

  for (const item of arrayRecords) {
    if (typeof item !== 'object' || item === null || Array.isArray(item)) {
      malformedCount++;
      continue;
    }
    const rec = item as Record<string, unknown>;
    rows.push(rec);
    Object.keys(rec).forEach((k) => fieldSet.add(k));

    if (rows.length >= MAX_RECORDS_LIMIT) {
      warnings.push(`Dataset truncated at maximum limit of ${MAX_RECORDS_LIMIT} records.`);
      break;
    }
  }

  return { fields: Array.from(fieldSet), rows, malformed_rows_count: malformedCount, warnings };
}

/**
 * Automatically detects dataset format and parses content into structured records.
 */
export function parseDatasetFile(rawText: string, filenameHint?: string): ParsedDatasetInput {
  if (!rawText || !rawText.trim()) {
    throw new Error('Dataset content is empty.');
  }

  const byteLength = Buffer.byteLength(rawText, 'utf8');
  if (byteLength > MAX_RAW_TEXT_SIZE_BYTES) {
    throw new Error(
      `Dataset file size (${(byteLength / 1024 / 1024).toFixed(2)} MB) exceeds the maximum allowed size of 20 MB.`
    );
  }

  const trimmed = rawText.trim();
  const lowerHint = (filenameHint || '').toLowerCase();

  if (lowerHint.endsWith('.jsonl') || lowerHint.endsWith('.ndjson')) {
    const res = parseJsonl(trimmed);
    return { format: 'jsonl', ...res, total_rows: res.rows.length };
  }

  if (lowerHint.endsWith('.json') || trimmed.startsWith('[') || (trimmed.startsWith('{') && trimmed.endsWith('}'))) {
    if (trimmed.startsWith('{') && !trimmed.endsWith('}')) {
      const res = parseJsonl(trimmed);
      return { format: 'jsonl', ...res, total_rows: res.rows.length };
    }
    try {
      const res = parseJson(trimmed);
      return { format: 'json', ...res, total_rows: res.rows.length };
    } catch {
      const res = parseJsonl(trimmed);
      if (res.rows.length > 0) {
        return { format: 'jsonl', ...res, total_rows: res.rows.length };
      }
    }
  }

  const res = parseCsv(trimmed);
  return { format: 'csv', ...res, total_rows: res.rows.length };
}
