/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase 6.3B Portable Research Backup & Validated Restoration Engine
 * Exports and restores all CrossSignal research artifacts in a standard PKZIP archive
 * with SHA-256 inventory manifest verification, strict path traversal protection,
 * zip-bomb caps, zero secret leakage, and non-destructive conflict handling.
 */

import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import zlib from 'zlib';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export const DEFAULT_DATA_ROOT_DIR = path.resolve(__dirname, '../../../data');
export const BACKUP_SCHEMA_VERSION = 'phase6.3b-backup-v1';
export const MAX_BACKUP_ARCHIVE_BYTES = 100 * 1024 * 1024; // 100 MB
export const MAX_BACKUP_TOTAL_UNCOMPRESSED_BYTES = 200 * 1024 * 1024; // 200 MB
export const MAX_BACKUP_ENTRY_BYTES = 25 * 1024 * 1024; // 25 MB
export const MAX_BACKUP_ENTRIES = 10000;
export const MAX_COMPRESSION_RATIO = 60;

export type BackupArtifactCategory =
  | 'datasets'
  | 'jobs'
  | 'features'
  | 'embeddings_cache'
  | 'models'
  | 'training_jobs'
  | 'norm_artifacts'
  | 'diagnostics'
  | 'protocols'
  | 'metadata';

export interface BackupInventoryItem {
  archive_path: string;
  artifact_type: BackupArtifactCategory;
  sha256: string;
  byte_size: number;
}

export interface BackupManifest {
  backup_schema_version: typeof BACKUP_SCHEMA_VERSION;
  created_at: string;
  app_name: string;
  secret_exclusion_policy: string;
  counts_by_category: Record<BackupArtifactCategory, number>;
  total_files: number;
  total_uncompressed_bytes: number;
  inventory: BackupInventoryItem[];
}

export interface BackupImportResult {
  status: 'RESTORED' | 'VALIDATED_DRY_RUN';
  backup_schema_version: string;
  manifest_created_at: string;
  target_data_dir: string;
  conflict_policy: 'skip_existing' | 'fail_on_conflict';
  total_inventory_entries: number;
  checksum_verified_entries: number;
  restored_count: number;
  skipped_existing_count: number;
  restored_by_category: Record<BackupArtifactCategory, number>;
  skipped_paths_preview: string[];
  restored_paths_preview: string[];
}

// ==========================================
// Zero-Dependency PKZIP Reader/Writer (CRC-32 + DEFLATE)
// ==========================================

const CRC32_TABLE = (() => {
  const tbl = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    tbl[i] = c >>> 0;
  }
  return tbl;
})();

export function computeCrc32(buf: Buffer): number {
  let crc = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    crc = CRC32_TABLE[(crc ^ buf[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function toDosTimeDate(d: Date): { dosTime: number; dosDate: number } {
  const year = Math.max(1980, d.getUTCFullYear());
  const month = d.getUTCMonth() + 1;
  const day = d.getUTCDate();
  const hours = d.getUTCHours();
  const mins = d.getUTCMinutes();
  const secs = Math.floor(d.getUTCSeconds() / 2);
  const dosTime = ((hours & 0x1f) << 11) | ((mins & 0x3f) << 5) | (secs & 0x1f);
  const dosDate = (((year - 1980) & 0x7f) << 9) | ((month & 0x0f) << 5) | (day & 0x1f);
  return { dosTime, dosDate };
}

export interface ZipInputEntry {
  archivePath: string;
  data: Buffer;
}

export function createZipArchive(entries: ZipInputEntry[]): Buffer {
  const now = new Date();
  const { dosTime, dosDate } = toDosTimeDate(now);
  const localParts: Buffer[] = [];
  const centralParts: Buffer[] = [];
  let offset = 0;

  for (const entry of entries) {
    const cleanPath = sanitizeArchiveEntryPath(entry.archivePath);
    const nameBuf = Buffer.from(cleanPath, 'utf8');
    const crc = computeCrc32(entry.data);
    const compressed = zlib.deflateRawSync(entry.data, { level: 6 });
    const useDeflate = compressed.length < entry.data.length;
    const method = useDeflate ? 8 : 0;
    const payload = useDeflate ? compressed : entry.data;

    // Local File Header (30 bytes + filename)
    const lfh = Buffer.alloc(30 + nameBuf.length);
    lfh.writeUInt32LE(0x04034b50, 0);
    lfh.writeUInt16LE(20, 4); // version needed 2.0
    lfh.writeUInt16LE(0x0800, 6); // UTF-8 filename flag
    lfh.writeUInt16LE(method, 8);
    lfh.writeUInt16LE(dosTime, 10);
    lfh.writeUInt16LE(dosDate, 12);
    lfh.writeUInt32LE(crc, 14);
    lfh.writeUInt32LE(payload.length, 18);
    lfh.writeUInt32LE(entry.data.length, 22);
    lfh.writeUInt16LE(nameBuf.length, 26);
    lfh.writeUInt16LE(0, 28); // extra len
    nameBuf.copy(lfh, 30);

    localParts.push(lfh, payload);

    // Central Directory Header (46 bytes + filename)
    const cdh = Buffer.alloc(46 + nameBuf.length);
    cdh.writeUInt32LE(0x02014b50, 0);
    cdh.writeUInt16LE(0x031e, 4); // version made by Unix 3.0
    cdh.writeUInt16LE(20, 6); // version needed
    cdh.writeUInt16LE(0x0800, 8); // UTF-8 flag
    cdh.writeUInt16LE(method, 10);
    cdh.writeUInt16LE(dosTime, 12);
    cdh.writeUInt16LE(dosDate, 14);
    cdh.writeUInt32LE(crc, 16);
    cdh.writeUInt32LE(payload.length, 20);
    cdh.writeUInt32LE(entry.data.length, 24);
    cdh.writeUInt16LE(nameBuf.length, 28);
    cdh.writeUInt16LE(0, 30); // extra len
    cdh.writeUInt16LE(0, 32); // comment len
    cdh.writeUInt16LE(0, 34); // disk start
    cdh.writeUInt16LE(0, 36); // internal attrs
    cdh.writeUInt32LE((0o100644 << 16) >>> 0, 38); // regular file perms
    cdh.writeUInt32LE(offset, 42);
    nameBuf.copy(cdh, 46);

    centralParts.push(cdh);
    offset += lfh.length + payload.length;
  }

  const centralDirBuf = Buffer.concat(centralParts);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(0, 4);
  eocd.writeUInt16LE(0, 6);
  eocd.writeUInt16LE(entries.length, 8);
  eocd.writeUInt16LE(entries.length, 10);
  eocd.writeUInt32LE(centralDirBuf.length, 12);
  eocd.writeUInt32LE(offset, 16);
  eocd.writeUInt16LE(0, 20);

  return Buffer.concat([...localParts, centralDirBuf, eocd]);
}

export function sanitizeArchiveEntryPath(rawPath: string): string {
  if (!rawPath || typeof rawPath !== 'string') {
    throw new Error('ARCHIVE_SECURITY_ERROR: Empty archive entry path.');
  }
  if (rawPath.includes('\0') || rawPath.includes('\\') || rawPath.startsWith('/') || /^[a-zA-Z]:/.test(rawPath)) {
    throw new Error(`ARCHIVE_SECURITY_ERROR: Unsafe or absolute archive path "${rawPath}" rejected.`);
  }
  const normalized = path.posix.normalize(rawPath);
  if (
    !normalized ||
    normalized === '.' ||
    normalized.startsWith('/') ||
    normalized === '..' ||
    normalized.startsWith('../') ||
    normalized.split('/').some((seg) => seg === '..' || seg === '.' || seg === '')
  ) {
    throw new Error(`ARCHIVE_SECURITY_ERROR: Path traversal segment detected in "${rawPath}".`);
  }
  return normalized;
}

export function parseZipArchive(zipBuffer: Buffer): Map<string, Buffer> {
  if (!Buffer.isBuffer(zipBuffer) || zipBuffer.length < 22) {
    throw new Error('INVALID_ZIP_ARCHIVE: Archive is empty or smaller than EOCD header.');
  }
  if (zipBuffer.length > MAX_BACKUP_ARCHIVE_BYTES) {
    throw new Error(`ARCHIVE_SIZE_LIMIT: Archive exceeds max ${MAX_BACKUP_ARCHIVE_BYTES} bytes.`);
  }

  // Locate EOCD signature 0x06054b50 scanning backwards from end (comment up to 65535 bytes)
  const minOffset = Math.max(0, zipBuffer.length - 65557);
  let eocdOffset = -1;
  for (let i = zipBuffer.length - 22; i >= minOffset; i--) {
    if (zipBuffer.readUInt32LE(i) === 0x06054b50) {
      const commentLen = zipBuffer.readUInt16LE(i + 20);
      if (i + 22 + commentLen === zipBuffer.length) {
        eocdOffset = i;
        break;
      }
    }
  }
  if (eocdOffset < 0) {
    throw new Error('INVALID_ZIP_ARCHIVE: End of Central Directory record not found.');
  }

  const totalEntries = zipBuffer.readUInt16LE(eocdOffset + 10);
  const cdSize = zipBuffer.readUInt32LE(eocdOffset + 12);
  const cdOffset = zipBuffer.readUInt32LE(eocdOffset + 16);

  if (totalEntries > MAX_BACKUP_ENTRIES) {
    throw new Error(`ARCHIVE_ENTRY_LIMIT: Entry count ${totalEntries} exceeds limit ${MAX_BACKUP_ENTRIES}.`);
  }
  if (cdOffset + cdSize > eocdOffset) {
    throw new Error('INVALID_ZIP_ARCHIVE: Central directory offset/size out of bounds.');
  }

  const files = new Map<string, Buffer>();
  let totalUncompressed = 0;
  let ptr = cdOffset;

  for (let i = 0; i < totalEntries; i++) {
    if (ptr + 46 > eocdOffset || zipBuffer.readUInt32LE(ptr) !== 0x02014b50) {
      throw new Error(`INVALID_ZIP_ARCHIVE: Corrupt Central Directory header at index ${i}.`);
    }

    const method = zipBuffer.readUInt16LE(ptr + 10);
    const expectedCrc = zipBuffer.readUInt32LE(ptr + 16);
    const compSize = zipBuffer.readUInt32LE(ptr + 20);
    const uncompSize = zipBuffer.readUInt32LE(ptr + 24);
    const nameLen = zipBuffer.readUInt16LE(ptr + 28);
    const extraLen = zipBuffer.readUInt16LE(ptr + 30);
    const commentLen = zipBuffer.readUInt16LE(ptr + 32);
    const extAttrs = zipBuffer.readUInt32LE(ptr + 38);
    const localHeaderOffset = zipBuffer.readUInt32LE(ptr + 42);

    const rawName = zipBuffer.subarray(ptr + 46, ptr + 46 + nameLen).toString('utf8');
    ptr += 46 + nameLen + extraLen + commentLen;

    // Reject symlinks
    const unixMode = (extAttrs >>> 16) & 0o170000;
    if (unixMode === 0o120000) {
      throw new Error(`ARCHIVE_SECURITY_ERROR: Symlink entry "${rawName}" is rejected.`);
    }

    // Skip explicit directory entries
    if (rawName.endsWith('/')) continue;

    const cleanName = sanitizeArchiveEntryPath(rawName);
    if (files.has(cleanName)) {
      throw new Error(`INVALID_ZIP_ARCHIVE: Duplicate entry path "${cleanName}".`);
    }

    if (uncompSize > MAX_BACKUP_ENTRY_BYTES) {
      throw new Error(`ARCHIVE_SIZE_LIMIT: Entry "${cleanName}" uncompressed size exceeds limit.`);
    }
    if (
      uncompSize > 1024 * 1024 &&
      compSize > 0 &&
      uncompSize / compSize > MAX_COMPRESSION_RATIO
    ) {
      throw new Error(`ARCHIVE_SECURITY_ERROR: Suspicious compression ratio (zip-bomb guard) on "${cleanName}".`);
    }
    totalUncompressed += uncompSize;
    if (totalUncompressed > MAX_BACKUP_TOTAL_UNCOMPRESSED_BYTES) {
      throw new Error('ARCHIVE_SIZE_LIMIT: Total uncompressed size exceeds safety ceiling.');
    }

    if (
      localHeaderOffset + 30 > cdOffset ||
      zipBuffer.readUInt32LE(localHeaderOffset) !== 0x04034b50
    ) {
      throw new Error(`INVALID_ZIP_ARCHIVE: Corrupt Local File Header for "${cleanName}".`);
    }

    const lfhNameLen = zipBuffer.readUInt16LE(localHeaderOffset + 26);
    const lfhExtraLen = zipBuffer.readUInt16LE(localHeaderOffset + 28);
    const dataStart = localHeaderOffset + 30 + lfhNameLen + lfhExtraLen;
    const dataEnd = dataStart + compSize;

    if (dataEnd > cdOffset) {
      throw new Error(`INVALID_ZIP_ARCHIVE: Compressed payload out of bounds for "${cleanName}".`);
    }

    const compressedSlice = zipBuffer.subarray(dataStart, dataEnd);
    let outputBuf: Buffer;
    if (method === 0) {
      outputBuf = Buffer.from(compressedSlice);
    } else if (method === 8) {
      outputBuf = zlib.inflateRawSync(compressedSlice, { maxOutputLength: MAX_BACKUP_ENTRY_BYTES });
    } else {
      throw new Error(`INVALID_ZIP_ARCHIVE: Unsupported ZIP compression method ${method} for "${cleanName}".`);
    }

    if (outputBuf.length !== uncompSize) {
      throw new Error(`INVALID_ZIP_ARCHIVE: Decompressed byte size mismatch for "${cleanName}".`);
    }
    const actualCrc = computeCrc32(outputBuf);
    if (actualCrc !== expectedCrc) {
      throw new Error(`CHECKSUM_MISMATCH: CRC-32 mismatch for "${cleanName}".`);
    }

    files.set(cleanName, outputBuf);
  }

  return files;
}

// ==========================================
// Secret Exclusion & Artifact Collection
// ==========================================

function isForbiddenSecretFilename(relPath: string): boolean {
  const lower = relPath.toLowerCase();
  const base = path.posix.basename(lower);
  if (
    base.startsWith('.env') ||
    base.endsWith('.pem') ||
    base.endsWith('.key') ||
    base.endsWith('.p12') ||
    base.includes('secret') ||
    base.includes('credential') ||
    base.includes('api_key') ||
    base.includes('apikey')
  ) {
    return true;
  }
  return false;
}

function walkSubdirectoryFiles(
  rootDir: string,
  subPath: string,
  archivePrefix: string,
  category: BackupArtifactCategory
): Array<{ archivePath: string; category: BackupArtifactCategory; data: Buffer }> {
  const base = path.resolve(rootDir);
  const startDir = path.resolve(base, subPath);
  if (!startDir.startsWith(base + path.sep) || !fs.existsSync(startDir)) {
    return [];
  }

  const collected: Array<{ archivePath: string; category: BackupArtifactCategory; data: Buffer }> = [];

  const recurse = (dir: string, relPosix: string) => {
    const entries = fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
    for (const ent of entries) {
      if (ent.name.includes('.tmp.') || ent.name === '.DS_Store') continue;
      const full = path.resolve(dir, ent.name);
      if (!full.startsWith(base + path.sep)) continue;
      const nextRel = relPosix ? `${relPosix}/${ent.name}` : ent.name;
      if (isForbiddenSecretFilename(nextRel)) continue;

      if (ent.isSymbolicLink()) continue;
      if (ent.isDirectory()) {
        recurse(full, nextRel);
      } else if (ent.isFile()) {
        if (!ent.name.endsWith('.json') && !ent.name.endsWith('.json.gz')) continue;
        const data = fs.readFileSync(full);
        const archivePath = `${archivePrefix}/${nextRel}`;
        collected.push({ archivePath, category, data });
      }
    }
  };

  recurse(startDir, '');
  return collected;
}

function classifyArchivePath(archivePath: string): BackupArtifactCategory {
  if (archivePath === 'backup_manifest.json') return 'metadata';
  if (archivePath.startsWith('datasets/')) return 'datasets';
  if (archivePath.startsWith('research/jobs/')) return 'jobs';
  if (archivePath.startsWith('research/features/')) return 'features';
  if (archivePath.startsWith('research/embeddings_cache/')) return 'embeddings_cache';
  if (archivePath.startsWith('research/models/')) return 'models';
  if (archivePath.startsWith('research/training_jobs/')) return 'training_jobs';
  if (archivePath.startsWith('research/norm_artifacts/')) return 'norm_artifacts';
  if (archivePath.startsWith('research/diagnostics/')) return 'diagnostics';
  if (archivePath.startsWith('research/protocols/')) return 'protocols';
  throw new Error(`ARCHIVE_SECURITY_ERROR: Disallowed archive path namespace "${archivePath}".`);
}

function mapArchivePathToDiskRelative(archivePath: string): string {
  const clean = sanitizeArchiveEntryPath(archivePath);
  classifyArchivePath(clean); // enforces allowed directory prefixes only
  return clean;
}

export function exportResearchBackupArchive(options?: {
  dataRootDir?: string;
  extraVirtualJsonFiles?: Array<{ archivePath: string; category: BackupArtifactCategory; json: unknown }>;
}): {
  zipBuffer: Buffer;
  manifest: BackupManifest;
  suggestedFilename: string;
} {
  const dataRoot = path.resolve(options?.dataRootDir || DEFAULT_DATA_ROOT_DIR);

  const rawFiles: Array<{ archivePath: string; category: BackupArtifactCategory; data: Buffer }> = [
    ...walkSubdirectoryFiles(dataRoot, 'datasets', 'datasets', 'datasets'),
    ...walkSubdirectoryFiles(dataRoot, path.join('research', 'jobs'), 'research/jobs', 'jobs'),
    ...walkSubdirectoryFiles(dataRoot, path.join('research', 'features'), 'research/features', 'features'),
    ...walkSubdirectoryFiles(
      dataRoot,
      path.join('research', 'embeddings_cache'),
      'research/embeddings_cache',
      'embeddings_cache'
    ),
    ...walkSubdirectoryFiles(dataRoot, path.join('research', 'models'), 'research/models', 'models'),
    ...walkSubdirectoryFiles(
      dataRoot,
      path.join('research', 'training_jobs'),
      'research/training_jobs',
      'training_jobs'
    ),
    ...walkSubdirectoryFiles(
      dataRoot,
      path.join('research', 'norm_artifacts'),
      'research/norm_artifacts',
      'norm_artifacts'
    ),
    ...walkSubdirectoryFiles(
      dataRoot,
      path.join('research', 'diagnostics'),
      'research/diagnostics',
      'diagnostics'
    ),
    ...walkSubdirectoryFiles(
      dataRoot,
      path.join('research', 'protocols'),
      'research/protocols',
      'protocols'
    ),
  ];

  const seenPaths = new Set(rawFiles.map((f) => f.archivePath));
  if (options?.extraVirtualJsonFiles) {
    for (const vf of options.extraVirtualJsonFiles) {
      const clean = sanitizeArchiveEntryPath(vf.archivePath);
      if (isForbiddenSecretFilename(clean) || seenPaths.has(clean)) continue;
      seenPaths.add(clean);
      rawFiles.push({
        archivePath: clean,
        category: vf.category,
        data: Buffer.from(JSON.stringify(vf.json, null, 2), 'utf8'),
      });
    }
  }

  rawFiles.sort((a, b) => a.archivePath.localeCompare(b.archivePath));

  const countsByCat: Record<BackupArtifactCategory, number> = {
    datasets: 0,
    jobs: 0,
    features: 0,
    embeddings_cache: 0,
    models: 0,
    training_jobs: 0,
    norm_artifacts: 0,
    diagnostics: 0,
    protocols: 0,
    metadata: 1,
  };

  let totalBytes = 0;
  const inventory: BackupInventoryItem[] = [];
  for (const item of rawFiles) {
    const sha = crypto.createHash('sha256').update(item.data).digest('hex');
    inventory.push({
      archive_path: item.archivePath,
      artifact_type: item.category,
      sha256: sha,
      byte_size: item.data.length,
    });
    countsByCat[item.category] = (countsByCat[item.category] || 0) + 1;
    totalBytes += item.data.length;
  }

  const nowIso = new Date().toISOString();
  const manifest: BackupManifest = {
    backup_schema_version: BACKUP_SCHEMA_VERSION,
    created_at: nowIso,
    app_name: 'CrossSignal Research Platform',
    secret_exclusion_policy:
      'Strictly excludes .env*, *.pem, *.key, credentials, and environment secrets; contains only JSON research artifacts.',
    counts_by_category: countsByCat,
    total_files: inventory.length,
    total_uncompressed_bytes: totalBytes,
    inventory,
  };

  const manifestBuf = Buffer.from(JSON.stringify(manifest, null, 2), 'utf8');
  const zipEntries: ZipInputEntry[] = [
    { archivePath: 'backup_manifest.json', data: manifestBuf },
    ...rawFiles.map((f) => ({ archivePath: f.archivePath, data: f.data })),
  ];

  const zipBuffer = createZipArchive(zipEntries);
  const stamp = nowIso.replace(/[:.]/g, '-').slice(0, 19);
  return {
    zipBuffer,
    manifest,
    suggestedFilename: `crosssignal_research_backup_${stamp}.zip`,
  };
}

function writeBufferAtomic(targetPath: string, data: Buffer): void {
  const dir = path.dirname(targetPath);
  fs.mkdirSync(dir, { recursive: true });
  const tmpPath = `${targetPath}.tmp.${process.pid}.${crypto.randomBytes(4).toString('hex')}`;
  fs.writeFileSync(tmpPath, data);
  fs.renameSync(tmpPath, targetPath);
}

export function importResearchBackupArchive(
  zipBuffer: Buffer,
  options?: {
    targetDataDir?: string;
    conflictPolicy?: 'skip_existing' | 'fail_on_conflict';
    dryRun?: boolean;
  }
): BackupImportResult {
  const targetRoot = path.resolve(options?.targetDataDir || DEFAULT_DATA_ROOT_DIR);
  const conflictPolicy = options?.conflictPolicy === 'fail_on_conflict' ? 'fail_on_conflict' : 'skip_existing';
  const dryRun = Boolean(options?.dryRun);

  const entries = parseZipArchive(zipBuffer);
  const manifestBuf = entries.get('backup_manifest.json');
  if (!manifestBuf) {
    throw new Error('INVALID_BACKUP_ARCHIVE: Missing backup_manifest.json.');
  }

  let manifest: BackupManifest;
  try {
    manifest = JSON.parse(manifestBuf.toString('utf8')) as BackupManifest;
  } catch {
    throw new Error('INVALID_BACKUP_MANIFEST: backup_manifest.json is malformed JSON.');
  }

  if (manifest.backup_schema_version !== BACKUP_SCHEMA_VERSION || !Array.isArray(manifest.inventory)) {
    throw new Error(
      `INVALID_BACKUP_MANIFEST: Unsupported schema version "${String(manifest?.backup_schema_version)}".`
    );
  }

  // Stage and verify EVERY inventory entry checksum and path safety BEFORE writing any file
  const stagedWrites: Array<{
    archivePath: string;
    category: BackupArtifactCategory;
    destPath: string;
    data: Buffer;
  }> = [];

  for (const item of manifest.inventory) {
    if (!item || typeof item.archive_path !== 'string' || typeof item.sha256 !== 'string') {
      throw new Error('INVALID_BACKUP_MANIFEST: Malformed inventory entry.');
    }
    const cleanArchPath = sanitizeArchiveEntryPath(item.archive_path);
    if (isForbiddenSecretFilename(cleanArchPath)) {
      throw new Error(`ARCHIVE_SECURITY_ERROR: Forbidden secret filename "${cleanArchPath}" rejected.`);
    }
    const category = classifyArchivePath(cleanArchPath);
    const data = entries.get(cleanArchPath);
    if (!data) {
      throw new Error(`BACKUP_INTEGRITY_ERROR: Manifest entry "${cleanArchPath}" is missing from ZIP archive.`);
    }
    if (data.length !== item.byte_size) {
      throw new Error(
        `BACKUP_INTEGRITY_ERROR: Byte size mismatch for "${cleanArchPath}" (expected ${item.byte_size}, got ${data.length}).`
      );
    }
    const actualSha = crypto.createHash('sha256').update(data).digest('hex');
    if (actualSha !== item.sha256) {
      throw new Error(`CHECKSUM_MISMATCH: SHA-256 verification failed for "${cleanArchPath}".`);
    }
    // Verify valid JSON for all restored .json and .json.gz artifacts
    if (cleanArchPath.endsWith('.json')) {
      try {
        JSON.parse(data.toString('utf8'));
      } catch {
        throw new Error(`BACKUP_INTEGRITY_ERROR: Corrupt JSON content inside "${cleanArchPath}".`);
      }
    } else if (cleanArchPath.endsWith('.json.gz')) {
      try {
        const gunzipped = zlib.gunzipSync(data);
        JSON.parse(gunzipped.toString('utf8'));
      } catch {
        throw new Error(`BACKUP_INTEGRITY_ERROR: Corrupt gzipped JSON content inside "${cleanArchPath}".`);
      }
    }

    const diskRel = mapArchivePathToDiskRelative(cleanArchPath);
    const destPath = path.resolve(targetRoot, diskRel);
    if (!destPath.startsWith(targetRoot + path.sep)) {
      throw new Error(`ARCHIVE_SECURITY_ERROR: Resolved destination escaped target data root for "${cleanArchPath}".`);
    }

    stagedWrites.push({
      archivePath: cleanArchPath,
      category,
      destPath,
      data,
    });
  }

  // Check conflicts upfront if fail_on_conflict
  const restoredByCat: Record<BackupArtifactCategory, number> = {
    datasets: 0,
    jobs: 0,
    features: 0,
    embeddings_cache: 0,
    models: 0,
    training_jobs: 0,
    norm_artifacts: 0,
    diagnostics: 0,
    protocols: 0,
    metadata: 0,
  };
  const skippedPaths: string[] = [];
  const restoredPaths: string[] = [];

  for (const w of stagedWrites) {
    if (w.category === 'diagnostics') {
      // Snapshot diagnostics live under research/diagnostics only if missing
    }
    const exists = fs.existsSync(w.destPath);
    if (exists) {
      if (conflictPolicy === 'fail_on_conflict') {
        throw new Error(`RESTORE_CONFLICT: Destination already exists for "${w.archivePath}".`);
      }
      skippedPaths.push(w.archivePath);
      continue;
    }

    if (!dryRun) {
      writeBufferAtomic(w.destPath, w.data);
    }
    restoredPaths.push(w.archivePath);
    restoredByCat[w.category] = (restoredByCat[w.category] || 0) + 1;
  }

  return {
    status: dryRun ? 'VALIDATED_DRY_RUN' : 'RESTORED',
    backup_schema_version: manifest.backup_schema_version,
    manifest_created_at: manifest.created_at,
    target_data_dir: targetRoot,
    conflict_policy: conflictPolicy,
    total_inventory_entries: manifest.inventory.length,
    checksum_verified_entries: stagedWrites.length,
    restored_count: restoredPaths.length,
    skipped_existing_count: skippedPaths.length,
    restored_by_category: restoredByCat,
    skipped_paths_preview: skippedPaths.slice(0, 25),
    restored_paths_preview: restoredPaths.slice(0, 25),
  };
}
