/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * CrossSignal Server Entry Point
 * Express server mounting /api routes and Vite SPA middlewares on port 3000.
 */

import dotenv from 'dotenv';
dotenv.config();

import { initializeServerGeminiCredentials } from './src/server/credentials.ts';
initializeServerGeminiCredentials();

import express, { NextFunction, Request, Response } from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { apiJsonErrorMiddleware, apiRouter } from './src/server/routes.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
app.set('trust proxy', 1);

function resolveServerPort(): number {
  const portFlagIdx = process.argv.indexOf('--port');
  if (portFlagIdx !== -1 && process.argv[portFlagIdx + 1]) {
    const parsed = parseInt(process.argv[portFlagIdx + 1], 10);
    if (Number.isFinite(parsed) && parsed > 0) return parsed;
  }
  const envPort = process.env.PORT ? parseInt(process.env.PORT, 10) : 3000;
  return Number.isFinite(envPort) && envPort > 0 ? envPort : 3000;
}

const PORT = resolveServerPort();
const IS_PROD = process.env.NODE_ENV === 'production';

// Dataset import supports up to 20 MB raw_text inside JSON envelope (25 MB ceiling).
// Must precede the standard 2 MB parser so body-parser doesn't reject valid dataset uploads early.
app.use('/api/datasets/import', express.json({ limit: '25mb' }));

// Research backup import supports raw ZIP payloads (up to 100 MB) or base64 JSON envelopes (up to 150 MB).
app.use(
  '/api/research/backup/import',
  express.raw({ type: ['application/zip', 'application/octet-stream'], limit: '100mb' })
);
app.use('/api/research/backup/import', express.json({ limit: '150mb' }));

// Standard API request body parser (2 MB ceiling)
app.use(express.json({ limit: '2mb' }));

// Disable caching & handle safe same-origin/preview preflight requests on all /api routes
app.use('/api', (req: Request, res: Response, next: NextFunction) => {
  res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate, proxy-revalidate');
  res.setHeader('Pragma', 'no-cache');
  res.setHeader('Expires', '0');

  const origin = req.headers.origin;
  if (
    origin &&
    (/^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/i.test(origin) ||
      /^https:\/\/[a-z0-9-]+\.[a-z0-9-]+\.run\.app$/i.test(origin) ||
      /^https:\/\/[a-z0-9.-]*google\.com$/i.test(origin))
  ) {
    res.setHeader('Access-Control-Allow-Origin', origin);
    res.setHeader('Vary', 'Origin');
    res.setHeader('Access-Control-Allow-Credentials', 'true');
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Accept');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, DELETE, OPTIONS');
  }

  if (req.method === 'OPTIONS') {
    res.status(204).end();
    return;
  }
  next();
});

// Request timeout guard (90 seconds to accommodate legitimate single-pass LLM generation latency)
app.use((req: Request, res: Response, next: NextFunction) => {
  const timer = setTimeout(() => {
    if (!res.headersSent) {
      res.status(504).json({
        error: {
          code: 'SERVER_TIMEOUT',
          message: 'The server-side operation timed out after 90 seconds.',
        },
      });
    }
  }, 90000);

  res.on('finish', () => clearTimeout(timer));
  res.on('close', () => clearTimeout(timer));
  next();
});

// Sanitized access logger (never logs headers, query params with keys, or raw prompt bodies)
app.use((req: Request, _res: Response, next: NextFunction) => {
  if (req.path.startsWith('/api')) {
    const timestamp = new Date().toISOString();
    console.log(`[${timestamp}] ${req.method} ${req.path}`);
  }
  next();
});

// Mount /api routes and guarantee JSON error boundary before SPA middlewares
app.use('/api', apiRouter);
app.use(apiJsonErrorMiddleware);

// Mount frontend: Vite dev middlewares in dev mode, static files in production
async function startServer() {
  if (!IS_PROD) {
    // Defensive guard before Vite dev middleware: never let any /api/* path reach SPA fallback
    app.use('/api', (req: Request, res: Response) => {
      res.status(404).json({
        error: {
          code: 'API_ROUTE_NOT_FOUND',
          message: `API endpoint ${req.method} ${req.originalUrl} does not exist.`,
        },
      });
    });

    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (req: Request, res: Response) => {
      // Defensive guard: never serve index.html for /api/* paths
      if (req.path.startsWith('/api')) {
        res.status(404).json({
          error: {
            code: 'API_ROUTE_NOT_FOUND',
            message: `API endpoint ${req.method} ${req.originalUrl} does not exist.`,
          },
        });
        return;
      }
      res.sendFile(path.resolve(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`CrossSignal Research Server running on http://0.0.0.0:${PORT}`);
    console.log(`Target LLM: Frozen Gemini API adapter initialized.`);
    console.log(`Environment: ${IS_PROD ? 'production' : 'development'}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start CrossSignal server:', err);
  process.exit(1);
});
