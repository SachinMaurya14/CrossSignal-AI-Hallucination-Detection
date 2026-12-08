/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * CrossSignal Server Entry Point
 * Express server mounting /api routes and Vite SPA middlewares on port 3000.
 */

import dotenv from 'dotenv';
dotenv.config();

import express, { NextFunction, Request, Response } from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { apiJsonErrorMiddleware, apiRouter } from './src/server/routes.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = process.env.PORT ? parseInt(process.env.PORT, 10) : 3000;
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

// Request timeout guard (30 seconds)
app.use((req: Request, res: Response, next: NextFunction) => {
  const timer = setTimeout(() => {
    if (!res.headersSent) {
      res.status(504).json({
        error: {
          code: 'SERVER_TIMEOUT',
          message: 'The server-side operation timed out after 30 seconds.',
        },
      });
    }
  }, 30000);

  res.on('finish', () => clearTimeout(timer));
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
