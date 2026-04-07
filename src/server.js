// C6 Forge — API Server
// REST API for knowledge ingestion, training, evaluation, and RAG queries

import { createServer } from 'http';
import { readFileSync } from 'fs';
import { dirname, join } from 'path';
import { fileURLToPath } from 'url';
import chalk from 'chalk';

import { ingestDocuments } from './ingestion/pipeline.js';
import { loadProject, listProjects, getProjectStats } from './ingestion/store.js';
import { querySimilar } from './ingestion/embedder.js';
import { runTraining } from './training/trainer.js';
import { runEvaluation } from './evaluation/evaluator.js';
import { getForgeStatus } from './api/status.js';

const __dirname = dirname(fileURLToPath(import.meta.url));
const PORT = parseInt(process.env.FORGE_PORT || '4200');

/**
 * Start the Forge API server
 */
export function startServer(port = PORT) {
  const server = createServer(async (req, res) => {
    // CORS
    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, DELETE, OPTIONS');
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
    if (req.method === 'OPTIONS') { res.writeHead(200); res.end(); return; }

    const url = new URL(req.url, `http://localhost:${port}`);
    const path = url.pathname;

    try {
      // Parse body for POST requests
      let body = null;
      if (req.method === 'POST') {
        body = await parseBody(req);
      }

      // ─── Routes ───────────────────────────────────────

      // Health
      if (path === '/health') {
        return json(res, { status: 'ok', service: 'c6-forge', version: '1.0.0' });
      }

      // System status
      if (path === '/api/status') {
        const status = await getForgeStatus();
        return json(res, status);
      }

      // List projects
      if (path === '/api/projects' && req.method === 'GET') {
        return json(res, listProjects());
      }

      // Get project details
      if (path.startsWith('/api/projects/') && req.method === 'GET') {
        const name = path.split('/')[3];
        const stats = getProjectStats(name);
        if (!stats) return json(res, { error: 'Project not found' }, 404);
        return json(res, stats);
      }

      // Ingest documents
      if (path === '/api/ingest' && req.method === 'POST') {
        const { source, project = 'default', glob, recursive } = body;
        if (!source) return json(res, { error: 'source path required' }, 400);
        // Run async, return immediately
        ingestDocuments(source, { project, glob, recursive }).catch(() => {});
        return json(res, { status: 'ingestion_started', project, source });
      }

      // RAG query — retrieve relevant knowledge for a question
      if (path === '/api/query' && req.method === 'POST') {
        const { question, project: projectName = 'default', top_k = 5 } = body;
        if (!question) return json(res, { error: 'question required' }, 400);

        const project = loadProject(projectName);
        if (!project) return json(res, { error: 'Project not found' }, 404);

        const results = await querySimilar(question, project.embeddings, project.chunks, top_k);
        return json(res, { question, project: projectName, results });
      }

      // RAG-augmented chat — enrich a prompt with retrieved knowledge
      if (path === '/api/chat' && req.method === 'POST') {
        const { message, project: projectName = 'default', top_k = 5, passthrough } = body;
        if (!message) return json(res, { error: 'message required' }, 400);

        const project = loadProject(projectName);
        if (!project) return json(res, { error: 'Project not found' }, 404);

        // Retrieve relevant chunks
        const relevant = await querySimilar(message, project.embeddings, project.chunks, top_k);
        const context = relevant.map(r => `[${r.source}] ${r.text}`).join('\n\n');

        // Build augmented prompt
        const augmented = `Use the following context from the "${projectName}" knowledge base to answer the question. Reference specific sources when possible.\n\n--- CONTEXT ---\n${context}\n--- END CONTEXT ---\n\nQuestion: ${message}`;

        if (passthrough) {
          // Forward to Cortex with augmented prompt
          return json(res, {
            augmented_message: augmented,
            sources: relevant.map(r => ({ source: r.source, score: r.score })),
          });
        }

        return json(res, {
          augmented_message: augmented,
          context_chunks: relevant.length,
          sources: relevant.map(r => ({ source: r.source, score: r.score, preview: r.text.slice(0, 200) })),
        });
      }

      // Train model
      if (path === '/api/train' && req.method === 'POST') {
        const { project: projectName = 'default', method = 'sft', model, epochs, lr } = body;
        // Run async
        runTraining(projectName, { method, baseModel: model, epochs, learningRate: lr }).catch(() => {});
        return json(res, { status: 'training_started', project: projectName, method });
      }

      // Evaluate model
      if (path === '/api/eval' && req.method === 'POST') {
        const { project: projectName = 'default', suite, model } = body;
        const results = await runEvaluation(projectName, { suite, model });
        return json(res, results || { error: 'Evaluation failed' });
      }

      // 404
      return json(res, { error: 'Not found', endpoints: [
        'GET  /health', 'GET  /api/status', 'GET  /api/projects',
        'GET  /api/projects/:name', 'POST /api/ingest', 'POST /api/query',
        'POST /api/chat', 'POST /api/train', 'POST /api/eval',
      ]}, 404);

    } catch (err) {
      return json(res, { error: err.message }, 500);
    }
  });

  server.listen(port, () => {
    console.log('');
    console.log(chalk.cyan.bold('  C6 Forge API Server'));
    console.log(chalk.gray(`  Running on http://localhost:${port}`));
    console.log('');
    console.log(chalk.gray('  Endpoints:'));
    console.log(chalk.gray('    GET  /health            System health'));
    console.log(chalk.gray('    GET  /api/status        Full system status'));
    console.log(chalk.gray('    GET  /api/projects      List knowledge projects'));
    console.log(chalk.gray('    POST /api/ingest        Ingest documents'));
    console.log(chalk.gray('    POST /api/query         RAG knowledge retrieval'));
    console.log(chalk.gray('    POST /api/chat          RAG-augmented chat'));
    console.log(chalk.gray('    POST /api/train         Fine-tune model'));
    console.log(chalk.gray('    POST /api/eval          Evaluate model'));
    console.log('');
  });

  return server;
}

function json(res, data, status = 200) {
  res.writeHead(status, { 'Content-Type': 'application/json' });
  res.end(JSON.stringify(data));
}

function parseBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on('data', c => chunks.push(c));
    req.on('end', () => {
      try { resolve(JSON.parse(Buffer.concat(chunks).toString('utf8'))); }
      catch { resolve({}); }
    });
    req.on('error', reject);
  });
}

// Auto-start if run directly
if (process.argv[1]?.endsWith('server.js')) {
  startServer();
}
