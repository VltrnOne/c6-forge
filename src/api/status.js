// C6 Forge — System Status

import { request as httpRequest } from 'http';
import { listProjects } from '../ingestion/store.js';

const CORTEX_URL = process.env.CORTEX_URL || 'http://localhost:4100';
const OLLAMA_URL = process.env.OLLAMA_URL || 'http://localhost:11434';

/**
 * Get full Forge system status
 */
export async function getForgeStatus() {
  const [cortex, ollama] = await Promise.all([
    checkService(CORTEX_URL, '/health'),
    checkService(OLLAMA_URL, '/api/tags'),
  ]);

  const projects = listProjects();
  const totalDocs = projects.reduce((s, p) => s + p.documents, 0);
  const totalChunks = projects.reduce((s, p) => s + p.chunks, 0);

  let models = [];
  if (ollama.ok) {
    try {
      models = ollama.data?.models?.map(m => m.name) || [];
    } catch {}
  }

  return {
    forge: { version: '1.0.0', status: 'operational' },
    cortex: { url: CORTEX_URL, status: cortex.ok ? 'online' : 'offline' },
    ollama: { url: OLLAMA_URL, status: ollama.ok ? 'online' : 'offline', models },
    knowledge: {
      projects: projects.length,
      documents: totalDocs,
      chunks: totalChunks,
    },
    forgeModels: models.filter(m => m.startsWith('c6-forge-')),
  };
}

function checkService(baseUrl, path) {
  return new Promise((resolve) => {
    const url = new URL(path, baseUrl);
    const req = httpRequest(url, { method: 'GET', timeout: 3000 }, (res) => {
      const chunks = [];
      res.on('data', c => chunks.push(c));
      res.on('end', () => {
        let data = null;
        try { data = JSON.parse(Buffer.concat(chunks).toString('utf8')); } catch {}
        resolve({ ok: res.statusCode >= 200 && res.statusCode < 400, data });
      });
    });
    req.on('error', () => resolve({ ok: false, data: null }));
    req.on('timeout', () => { req.destroy(); resolve({ ok: false, data: null }); });
    req.end();
  });
}
