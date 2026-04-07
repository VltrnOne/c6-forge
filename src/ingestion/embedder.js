// C6 Forge — Embedding Generator
// Generates vector embeddings via Quantum Cortex / Ollama embeddings API

import { request as httpRequest } from 'http';

const CORTEX_URL = process.env.CORTEX_URL || 'http://localhost:4100';
const EMBED_MODEL = process.env.EMBED_MODEL || 'nomic-embed-text';

/**
 * Generate embeddings for chunks using Ollama's embedding API
 * Falls back to simple TF-IDF-style vectors if Ollama is unavailable
 */
export async function embedChunks(chunks) {
  const embeddings = [];

  // Try Ollama embeddings endpoint first
  const ollamaAvailable = await checkOllamaEmbed();

  for (let i = 0; i < chunks.length; i++) {
    const chunk = chunks[i];
    let vector;

    if (ollamaAvailable) {
      try {
        vector = await ollamaEmbed(chunk.text);
      } catch {
        vector = localEmbed(chunk.text);
      }
    } else {
      vector = localEmbed(chunk.text);
    }

    embeddings.push({
      chunkId: chunk.id,
      vector,
      dimensions: vector.length,
    });
  }

  return embeddings;
}

/**
 * Retrieve similar chunks given a query
 */
export async function querySimilar(query, projectEmbeddings, projectChunks, topK = 5) {
  let queryVec;

  const ollamaAvailable = await checkOllamaEmbed();
  if (ollamaAvailable) {
    try {
      queryVec = await ollamaEmbed(query);
    } catch {
      queryVec = localEmbed(query);
    }
  } else {
    queryVec = localEmbed(query);
  }

  // Compute cosine similarity for all embeddings
  const scored = projectEmbeddings.map((emb, i) => ({
    chunkId: emb.chunkId,
    score: cosineSimilarity(queryVec, emb.vector),
    index: i,
  }));

  // Sort by similarity descending
  scored.sort((a, b) => b.score - a.score);

  // Return top K with chunk text
  return scored.slice(0, topK).map(s => {
    const chunk = projectChunks.find(c => c.id === s.chunkId);
    return {
      chunkId: s.chunkId,
      score: s.score,
      text: chunk?.text || '',
      source: chunk?.source || '',
      startLine: chunk?.startLine,
    };
  });
}

/**
 * Ollama embedding via /api/embeddings
 */
async function ollamaEmbed(text) {
  return new Promise((resolve, reject) => {
    const url = new URL('/api/embeddings', CORTEX_URL.replace(':4100', ':11434'));
    const body = JSON.stringify({ model: EMBED_MODEL, prompt: text.slice(0, 4000) });

    const req = httpRequest(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(body) },
      timeout: 30000,
    }, (res) => {
      const chunks = [];
      res.on('data', c => chunks.push(c));
      res.on('end', () => {
        try {
          const data = JSON.parse(Buffer.concat(chunks).toString('utf8'));
          if (data.embedding && Array.isArray(data.embedding)) {
            resolve(data.embedding);
          } else {
            reject(new Error('No embedding in response'));
          }
        } catch (e) { reject(e); }
      });
    });

    req.on('error', reject);
    req.on('timeout', () => { req.destroy(); reject(new Error('Timeout')); });
    req.write(body);
    req.end();
  });
}

let _ollamaEmbedOk = null;

async function checkOllamaEmbed() {
  if (_ollamaEmbedOk !== null) return _ollamaEmbedOk;
  try {
    await ollamaEmbed('test');
    _ollamaEmbedOk = true;
  } catch {
    _ollamaEmbedOk = false;
  }
  return _ollamaEmbedOk;
}

/**
 * Local fallback: bag-of-words hashing to fixed-size vector
 * Not as good as neural embeddings but works offline with zero deps
 */
function localEmbed(text, dimensions = 384) {
  const vector = new Float32Array(dimensions).fill(0);
  const words = text.toLowerCase().replace(/[^a-z0-9\s]/g, '').split(/\s+/).filter(Boolean);

  for (const word of words) {
    // Hash each word to a position in the vector
    let hash = 0;
    for (let i = 0; i < word.length; i++) {
      hash = ((hash << 5) - hash + word.charCodeAt(i)) | 0;
    }
    const idx = Math.abs(hash) % dimensions;
    // Use sign of secondary hash for +/- direction
    const sign = ((hash >> 16) & 1) ? 1 : -1;
    vector[idx] += sign;
  }

  // L2 normalize
  let norm = 0;
  for (let i = 0; i < dimensions; i++) norm += vector[i] * vector[i];
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < dimensions; i++) vector[i] /= norm;

  return Array.from(vector);
}

function cosineSimilarity(a, b) {
  if (a.length !== b.length) {
    // Pad shorter vector
    const maxLen = Math.max(a.length, b.length);
    while (a.length < maxLen) a.push(0);
    while (b.length < maxLen) b.push(0);
  }
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom === 0 ? 0 : dot / denom;
}
