// C6 Forge — Project Store
// Persists knowledge projects to disk (JSON-based, upgradeable to SQLite)

import { readFileSync, writeFileSync, mkdirSync, readdirSync, existsSync } from 'fs';
import { join } from 'path';
import { homedir } from 'os';

const FORGE_DATA = process.env.FORGE_DATA_DIR || join(homedir(), '.c6', 'forge');

function ensureDir() {
  mkdirSync(join(FORGE_DATA, 'projects'), { recursive: true });
}

/**
 * Save a project to disk
 */
export function saveProject(project) {
  ensureDir();
  const filePath = join(FORGE_DATA, 'projects', `${project.name}.json`);
  writeFileSync(filePath, JSON.stringify(project, null, 2), 'utf8');
}

/**
 * Load a project by name
 */
export function loadProject(name) {
  ensureDir();
  const filePath = join(FORGE_DATA, 'projects', `${name}.json`);
  try {
    return JSON.parse(readFileSync(filePath, 'utf8'));
  } catch {
    return null;
  }
}

/**
 * List all projects
 */
export function listProjects() {
  ensureDir();
  const dir = join(FORGE_DATA, 'projects');
  const files = readdirSync(dir).filter(f => f.endsWith('.json'));
  return files.map(f => {
    try {
      const data = JSON.parse(readFileSync(join(dir, f), 'utf8'));
      return {
        name: data.name,
        documents: data.stats?.totalDocs || 0,
        chunks: data.stats?.totalChunks || 0,
        tokens: data.stats?.totalTokensEstimate || 0,
        updated: data.updated,
      };
    } catch { return null; }
  }).filter(Boolean);
}

/**
 * Delete a project
 */
export function deleteProject(name) {
  const filePath = join(FORGE_DATA, 'projects', `${name}.json`);
  try {
    const { unlinkSync } = require('fs');
    unlinkSync(filePath);
    return true;
  } catch {
    return false;
  }
}

/**
 * Get project stats summary
 */
export function getProjectStats(name) {
  const project = loadProject(name);
  if (!project) return null;
  return {
    name: project.name,
    created: project.created,
    updated: project.updated,
    sources: project.sources,
    stats: project.stats,
    documentCount: project.documents?.length || 0,
    chunkCount: project.chunks?.length || 0,
    embeddingCount: project.embeddings?.length || 0,
    hasEmbeddings: (project.embeddings?.length || 0) > 0,
  };
}
