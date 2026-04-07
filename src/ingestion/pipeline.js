// C6 Forge — Document Ingestion Pipeline
// Ingest documents → chunk → embed → store

import { readFileSync, readdirSync, statSync, existsSync } from 'fs';
import { join, extname, relative } from 'path';
import chalk from 'chalk';
import ora from 'ora';
import { chunkDocument } from './chunker.js';
import { embedChunks } from './embedder.js';
import { saveProject, loadProject } from './store.js';

const SUPPORTED_EXTENSIONS = new Set([
  '.md', '.txt', '.js', '.ts', '.jsx', '.tsx', '.py', '.rs', '.go',
  '.sol', '.json', '.yaml', '.yml', '.toml', '.csv', '.html', '.css',
  '.sh', '.bash', '.sql', '.prisma', '.graphql', '.proto', '.xml',
  '.env.example', '.env.template', '.gitignore', '.dockerfile',
]);

const SKIP_DIRS = new Set([
  'node_modules', '.git', '.next', '__pycache__', 'venv', '.venv',
  'dist', 'build', '.cache', 'coverage', '.turbo', 'target',
]);

const MAX_FILE_SIZE = 512 * 1024; // 512KB per file

/**
 * Ingest documents from a directory into a Forge project
 */
export async function ingestDocuments(sourcePath, options = {}) {
  const { project = 'default', glob, recursive = true } = options;
  const spinner = ora(`Scanning ${sourcePath}...`).start();

  // Discover files
  const files = discoverFiles(sourcePath, { glob, recursive });
  spinner.text = `Found ${files.length} files`;

  if (files.length === 0) {
    spinner.fail('No supported files found.');
    return;
  }

  // Load or create project
  let projectData = loadProject(project) || {
    name: project,
    created: new Date().toISOString(),
    updated: new Date().toISOString(),
    sources: [],
    documents: [],
    chunks: [],
    embeddings: [],
    stats: { totalDocs: 0, totalChunks: 0, totalTokensEstimate: 0 },
  };

  // Process each file
  let newDocs = 0;
  let newChunks = 0;

  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    spinner.text = `[${i + 1}/${files.length}] ${file.relative}`;

    try {
      const content = readFileSync(file.absolute, 'utf8');
      if (!content.trim()) continue;

      // Create document record
      const doc = {
        id: `doc_${Date.now()}_${i}`,
        path: file.relative,
        extension: file.extension,
        size: content.length,
        lines: content.split('\n').length,
        ingested: new Date().toISOString(),
        hash: simpleHash(content),
      };

      // Skip if already ingested (same hash)
      if (projectData.documents.some(d => d.hash === doc.hash)) continue;

      // Chunk the document
      const chunks = chunkDocument(content, {
        source: file.relative,
        docId: doc.id,
        extension: file.extension,
      });

      projectData.documents.push(doc);
      projectData.chunks.push(...chunks);
      newDocs++;
      newChunks += chunks.length;
    } catch (err) {
      // Skip files that can't be read
    }
  }

  // Generate embeddings for new chunks
  if (newChunks > 0) {
    spinner.text = `Embedding ${newChunks} chunks...`;
    const newChunkTexts = projectData.chunks.slice(-newChunks);
    const embeddings = await embedChunks(newChunkTexts);
    projectData.embeddings.push(...embeddings);
  }

  // Update stats
  projectData.stats.totalDocs = projectData.documents.length;
  projectData.stats.totalChunks = projectData.chunks.length;
  projectData.stats.totalTokensEstimate = projectData.chunks.reduce(
    (sum, c) => sum + Math.ceil(c.text.length / 4), 0
  );
  projectData.updated = new Date().toISOString();

  if (!projectData.sources.includes(sourcePath)) {
    projectData.sources.push(sourcePath);
  }

  // Save
  saveProject(projectData);
  spinner.succeed(
    `Ingested ${chalk.cyan(newDocs)} new documents (${chalk.cyan(newChunks)} chunks) into project "${chalk.green(project)}"`
  );

  console.log(chalk.gray(`  Total: ${projectData.stats.totalDocs} docs, ${projectData.stats.totalChunks} chunks, ~${projectData.stats.totalTokensEstimate} tokens`));
}

/**
 * Discover files in a directory
 */
function discoverFiles(rootPath, { glob: globPattern, recursive = true }) {
  const results = [];

  function walk(dir) {
    let entries;
    try { entries = readdirSync(dir, { withFileTypes: true }); } catch { return; }

    for (const entry of entries) {
      if (SKIP_DIRS.has(entry.name)) continue;
      if (entry.name.startsWith('.') && entry.name !== '.env.example' && entry.name !== '.env.template') continue;

      const fullPath = join(dir, entry.name);

      if (entry.isDirectory() && recursive) {
        walk(fullPath);
      } else if (entry.isFile()) {
        const ext = extname(entry.name).toLowerCase();
        if (!SUPPORTED_EXTENSIONS.has(ext)) continue;

        // Glob filter
        if (globPattern && !entry.name.match(globToRegex(globPattern))) continue;

        // Size check
        try {
          const stat = statSync(fullPath);
          if (stat.size > MAX_FILE_SIZE) continue;
        } catch { continue; }

        results.push({
          absolute: fullPath,
          relative: relative(rootPath, fullPath),
          extension: ext,
        });
      }
    }
  }

  // Handle single file
  try {
    if (statSync(rootPath).isFile()) {
      return [{
        absolute: rootPath,
        relative: rootPath.split('/').pop(),
        extension: extname(rootPath),
      }];
    }
  } catch {}

  walk(rootPath);
  return results;
}

function globToRegex(pattern) {
  const escaped = pattern.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*').replace(/\?/g, '.');
  return new RegExp(`^${escaped}$`, 'i');
}

function simpleHash(str) {
  let hash = 0;
  for (let i = 0; i < str.length; i++) {
    const char = str.charCodeAt(i);
    hash = ((hash << 5) - hash) + char;
    hash |= 0;
  }
  return hash.toString(36);
}
