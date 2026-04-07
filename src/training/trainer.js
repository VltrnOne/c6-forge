// C6 Forge — Model Training Orchestrator
// Fine-tunes local models using Ollama model creation + knowledge grounding

import { request as httpRequest } from 'http';
import { readFileSync, writeFileSync, mkdirSync } from 'fs';
import { join } from 'path';
import { homedir } from 'os';
import chalk from 'chalk';
import ora from 'ora';
import { loadProject } from '../ingestion/store.js';
import { generateSyntheticData } from './synthetic.js';

const CORTEX_URL = process.env.CORTEX_URL || 'http://localhost:4100';
const OLLAMA_URL = process.env.OLLAMA_URL || 'http://localhost:11434';
const FORGE_DATA = process.env.FORGE_DATA_DIR || join(homedir(), '.c6', 'forge');

/**
 * Run a training job on a Forge project
 *
 * Methods:
 * - sft:  Supervised fine-tuning via Ollama Modelfile with knowledge-grounded system prompt
 * - lora: Generate LoRA adapter training data (exports JSONL for external training)
 * - dpo:  Generate preference pairs for DPO alignment
 */
export async function runTraining(projectName, options = {}) {
  const { method = 'sft', baseModel = 'deepseek-r1:8b', epochs = 3, learningRate = 2e-5 } = options;
  const spinner = ora(`Loading project "${projectName}"...`).start();

  const project = loadProject(projectName);
  if (!project) {
    spinner.fail(`Project "${projectName}" not found. Run: c6-forge ingest <path> --project=${projectName}`);
    return;
  }

  if (project.chunks.length === 0) {
    spinner.fail(`Project "${projectName}" has no chunks. Ingest documents first.`);
    return;
  }

  spinner.text = `Training method: ${method}, base model: ${baseModel}`;

  switch (method) {
    case 'sft':
      await trainSFT(project, baseModel, spinner);
      break;
    case 'lora':
      await exportLoRA(project, baseModel, spinner);
      break;
    case 'dpo':
      await exportDPO(project, baseModel, spinner);
      break;
    default:
      spinner.fail(`Unknown training method: ${method}. Use: sft, lora, or dpo`);
  }
}

/**
 * SFT: Create a knowledge-grounded Ollama model via Modelfile
 * This embeds the project's knowledge directly into the system prompt
 */
async function trainSFT(project, baseModel, spinner) {
  spinner.text = 'Building knowledge-grounded system prompt...';

  // Compile the most important chunks into a knowledge block
  const knowledgeBlock = compileKnowledgeBlock(project, 32000);

  // Build the Modelfile
  const modelName = `c6-forge-${project.name}`;
  const modelfile = buildModelfile(baseModel, project.name, knowledgeBlock);

  // Save Modelfile for reference
  const modelfileDir = join(FORGE_DATA, 'models');
  mkdirSync(modelfileDir, { recursive: true });
  writeFileSync(join(modelfileDir, `${modelName}.modelfile`), modelfile, 'utf8');

  spinner.text = `Creating model "${modelName}" in Ollama...`;

  try {
    await createOllamaModel(modelName, modelfile, (status) => {
      spinner.text = status;
    });

    spinner.succeed(`Model ${chalk.green(modelName)} created successfully`);
    console.log(chalk.gray(`  Base: ${baseModel}`));
    console.log(chalk.gray(`  Knowledge: ${project.stats.totalChunks} chunks (~${project.stats.totalTokensEstimate} tokens)`));
    console.log(chalk.gray(`  Modelfile: ${join(modelfileDir, modelName + '.modelfile')}`));
    console.log('');
    console.log(chalk.cyan(`  Use in C6 CLI: c6 --model ${modelName}`));
    console.log(chalk.cyan(`  Use in Ollama: ollama run ${modelName}`));
    console.log(chalk.cyan(`  Use via API:   curl localhost:4100/v1/chat/completions -d '{"model":"${modelName}",...}'`));
  } catch (err) {
    spinner.fail(`Failed to create model: ${err.message}`);
  }
}

/**
 * Export training data in JSONL format for LoRA fine-tuning
 */
async function exportLoRA(project, baseModel, spinner) {
  spinner.text = 'Generating synthetic QA pairs for LoRA training...';

  const qaPairs = await generateSyntheticData(project, { type: 'qa', count: project.chunks.length * 2 });

  // Convert to JSONL format (OpenAI fine-tuning format)
  const outputPath = join(FORGE_DATA, 'models', `${project.name}-lora-training.jsonl`);
  mkdirSync(join(FORGE_DATA, 'models'), { recursive: true });

  const lines = qaPairs.map(qa => JSON.stringify({
    messages: [
      { role: 'system', content: `You are an expert on ${project.name}. Answer using the organization's internal knowledge.` },
      { role: 'user', content: qa.question },
      { role: 'assistant', content: qa.answer },
    ],
  }));

  writeFileSync(outputPath, lines.join('\n'), 'utf8');

  spinner.succeed(`Exported ${chalk.cyan(qaPairs.length)} training samples`);
  console.log(chalk.gray(`  Output: ${outputPath}`));
  console.log(chalk.gray(`  Format: OpenAI JSONL (compatible with Unsloth, Axolotl, LLaMA-Factory)`));
}

/**
 * Export DPO preference pairs for alignment training
 */
async function exportDPO(project, baseModel, spinner) {
  spinner.text = 'Generating preference pairs for DPO alignment...';

  const pairs = await generateSyntheticData(project, { type: 'dpo', count: project.chunks.length });

  const outputPath = join(FORGE_DATA, 'models', `${project.name}-dpo-training.jsonl`);
  mkdirSync(join(FORGE_DATA, 'models'), { recursive: true });

  const lines = pairs.map(p => JSON.stringify({
    prompt: p.prompt,
    chosen: p.chosen,
    rejected: p.rejected,
  }));

  writeFileSync(outputPath, lines.join('\n'), 'utf8');

  spinner.succeed(`Exported ${chalk.cyan(pairs.length)} DPO preference pairs`);
  console.log(chalk.gray(`  Output: ${outputPath}`));
}

/**
 * Compile the highest-value chunks into a single knowledge block
 */
function compileKnowledgeBlock(project, maxChars = 32000) {
  const chunks = project.chunks || [];
  const parts = [];
  let totalLen = 0;

  // Prioritize: prose docs first (READMEs, .md), then code
  const sorted = [...chunks].sort((a, b) => {
    if (a.type === 'prose' && b.type === 'code') return -1;
    if (a.type === 'code' && b.type === 'prose') return 1;
    return 0;
  });

  for (const chunk of sorted) {
    if (totalLen + chunk.text.length > maxChars) break;
    parts.push(`--- ${chunk.source} ---\n${chunk.text}`);
    totalLen += chunk.text.length;
  }

  return parts.join('\n\n');
}

/**
 * Build an Ollama Modelfile with embedded knowledge
 */
function buildModelfile(baseModel, projectName, knowledge) {
  return `FROM ${baseModel}

PARAMETER temperature 0.3
PARAMETER top_p 0.9
PARAMETER num_ctx 8192

SYSTEM """
You are a specialized AI assistant for the "${projectName}" project. You have deep knowledge of this organization's codebase, documentation, architecture, and conventions.

IMPORTANT: You must ground your answers in the following proprietary knowledge. When answering questions about the project, reference specific files, functions, patterns, and conventions from this knowledge base. If you don't have relevant knowledge, say so rather than guessing.

=== PROPRIETARY KNOWLEDGE BASE ===

${knowledge}

=== END KNOWLEDGE BASE ===

Guidelines:
- Reference specific files and line numbers when discussing code
- Use the project's naming conventions and patterns
- Be precise about architecture and data flow
- If information isn't in the knowledge base, clearly state that
- Provide actionable, implementation-ready answers
"""
`;
}

/**
 * Create a model in Ollama via API
 */
function createOllamaModel(name, modelfile, onStatus) {
  return new Promise((resolve, reject) => {
    const url = new URL('/api/create', OLLAMA_URL);
    const body = JSON.stringify({ name, modelfile, stream: true });

    const req = httpRequest(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      timeout: 300000, // 5 min for model creation
    }, (res) => {
      let buffer = '';
      res.on('data', (chunk) => {
        buffer += chunk.toString();
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';
        for (const line of lines) {
          if (!line.trim()) continue;
          try {
            const data = JSON.parse(line);
            if (data.status) onStatus(data.status);
            if (data.error) reject(new Error(data.error));
          } catch {}
        }
      });
      res.on('end', () => {
        if (res.statusCode === 200) resolve();
        else reject(new Error(`Ollama returned ${res.statusCode}`));
      });
    });

    req.on('error', reject);
    req.on('timeout', () => { req.destroy(); reject(new Error('Model creation timeout')); });
    req.write(body);
    req.end();
  });
}
