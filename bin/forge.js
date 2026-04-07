#!/usr/bin/env node

// C6 Forge CLI — Knowledge ingestion, training, evaluation

import { readFileSync } from 'fs';
import { dirname, join } from 'path';
import { fileURLToPath } from 'url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const pkg = JSON.parse(readFileSync(join(__dirname, '..', 'package.json'), 'utf8'));

const args = process.argv.slice(2);
const command = args[0];
const flags = {};
const positional = [];

for (let i = 1; i < args.length; i++) {
  const arg = args[i];
  if (arg.startsWith('--')) {
    const [key, val] = arg.slice(2).split('=');
    flags[key] = val ?? args[++i] ?? true;
  } else {
    positional.push(arg);
  }
}

async function main() {
  switch (command) {
    case 'ingest': {
      const { ingestDocuments } = await import('../src/ingestion/pipeline.js');
      const source = positional[0] || flags.source || '.';
      const project = flags.project || 'default';
      await ingestDocuments(source, { project, glob: flags.glob, recursive: flags.recursive !== 'false' });
      break;
    }

    case 'train': {
      const { runTraining } = await import('../src/training/trainer.js');
      const project = positional[0] || flags.project || 'default';
      await runTraining(project, {
        method: flags.method || 'sft',
        baseModel: flags.model || 'deepseek-r1:8b',
        epochs: parseInt(flags.epochs || '3'),
        learningRate: parseFloat(flags.lr || '2e-5'),
      });
      break;
    }

    case 'eval': {
      const { runEvaluation } = await import('../src/evaluation/evaluator.js');
      const project = positional[0] || flags.project || 'default';
      await runEvaluation(project, { suite: flags.suite || 'default', model: flags.model });
      break;
    }

    case 'status': {
      const { getForgeStatus } = await import('../src/api/status.js');
      const status = await getForgeStatus();
      console.log(JSON.stringify(status, null, 2));
      break;
    }

    case 'serve': {
      const { startServer } = await import('../src/server.js');
      const port = parseInt(flags.port || '4200');
      startServer(port);
      break;
    }

    case 'projects': {
      const { listProjects } = await import('../src/ingestion/store.js');
      const projects = listProjects();
      if (projects.length === 0) {
        console.log('No projects. Run: c6-forge ingest ./docs --project=myproject');
      } else {
        for (const p of projects) {
          console.log(`  ${p.name}  ${p.documents} docs  ${p.chunks} chunks  ${p.updated}`);
        }
      }
      break;
    }

    case '--version':
    case '-v':
      console.log(`c6-forge v${pkg.version}`);
      break;

    case '--help':
    case '-h':
    case undefined:
      console.log(`
  C6 Forge v${pkg.version} — Build AI models grounded in your knowledge

  Commands:
    ingest <path>     Ingest documents into a knowledge base
    train <project>   Fine-tune a model on ingested knowledge
    eval <project>    Evaluate model against enterprise benchmarks
    projects          List all knowledge projects
    status            Show Forge system status
    serve             Start the Forge API server (default :4200)

  Ingest Options:
    --project=<name>     Project name (default: "default")
    --glob=<pattern>     File filter (e.g., "*.md")
    --recursive=false    Disable recursive scan

  Train Options:
    --method=<sft|lora|dpo>   Training method (default: sft)
    --model=<name>            Base model (default: deepseek-r1:8b)
    --epochs=<n>              Training epochs (default: 3)
    --lr=<rate>               Learning rate (default: 2e-5)

  Eval Options:
    --suite=<name>       Evaluation suite (default: "default")
    --model=<name>       Model to evaluate

  Environment:
    CORTEX_URL           Quantum Cortex endpoint (default: http://localhost:4100)
    FORGE_PORT           API server port (default: 4200)
    FORGE_DATA_DIR       Data directory (default: ./data)
`);
      break;

    default:
      console.error(`Unknown command: ${command}. Run c6-forge --help`);
      process.exit(1);
  }
}

main().catch(err => {
  console.error(`Error: ${err.message}`);
  process.exit(1);
});
