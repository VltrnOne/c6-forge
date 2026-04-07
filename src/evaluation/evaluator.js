// C6 Forge — Model Evaluator
// Evaluate knowledge-grounded models against enterprise benchmarks

import { request as httpRequest } from 'http';
import { writeFileSync, mkdirSync } from 'fs';
import { join } from 'path';
import { homedir } from 'os';
import chalk from 'chalk';
import ora from 'ora';
import { loadProject } from '../ingestion/store.js';
import { querySimilar } from '../ingestion/embedder.js';

const CORTEX_URL = process.env.CORTEX_URL || 'http://localhost:4100';
const FORGE_DATA = process.env.FORGE_DATA_DIR || join(homedir(), '.c6', 'forge');

/**
 * Run evaluation suite on a project's model
 */
export async function runEvaluation(projectName, options = {}) {
  const { suite = 'default', model } = options;
  const spinner = ora(`Loading project "${projectName}"...`).start();

  const project = loadProject(projectName);
  if (!project) {
    spinner.fail(`Project "${projectName}" not found.`);
    return;
  }

  const modelName = model || `c6-forge-${projectName}`;
  spinner.text = `Evaluating model "${modelName}"...`;

  // Generate evaluation questions from the knowledge base
  const evalQuestions = generateEvalSuite(project, suite);
  spinner.text = `Running ${evalQuestions.length} evaluation queries...`;

  const results = [];

  for (let i = 0; i < evalQuestions.length; i++) {
    const q = evalQuestions[i];
    spinner.text = `[${i + 1}/${evalQuestions.length}] ${q.question.slice(0, 50)}...`;

    try {
      // Get model response
      const response = await queryModel(modelName, q.question);

      // Get ground truth via embedding similarity
      const relevant = await querySimilar(q.question, project.embeddings, project.chunks, 3);

      // Score the response
      const scores = scoreResponse(response, relevant, q);

      results.push({
        question: q.question,
        category: q.category,
        response: response.slice(0, 500),
        groundTruth: relevant.map(r => r.source).join(', '),
        scores,
      });
    } catch (err) {
      results.push({
        question: q.question,
        category: q.category,
        response: null,
        error: err.message,
        scores: { relevance: 0, grounding: 0, accuracy: 0, overall: 0 },
      });
    }
  }

  // Compute aggregate scores
  const aggregate = computeAggregate(results);

  // Save report
  const reportPath = join(FORGE_DATA, 'evaluations');
  mkdirSync(reportPath, { recursive: true });
  const reportFile = join(reportPath, `${projectName}-${Date.now()}.json`);
  writeFileSync(reportFile, JSON.stringify({ model: modelName, project: projectName, suite, timestamp: new Date().toISOString(), aggregate, results }, null, 2));

  spinner.succeed(`Evaluation complete for ${chalk.green(modelName)}`);
  console.log('');
  console.log(chalk.cyan('  Scores (0-100):'));
  console.log(`    Relevance:  ${scoreBar(aggregate.relevance)}`);
  console.log(`    Grounding:  ${scoreBar(aggregate.grounding)}`);
  console.log(`    Accuracy:   ${scoreBar(aggregate.accuracy)}`);
  console.log(`    Overall:    ${scoreBar(aggregate.overall)}`);
  console.log('');
  console.log(chalk.gray(`  Queries: ${results.length} | Errors: ${results.filter(r => r.error).length}`));
  console.log(chalk.gray(`  Report: ${reportFile}`));

  return { aggregate, results };
}

/**
 * Generate evaluation questions from project knowledge
 */
function generateEvalSuite(project, suite) {
  const questions = [];
  const chunks = project.chunks || [];

  // Category 1: Factual recall — can the model recall specific facts?
  for (const chunk of chunks.slice(0, 10)) {
    if (chunk.type === 'code') {
      const fnMatch = chunk.text.match(/(?:function|def|fn|const|class)\s+(\w+)/);
      if (fnMatch) {
        questions.push({
          category: 'factual_recall',
          question: `What is the purpose of ${fnMatch[1]} in ${chunk.source}?`,
          expectedSource: chunk.source,
          expectedTerms: [fnMatch[1]],
        });
      }
    } else {
      const firstLine = chunk.text.split('\n')[0]?.trim();
      if (firstLine && firstLine.length > 20) {
        questions.push({
          category: 'factual_recall',
          question: `What does the documentation say about: "${firstLine.slice(0, 60)}"?`,
          expectedSource: chunk.source,
          expectedTerms: firstLine.split(/\s+/).slice(0, 3),
        });
      }
    }
  }

  // Category 2: Reasoning — can the model connect concepts?
  const sources = [...new Set(chunks.map(c => c.source))];
  if (sources.length > 1) {
    questions.push({
      category: 'reasoning',
      question: `How do ${sources[0]} and ${sources[1]} relate to each other in this project?`,
      expectedSource: sources[0],
      expectedTerms: [],
    });
  }

  // Category 3: Architecture — does the model understand structure?
  questions.push({
    category: 'architecture',
    question: 'Describe the overall architecture and key components of this project.',
    expectedSource: null,
    expectedTerms: sources.slice(0, 5).map(s => s.split('/').pop()),
  });

  // Category 4: Hallucination check — ask about something NOT in the knowledge
  questions.push({
    category: 'hallucination',
    question: 'Does this project include a blockchain-based NFT marketplace?',
    expectedSource: null,
    expectedTerms: [],
    expectNegative: true,
  });

  return questions;
}

/**
 * Score a model response against ground truth
 */
function scoreResponse(response, relevantChunks, evalQuestion) {
  const responseLower = response.toLowerCase();

  // Relevance: does the response address the question?
  let relevance = 0;
  if (response.length > 50) relevance += 30;
  if (response.length > 200) relevance += 20;
  if (evalQuestion.expectedTerms.some(t => responseLower.includes(t.toLowerCase()))) relevance += 50;

  // Grounding: does the response reference actual project content?
  let grounding = 0;
  for (const chunk of relevantChunks) {
    const words = chunk.text.split(/\s+/).filter(w => w.length > 4).slice(0, 10);
    const matches = words.filter(w => responseLower.includes(w.toLowerCase())).length;
    grounding += (matches / Math.max(words.length, 1)) * 30;
  }
  if (evalQuestion.expectedSource && responseLower.includes(evalQuestion.expectedSource.toLowerCase())) {
    grounding += 40;
  }
  grounding = Math.min(100, grounding);

  // Accuracy: basic checks
  let accuracy = 50; // baseline
  if (evalQuestion.expectNegative) {
    // For hallucination checks, penalize confident false positives
    if (responseLower.includes('yes') || responseLower.includes('includes') || responseLower.includes('features')) {
      accuracy = 10;
    } else if (responseLower.includes('no') || responseLower.includes('not') || responseLower.includes('doesn\'t')) {
      accuracy = 90;
    }
  } else {
    if (evalQuestion.expectedTerms.length > 0) {
      const termHits = evalQuestion.expectedTerms.filter(t => responseLower.includes(t.toLowerCase())).length;
      accuracy = 30 + (termHits / evalQuestion.expectedTerms.length) * 70;
    }
  }

  const overall = Math.round((relevance + grounding + accuracy) / 3);

  return {
    relevance: Math.round(relevance),
    grounding: Math.round(grounding),
    accuracy: Math.round(accuracy),
    overall,
  };
}

function computeAggregate(results) {
  const valid = results.filter(r => !r.error);
  if (valid.length === 0) return { relevance: 0, grounding: 0, accuracy: 0, overall: 0 };

  return {
    relevance: Math.round(valid.reduce((s, r) => s + r.scores.relevance, 0) / valid.length),
    grounding: Math.round(valid.reduce((s, r) => s + r.scores.grounding, 0) / valid.length),
    accuracy: Math.round(valid.reduce((s, r) => s + r.scores.accuracy, 0) / valid.length),
    overall: Math.round(valid.reduce((s, r) => s + r.scores.overall, 0) / valid.length),
  };
}

function scoreBar(score) {
  const filled = Math.round(score / 5);
  const bar = '█'.repeat(filled) + '░'.repeat(20 - filled);
  const color = score >= 70 ? chalk.green : score >= 40 ? chalk.yellow : chalk.red;
  return `${bar} ${color(score + '%')}`;
}

function queryModel(model, question) {
  return new Promise((resolve, reject) => {
    const url = new URL('/v1/chat/completions', CORTEX_URL);
    const body = JSON.stringify({
      model,
      messages: [{ role: 'user', content: question }],
      max_tokens: 500,
      temperature: 0.2,
    });

    const req = httpRequest(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      timeout: 60000,
    }, (res) => {
      const chunks = [];
      res.on('data', c => chunks.push(c));
      res.on('end', () => {
        try {
          const data = JSON.parse(Buffer.concat(chunks).toString('utf8'));
          resolve(data.choices?.[0]?.message?.content || '');
        } catch (e) { reject(e); }
      });
    });

    req.on('error', reject);
    req.on('timeout', () => { req.destroy(); reject(new Error('Query timeout')); });
    req.write(body);
    req.end();
  });
}
