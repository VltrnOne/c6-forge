// C6 Forge — Synthetic Data Generator
// Generates training data (QA pairs, DPO preferences) from ingested knowledge

import { request as httpRequest } from 'http';

const CORTEX_URL = process.env.CORTEX_URL || 'http://localhost:4100';

/**
 * Generate synthetic training data from project chunks
 * @param {object} project - The Forge project
 * @param {object} options - { type: 'qa' | 'dpo', count: number }
 * @returns {Array} Generated training samples
 */
export async function generateSyntheticData(project, options = {}) {
  const { type = 'qa', count = 50 } = options;
  const chunks = project.chunks || [];

  if (type === 'qa') {
    return generateQAPairs(chunks, count);
  } else if (type === 'dpo') {
    return generateDPOPairs(chunks, count);
  }

  return [];
}

/**
 * Generate QA pairs from knowledge chunks
 * Uses Cortex if available, otherwise uses template-based generation
 */
async function generateQAPairs(chunks, count) {
  const pairs = [];
  const useAI = await isCortexAvailable();

  for (let i = 0; i < Math.min(count, chunks.length); i++) {
    const chunk = chunks[i];
    if (chunk.text.length < 100) continue;

    if (useAI) {
      try {
        const generated = await generateWithCortex(
          `Given this documentation/code snippet, generate a question-answer pair that tests understanding of it. The question should be specific and the answer should reference the content directly.\n\nSnippet from "${chunk.source}":\n${chunk.text.slice(0, 2000)}\n\nRespond in JSON: {"question": "...", "answer": "..."}`
        );
        const parsed = extractJSON(generated);
        if (parsed?.question && parsed?.answer) {
          pairs.push(parsed);
          continue;
        }
      } catch {}
    }

    // Template fallback
    pairs.push(generateTemplateQA(chunk));
  }

  return pairs;
}

/**
 * Generate DPO preference pairs
 * Creates (prompt, chosen, rejected) triples for alignment
 */
async function generateDPOPairs(chunks, count) {
  const pairs = [];

  for (let i = 0; i < Math.min(count, chunks.length); i++) {
    const chunk = chunks[i];
    if (chunk.text.length < 100) continue;

    const qa = generateTemplateQA(chunk);

    // "Chosen" = grounded answer referencing the actual content
    // "Rejected" = vague, generic answer that doesn't use the knowledge
    pairs.push({
      prompt: qa.question,
      chosen: qa.answer,
      rejected: generateGenericAnswer(qa.question, chunk.source),
    });
  }

  return pairs;
}

/**
 * Template-based QA generation (no AI needed)
 */
function generateTemplateQA(chunk) {
  const source = chunk.source || 'unknown';
  const text = chunk.text;

  if (chunk.type === 'code') {
    // Extract function/class names from code
    const fnMatch = text.match(/(?:function|def|fn|const|class)\s+(\w+)/);
    const name = fnMatch ? fnMatch[1] : 'this component';

    return {
      question: `What does ${name} in ${source} do and how does it work?`,
      answer: `In ${source}, ${name} is implemented as follows:\n\n${text.slice(0, 800)}\n\nThis code handles the core logic for ${name}, including its parameters and return values as shown above.`,
    };
  }

  // Prose: use first sentence as basis for question
  const firstSentence = text.split(/[.!?\n]/)[0]?.trim() || '';
  const topic = firstSentence.slice(0, 80);

  return {
    question: `Explain the following from the documentation: "${topic}"`,
    answer: `According to the documentation in ${source}:\n\n${text.slice(0, 800)}`,
  };
}

/**
 * Generate a generic/vague answer (the "rejected" response for DPO)
 */
function generateGenericAnswer(question, source) {
  return `I'm not entirely sure about the specifics of that. Generally speaking, this would depend on the implementation details. You might want to check the documentation or source code in ${source} for more information.`;
}

/**
 * Call Cortex for AI-generated synthetic data
 */
function generateWithCortex(prompt) {
  return new Promise((resolve, reject) => {
    const url = new URL('/v1/chat/completions', CORTEX_URL);
    const body = JSON.stringify({
      messages: [{ role: 'user', content: prompt }],
      max_tokens: 500,
      temperature: 0.7,
    });

    const req = httpRequest(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      timeout: 30000,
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
    req.on('timeout', () => { req.destroy(); reject(new Error('Timeout')); });
    req.write(body);
    req.end();
  });
}

async function isCortexAvailable() {
  try {
    await new Promise((resolve, reject) => {
      const url = new URL('/health', CORTEX_URL);
      const req = httpRequest(url, { method: 'GET', timeout: 3000 }, (res) => {
        resolve(res.statusCode >= 200 && res.statusCode < 400);
      });
      req.on('error', () => resolve(false));
      req.on('timeout', () => { req.destroy(); resolve(false); });
      req.end();
    });
    return true;
  } catch { return false; }
}

function extractJSON(text) {
  // Try to extract JSON from text that might have markdown formatting
  const jsonMatch = text.match(/\{[\s\S]*?\}/);
  if (jsonMatch) {
    try { return JSON.parse(jsonMatch[0]); } catch {}
  }
  return null;
}
