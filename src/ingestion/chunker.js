// C6 Forge — Intelligent Document Chunker
// Splits documents into semantically meaningful chunks for embedding

const CHUNK_SIZE = 1200;      // Target chars per chunk
const CHUNK_OVERLAP = 200;    // Overlap between chunks for context continuity
const MIN_CHUNK_SIZE = 100;   // Don't create tiny chunks

/**
 * Chunk a document into overlapping segments
 * Uses semantic-aware splitting: respects code blocks, paragraphs, and function boundaries
 */
export function chunkDocument(content, meta = {}) {
  const { source, docId, extension } = meta;
  const isCode = isCodeFile(extension);
  const chunks = [];

  if (isCode) {
    // Code-aware chunking: split on function/class boundaries
    const segments = splitCodeSemantically(content);
    for (let i = 0; i < segments.length; i++) {
      chunks.push({
        id: `${docId}_chunk_${i}`,
        docId,
        source,
        index: i,
        text: segments[i].text,
        startLine: segments[i].startLine,
        endLine: segments[i].endLine,
        type: 'code',
      });
    }
  } else {
    // Prose chunking: split on paragraphs, then merge to target size
    const segments = splitProseSemantically(content);
    for (let i = 0; i < segments.length; i++) {
      chunks.push({
        id: `${docId}_chunk_${i}`,
        docId,
        source,
        index: i,
        text: segments[i],
        startLine: null,
        endLine: null,
        type: 'prose',
      });
    }
  }

  return chunks;
}

/**
 * Split code files on function/class/block boundaries
 */
function splitCodeSemantically(content) {
  const lines = content.split('\n');
  const segments = [];
  let current = [];
  let startLine = 1;

  // Patterns that indicate a new logical block
  const blockStarters = /^(?:export\s+)?(?:function|class|const\s+\w+\s*=\s*(?:async\s+)?(?:\(|function)|def\s+|async\s+def\s+|pub\s+fn\s+|fn\s+|impl\s+|struct\s+|enum\s+|interface\s+|type\s+|contract\s+|module\s+|describe\(|it\(|test\()/;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const trimmed = line.trim();

    // Check if this line starts a new block and current chunk is big enough
    if (trimmed && blockStarters.test(trimmed) && current.length > 5) {
      const text = current.join('\n');
      if (text.trim().length >= MIN_CHUNK_SIZE) {
        segments.push({ text, startLine, endLine: startLine + current.length - 1 });
      }
      current = [];
      startLine = i + 1;
    }

    current.push(line);

    // Force split if chunk gets too large
    if (current.join('\n').length > CHUNK_SIZE * 1.5) {
      const text = current.join('\n');
      segments.push({ text, startLine, endLine: startLine + current.length - 1 });
      // Keep overlap
      const overlapLines = Math.ceil(CHUNK_OVERLAP / 80);
      current = current.slice(-overlapLines);
      startLine = i + 1 - overlapLines + 1;
    }
  }

  // Remaining
  if (current.length > 0) {
    const text = current.join('\n');
    if (text.trim().length >= MIN_CHUNK_SIZE) {
      segments.push({ text, startLine, endLine: startLine + current.length - 1 });
    }
  }

  return segments;
}

/**
 * Split prose/markdown on paragraph and section boundaries
 */
function splitProseSemantically(content) {
  // Split on double newlines (paragraphs) or markdown headers
  const rawSegments = content.split(/\n(?=#{1,6}\s)|\n\n+/);
  const chunks = [];
  let buffer = '';

  for (const segment of rawSegments) {
    const trimmed = segment.trim();
    if (!trimmed) continue;

    if (buffer.length + trimmed.length + 2 <= CHUNK_SIZE) {
      buffer += (buffer ? '\n\n' : '') + trimmed;
    } else {
      if (buffer.length >= MIN_CHUNK_SIZE) {
        chunks.push(buffer);
      }
      // Start new buffer, include overlap from end of previous
      if (buffer.length > CHUNK_OVERLAP) {
        const overlap = buffer.slice(-CHUNK_OVERLAP);
        buffer = overlap + '\n\n' + trimmed;
      } else {
        buffer = trimmed;
      }
    }
  }

  if (buffer.trim().length >= MIN_CHUNK_SIZE) {
    chunks.push(buffer);
  }

  // Handle case where entire doc is one chunk
  if (chunks.length === 0 && content.trim().length > 0) {
    chunks.push(content.trim());
  }

  return chunks;
}

function isCodeFile(ext) {
  return ['.js', '.ts', '.jsx', '.tsx', '.py', '.rs', '.go', '.sol', '.sh', '.bash', '.sql', '.prisma', '.graphql', '.proto'].includes(ext);
}
