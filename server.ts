import express from "express";
import path from "path";
import multer from "multer";
import { createRequire } from "module";
import dotenv from "dotenv";

dotenv.config();

const require = createRequire(import.meta.url);

async function extractTextFromPdf(buffer: Buffer): Promise<{ pageNum: number; text: string }[]> {
  const pdfParseModule = require("pdf-parse");
  const pages: { pageNum: number; text: string }[] = [];

  // 1. Check if the class-based PDFParse is available (as in version 2.x)
  if (pdfParseModule && typeof pdfParseModule.PDFParse === "function") {
    try {
      console.log("Using class-based PDFParse parser...");
      const parser = new pdfParseModule.PDFParse({ data: buffer });
      const result = await parser.getText();
      if (result && Array.isArray(result.pages)) {
        for (const p of result.pages) {
          pages.push({
            pageNum: p.num || 1,
            text: p.text || ""
          });
        }
        return pages;
      }
    } catch (err: any) {
      console.error("PDFParse class parser failed, falling back to function-based parsing:", err.message || err);
    }
  }

  // 2. Fallback to function-based pdf-parse
  const pdfFunc = typeof pdfParseModule === "function"
    ? pdfParseModule
    : (pdfParseModule?.default || (pdfParseModule && typeof pdfParseModule === "object" ? pdfParseModule : null));

  if (typeof pdfFunc === "function") {
    console.log("Using regular pdf-parse function...");
    const tempPages: { pageNum: number; text: string }[] = [];
    const options = {
      pagerender: async function (pageData: any) {
        const textContent = await pageData.getTextContent();
        let text = "";
        let lastY = 0;
        for (const item of textContent.items) {
          if (lastY === item.transform[5] || !lastY) {
            text += item.str + " ";
          } else {
            text += "\n" + item.str + " ";
          }
          lastY = item.transform[5];
        }
        tempPages.push({ pageNum: pageData.pageIndex + 1, text: text.trim() });
        return text;
      }
    };
    try {
      await pdfFunc(buffer, options);
      if (tempPages.length > 0) {
        return tempPages;
      }
    } catch (err: any) {
      console.error("pdfFunc with pagerender failed:", err.message || err);
    }

    // Secondary fallback for function-based pdf-parse without options
    try {
      const parsed = await pdfFunc(buffer);
      if (parsed && parsed.text) {
        return [{ pageNum: 1, text: parsed.text }];
      }
    } catch (err: any) {
      console.error("pdfFunc standard parse failed:", err.message || err);
    }
  }

  throw new Error("No compatible PDF parser found or parsing failed");
}
import { createServer as createViteServer } from "vite";
import { OpenAI } from "openai";
import { GoogleGenAI } from "@google/genai";

let aiGen: GoogleGenAI | null = null;
function getGeminiClient() {
  if (!aiGen) {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      console.warn("WARNING: GEMINI_API_KEY environment variable is not set. Built-in Gemini features may fail.");
    }
    aiGen = new GoogleGenAI({
      apiKey: apiKey || "",
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        }
      }
    });
  }
  return aiGen;
}

async function getGeminiEmbeddings(texts: string[]): Promise<number[][]> {
  const client = getGeminiClient();
  const results: number[][] = [];
  
  // Batch requests in small sets of 5 to respect Gemini API rate limits and avoid 429 exceptions
  const batchSize = 5;
  for (let i = 0; i < texts.length; i += batchSize) {
    const batch = texts.slice(i, i + batchSize);
    const batchPromises = batch.map(async (text) => {
      const res = await client.models.embedContent({
        model: "gemini-embedding-2-preview",
        contents: text
      });
      const r = res as any;
      let values: number[] | null = null;
      if (r.embedding && Array.isArray(r.embedding.values)) {
        values = r.embedding.values;
      } else if (r.embedding && Array.isArray(r.embedding)) {
        values = r.embedding;
      } else if (Array.isArray(r.embeddings) && r.embeddings[0]) {
        const first = r.embeddings[0];
        if (first && Array.isArray(first.values)) {
          values = first.values;
        } else if (Array.isArray(first)) {
          values = first;
        }
      }
      
      if (values && values.length > 0) {
        return values;
      }
      throw new Error("Invalid response from Gemini embedding API");
    });
    
    const batchResults = await Promise.all(batchPromises);
    results.push(...batchResults);
    
    // Slight pause between batches to prevent API burst limits
    if (i + batchSize < texts.length) {
      await new Promise(resolve => setTimeout(resolve, 80));
    }
  }
  return results;
}

interface Chunk {
  id: string;
  source: string;
  page: number;
  text: string;
  embedding?: number[];
  tfidf?: Record<string, number>;
}

// In-memory document slice database
let compiledChunks: Chunk[] = [];
let uploadHistory: { name: string; size: number; pages: number; chunks: number }[] = [];

const app = express();
const PORT = 3000;

// Configure JSON and form parsing
app.use(express.json());
app.use(express.urlencoded({ extended: true }));

// Setup multer in-memory file storage
const storage = multer.memoryStorage();
const upload = multer({
  storage: storage,
  limits: { fileSize: 10 * 1024 * 1024 } // 10MB limit
});

// Helper: Standard clean text function
function cleanText(text: string): string {
  return text
    .replace(/[ \t]+/g, " ")
    .replace(/\n\s*\n+/g, "\n\n")
    .trim();
}

// Helper: Chunk splitter (equivalent to RecursiveCharacterTextSplitter)
function splitIntoChunks(text: string, chunkSize = 1000, chunkOverlap = 200): string[] {
  const chunks: string[] = [];
  const words = text.split(/\s+/);
  let currentChunk: string[] = [];
  let currentLen = 0;

  for (const word of words) {
    currentChunk.push(word);
    currentLen += word.length + 1; // approximate chars

    if (currentLen >= chunkSize) {
      chunks.push(currentChunk.join(" "));
      // Overlap processing: keep last 30% of words for context preservation
      const overlapCount = Math.floor(currentChunk.length * (chunkOverlap / chunkSize));
      currentChunk = currentChunk.slice(-Math.max(1, overlapCount));
      currentLen = currentChunk.join(" ").length;
    }
  }

  if (currentChunk.length > 0) {
    chunks.push(currentChunk.join(" "));
  }

  return chunks.filter(c => c.trim().length > 10);
}

// Mathematical Helper: TF-IDF vector builder for offline free mode
function computeTfidfSimilarity(query: string, chunks: Chunk[]): { chunk: Chunk; score: number }[] {
  // Simple alphanumeric tokenizer helper
  const tokenize = (text: string) => text.toLowerCase().match(/\b[a-z0-9]{3,}\b/g) || [];
  
  // Calculate term occurrences and Document Frequencies (DF)
  const df: Record<string, number> = {};
  const N = chunks.length;

  const chunkTokens = chunks.map(chunk => {
    const tokens = tokenize(chunk.text);
    const uniqueTokens = new Set(tokens);
    uniqueTokens.forEach(t => {
      df[t] = (df[t] || 0) + 1;
    });
    return { chunk, tokens };
  });

  // Calculate TF-IDF vectors for each chunk
  const processedChunks = chunkTokens.map(({ chunk, tokens }) => {
    const tf: Record<string, number> = {};
    tokens.forEach(t => {
      tf[t] = (tf[t] || 0) + 1;
    });

    const tfidf: Record<string, number> = {};
    let length = 0;
    Object.entries(tf).forEach(([term, count]) => {
      const idf = Math.log(1 + N / (df[term] || 1));
      tfidf[term] = count * idf;
      length += tfidf[term] * tfidf[term];
    });

    return { chunk, tfidf, length: Math.sqrt(length) };
  });

  // Tokenize user query
  const queryTokens = tokenize(query);
  const queryTf: Record<string, number> = {};
  queryTokens.forEach(t => {
    queryTf[t] = (queryTf[t] || 0) + 1;
  });

  const queryVector: Record<string, number> = {};
  let queryLength = 0;
  Object.entries(queryTf).forEach(([term, count]) => {
    const idf = Math.log(1 + N / (df[term] || 1));
    queryVector[term] = count * idf;
    queryLength += queryVector[term] * queryVector[term];
  });
  const queryLengthSqrt = Math.sqrt(queryLength);

  // Compute Cosine Similarity
  return processedChunks.map(({ chunk, tfidf, length }) => {
    if (length === 0 || queryLengthSqrt === 0) return { chunk, score: 0 };
    let dotProduct = 0;
    Object.entries(queryVector).forEach(([term, weight]) => {
      dotProduct += weight * (tfidf[term] || 0);
    });
    const score = dotProduct / (length * queryLengthSqrt);
    return { chunk, score };
  });
}

// Cosine similarity for real vector embeddings
function cosineSimilarity(vecA: number[], vecB: number[]): number {
  let dotProduct = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < vecA.length; i++) {
    dotProduct += vecA[i] * vecB[i];
    normA += vecA[i] * vecA[i];
    normB += vecB[i] * vecB[i];
  }
  if (normA === 0 || normB === 0) return 0;
  return dotProduct / (Math.sqrt(normA) * Math.sqrt(normB));
}

// -----------------------------------------------------------------------------
// CORE RAG ENDPOINTS
// -----------------------------------------------------------------------------

// 1. Upload status and history retrieval
app.get("/api/status", (req, res) => {
  res.json({
    indexedChunks: compiledChunks.length,
    files: uploadHistory
  });
});

// 2. Clear server memory
app.post("/api/clear", (req, res) => {
  compiledChunks = [];
  uploadHistory = [];
  res.json({ status: "cleared" });
});

// 2c. Loads sample document chunks into memory
app.post("/api/load-sample", async (req, res) => {
  const sampleChunks = [
    {
      id: "RAG_Guide_p1_c1",
      source: "RAG_Primer_Guide.pdf",
      page: 1,
      text: "Retrieval-Augmented Generation (RAG) is an architectural framework that optimizes Large Language Model (LLM) responses by querying external, reliable custom knowledge sources prior to answering. RAG ensures that the model outputs up-to-date and specific factual claims rather than relying on stale or purely training-based parametric memory patterns. This creates verifiable citation traces for human cross-verification."
    },
    {
      id: "RAG_Guide_p1_c2",
      source: "RAG_Primer_Guide.pdf",
      page: 1,
      text: "The core RAG sequence consists of three pipeline modules: Ingestion, Retrieval, and Synthesis. Ingestion crawls and segments raw text streams into smaller overlap intervals (e.g., 500-1000 characters). Retrieval computes query similarity against raw sections or vector spaces using TF-IDF or text embedding models. Synthesis formats the retrieved top-k context passages alongside the original payload prompt for LLM consumption."
    },
    {
      id: "RAG_Guide_p2_c1",
      source: "RAG_Primer_Guide.pdf",
      page: 2,
      text: "Our research assistant operates two distinct indexing approaches. Mode A uses specialized TF-IDF (Term Frequency-Inverse Document Frequency) calculations combined with Cosine Similarity math. It is completely free, secure, and processes all patterns purely client/server-side. Mode B integrates OpenAI's 'text-embedding-ada-002' to map questions into 1536-dimensional semantic spaces, providing high-fidelity match precision."
    }
  ];

  const aiProvider = req.body.aiProvider || "gemini";
  const useEmbeddings = req.body.useEmbeddings === true || req.body.useEmbeddings === "true";
  const openaiKey = (req.body.openaiApiKey || process.env.OPENAI_API_KEY || "").trim();

  const hasGeminiKey = !!process.env.GEMINI_API_KEY;
  if (useEmbeddings) {
    if (aiProvider === "gemini") {
      if (!hasGeminiKey) {
        console.log("No GEMINI_API_KEY set; loading sample guide without embeddings.");
      } else {
        try {
          console.log("Generating sample Gemini embeddings...");
          const vectors = await getGeminiEmbeddings(sampleChunks.map(c => c.text));
          for (let k = 0; k < sampleChunks.length; k++) {
            (sampleChunks[k] as any).embedding = vectors[k];
          }
        } catch (embErr: any) {
          console.warn("Could not generate Gemini embeddings for sample file, continuing without embeddings:", embErr.message);
        }
      }
    } else if (aiProvider === "openai" && openaiKey) {
      try {
        const openai = new OpenAI({ apiKey: openaiKey });
        const response = await openai.embeddings.create({
          model: "text-embedding-ada-002",
          input: sampleChunks.map(c => c.text)
        });
        for (let k = 0; k < sampleChunks.length; k++) {
          (sampleChunks[k] as any).embedding = response.data[k].embedding;
        }
      } catch (embErr: any) {
        console.warn("Could not generate OpenAI embeddings for sample file, continuing without embeddings:", embErr.message);
      }
    }
  }

  compiledChunks = compiledChunks.concat(sampleChunks);
  uploadHistory.push({
    name: "RAG_Primer_Guide.pdf",
    size: 0.12,
    pages: 2,
    chunks: sampleChunks.length
  });

  res.json({
    success: true,
    chunksCreated: sampleChunks.length,
    totalChunks: compiledChunks.length
  });
});

// 3. Document ingestion: processes real PDFs, extracts pages using pdf-parse, chunks them
app.post("/api/upload", upload.array("files"), async (req: express.Request, res: express.Response): Promise<any> => {
  try {
    const files = req.files as Express.Multer.File[];
    if (!files || files.length === 0) {
      return res.status(400).json({ error: "No files uploaded" });
    }

    const aiProvider = req.body.aiProvider || "gemini";
    const useEmbeddings = req.body.useEmbeddings === "true";
    const openaiKey = (req.body.openaiApiKey || process.env.OPENAI_API_KEY || "").trim();

    const newlyParsedChunks: Chunk[] = [];

    for (const file of files) {
      const filename = file.originalname;
      const sizeMb = file.size / (1024 * 1024);

      let pages: { pageNum: number; text: string }[] = [];
      try {
        pages = await extractTextFromPdf(file.buffer);
      } catch (pdfErr) {
        console.error(`Error parsing PDF ${filename}:`, pdfErr);
        continue; // skip failed files safely
      }

      // Process and chunk extracted pages
      let fileChunksCount = 0;
      for (const page of pages) {
        if (!page.text || page.text.trim().length === 0) continue;
        const normalized = cleanText(page.text);
        const textChunks = splitIntoChunks(normalized);

        for (let i = 0; i < textChunks.length; i++) {
          newlyParsedChunks.push({
            id: `${filename}_p${page.pageNum}_c${i + 1}`,
            source: filename,
            page: page.pageNum,
            text: textChunks[i]
          });
          fileChunksCount++;
        }
      }

      uploadHistory.push({
        name: filename,
        size: sizeMb,
        pages: pages.length || 1,
        chunks: fileChunksCount
      });
    }

    // Embed all chunks if active
    const hasGeminiKey = !!process.env.GEMINI_API_KEY;
    if (useEmbeddings && newlyParsedChunks.length > 0) {
      if (aiProvider === "gemini") {
        if (!hasGeminiKey) {
          console.log("No GEMINI_API_KEY set; skipping embeddings generation. Running in local/offline index mode.");
        } else {
          try {
            console.log(`Generating real Gemini embeddings for ${newlyParsedChunks.length} chunks...`);
            const texts = newlyParsedChunks.map(c => c.text);
            const vectors = await getGeminiEmbeddings(texts);
            for (let i = 0; i < newlyParsedChunks.length; i++) {
              newlyParsedChunks[i].embedding = vectors[i];
            }
          } catch (embErr: any) {
            console.error("Gemini Embedding generation failed:", embErr);
            return res.status(500).json({
              error: "Failed to generate Gemini embeddings: " + (embErr.message || embErr)
            });
          }
        }
      } else if (aiProvider === "openai" && openaiKey) {
        try {
          console.log(`Generating real OpenAI embeddings for ${newlyParsedChunks.length} chunks...`);
          const openai = new OpenAI({ apiKey: openaiKey });
          
          // Batch embeddings in sizes of 100 to prevent API token limits
          const batchSize = 100;
          for (let j = 0; j < newlyParsedChunks.length; j += batchSize) {
            const batch = newlyParsedChunks.slice(j, j + batchSize);
            const response = await openai.embeddings.create({
              model: "text-embedding-ada-002",
              input: batch.map(c => c.text)
            });
            for (let k = 0; k < batch.length; k++) {
              batch[k].embedding = response.data[k].embedding;
            }
          }
        } catch (embErr: any) {
          console.error("OpenAI Embedding generation failed:", embErr);
          return res.status(500).json({ 
            error: "Failed to generate OpenAI embeddings: " + (embErr.message || embErr) + ". Ensure billing is active."
          });
        }
      }
    }

    // append to our main pool
    compiledChunks = compiledChunks.concat(newlyParsedChunks);

    res.json({
      success: true,
      filesProcessed: files.length,
      chunksCreated: newlyParsedChunks.length,
      totalChunks: compiledChunks.length
    });
  } catch (error: any) {
    console.error("Upload handler crash:", error);
    res.status(500).json({ error: error.message || "Internal Ingestion Failure" });
  }
});

// 4. Query RAG Chain: performs exact similarity search and invokes OpenAI GPT-3.5-Turbo
app.post("/api/query", async (req: express.Request, res: express.Response): Promise<any> => {
  try {
    const { question, openaiApiKey, useOpenaiEmbeddings, aiProvider, useEmbeddings } = req.body;
    const activeProvider = aiProvider || "gemini";
    const activeUseEmbeddings = useEmbeddings === true || useEmbeddings === "true";

    if (!question || question.trim().length === 0) {
      return res.status(400).json({ error: "Empty question" });
    }

    let openaiKey = "";
    if (activeProvider === "openai") {
      openaiKey = (openaiApiKey || process.env.OPENAI_API_KEY || "").trim();
      if (!openaiKey) {
        return res.status(401).json({ error: "OpenAI API Key is missing. Please enter your API Key in the settings sidebar." });
      }
    }

    const hasGeminiKey = !!process.env.GEMINI_API_KEY;

    // Handle case where NO documents are compiled yet:
    if (compiledChunks.length === 0) {
      if (activeProvider === "gemini") {
        if (!hasGeminiKey) {
          return res.json({
            answer: `👋 **Welcome to Doc Research Assistant (Local Mode)!**\n\nYou are running the assistant completely offline without a Gemini API Key.\n\nTo get started, please **upload your PDF documents** using the left sidebar, or click **"Load Sample Guide"** to try out our built-in offline search analyzer.`,
            citations: ["💡 Local Helper (Offline)"],
            confidence: "High"
          });
        }
        try {
          const client = getGeminiClient();
          const systemPrompt = `You are a helpful research assistant. Note that the user has not uploaded any document to the RAG system yet.
Politely answer their question from your general knowledge, and explain that they can upload PDF files using the uploader on the left or click "Initialize Sample Document" to test full RAG capabilities.`;
          
          const gResponse = await client.models.generateContent({
            model: "gemini-3.5-flash",
            contents: `${systemPrompt}\n\nQuestion: ${question}\n\nAnswer:`,
          });
          const aiResponse = gResponse.text || "";
          return res.json({
            answer: aiResponse,
            citations: ["💡 Assistant Guide (No custom documents uploaded yet)"],
            confidence: "Low"
          });
        } catch (gemErr: any) {
          return res.status(500).json({ error: "Gemini API query failed: " + (gemErr.message || gemErr) });
        }
      } else {
        try {
          const openai = new OpenAI({ apiKey: openaiKey });
          const systemPrompt = `You are a helpful research assistant. Note that the user has not uploaded any document to the RAG system yet.
Politely answer their question from your general knowledge, and explain that they can upload PDF files using the uploader on the left or click "Initialize Sample Document" to test full RAG capabilities.

Question: ${question}

Answer:`;
          const chatCompletion = await openai.chat.completions.create({
            model: "gpt-3.5-turbo",
            temperature: 0.7,
            messages: [{ role: "user", content: systemPrompt }]
          });
          const aiResponse = chatCompletion.choices[0]?.message?.content || "";
          return res.json({
            answer: aiResponse,
            citations: ["💡 Assistant Guide (No custom documents uploaded yet)"],
            confidence: "Low"
          });
        } catch (gptErr: any) {
          return res.status(500).json({ error: "OpenAI API query failed: " + (gptErr.message || gptErr) });
        }
      }
    }

    let topResults: { chunk: Chunk; score: number }[] = [];

    // Calculate similarity based on the active mode and embeddings
    if (activeUseEmbeddings && compiledChunks[0]?.embedding) {
      if (activeProvider === "gemini" && hasGeminiKey) {
        try {
          const client = getGeminiClient();
          const qResponse = await client.models.embedContent({
            model: "gemini-embedding-2-preview",
            contents: question,
          });
          const r = qResponse as any;
          let queryEmbedding: number[] | null = null;
          if (r.embedding && Array.isArray(r.embedding.values)) {
            queryEmbedding = r.embedding.values;
          } else if (r.embedding && Array.isArray(r.embedding)) {
            queryEmbedding = r.embedding;
          } else if (Array.isArray(r.embeddings) && r.embeddings[0]) {
            const first = r.embeddings[0];
            if (first && Array.isArray(first.values)) {
              queryEmbedding = first.values;
            } else if (Array.isArray(first)) {
              queryEmbedding = first;
            }
          }

          if (queryEmbedding && queryEmbedding.length > 0) {
            const scored = compiledChunks.map(chunk => {
              const score = chunk.embedding ? cosineSimilarity(queryEmbedding, chunk.embedding) : 0;
              return { chunk, score };
            });
            scored.sort((a, b) => b.score - a.score);
            topResults = scored.slice(0, 5);
          } else {
            throw new Error("Could not extract question embedding values");
          }
        } catch (gemEmbErr) {
          console.warn("Gemini query embed error, falling back to Cos-TFIDF:", gemEmbErr);
          topResults = computeTfidfSimilarity(question, compiledChunks).slice(0, 5);
        }
      } else {
        // OpenAI Embedding similarity mode
        try {
          const openai = new OpenAI({ apiKey: openaiKey });
          const qResponse = await openai.embeddings.create({
            model: "text-embedding-ada-002",
            input: question
          });
          const queryEmbedding = qResponse.data[0].embedding;

          const scored = compiledChunks.map(chunk => {
            const score = chunk.embedding ? cosineSimilarity(queryEmbedding, chunk.embedding) : 0;
            return { chunk, score };
          });

          scored.sort((a, b) => b.score - a.score);
          topResults = scored.slice(0, 5);
        } catch (vErr) {
          console.warn("Vector search query embed error, falling back to clean TF-IDF:", vErr);
          topResults = computeTfidfSimilarity(question, compiledChunks).slice(0, 5);
        }
      }
    } else {
      // Native high-fidelity information retrieval (TF-IDF Cosine Similarity) Math mode
      const scored = computeTfidfSimilarity(question, compiledChunks);
      scored.sort((a, b) => b.score - a.score);
      topResults = scored.slice(0, 5);
    }

    // Filter relevant matches
    let contextualMatches = topResults.filter(r => r.score > 0.05).map(r => r.chunk);

    // Dynamic heuristic fallback for summary queries and low-TFIDF queries when document has chunks
    if (contextualMatches.length === 0 && compiledChunks.length > 0) {
      const qLower = question.toLowerCase();
      const isGeneralQuery = qLower.includes("summarize") || 
                             qLower.includes("summarise") || 
                             qLower.includes("summary") || 
                             qLower.includes("overview") || 
                             qLower.includes("about") || 
                             qLower.includes("abstract") || 
                             qLower.includes("introduction") || 
                             qLower.includes("outline") ||
                             qLower.includes("who wrote") ||
                             qLower.includes("author") ||
                             qLower.includes("title") ||
                             qLower.includes("what is this") ||
                             qLower.includes("describe") ||
                             qLower.includes("tell me about") ||
                             qLower.includes("key takeaways") ||
                             qLower.includes("main points") ||
                             qLower.includes("features");

      if (isGeneralQuery) {
        // Grab the first few chunks of the documents (usually has the introduction/abstract/title/authors)
        contextualMatches = compiledChunks.slice(0, 5);
      } else {
        // Fallback to top TFIDF matches anyway since standard TF-IDF values can be extremely small (<0.05)
        // but still contain highly relevant content.
        const filteredTop = topResults.filter(r => r.score > 0.001);
        if (filteredTop.length > 0) {
          contextualMatches = filteredTop.slice(0, 3).map(r => r.chunk);
        }
      }
    }

    let systemPrompt = "";
    let isConversationalFallback = false;

    if (contextualMatches.length > 0) {
      // Compile Prompt Context
      const docContext = contextualMatches
        .map(doc => `[Document: ${doc.source}, Page: ${doc.page}]\n${doc.text}`)
        .join("\n\n---\n\n");

      systemPrompt = `You are a helpful research assistant. 
Answer the user's question: "${question}"

If the question is answered in the context from the uploaded documents below, please answer using that context and cite your sources, mentioning the document name and page number as [Source: filename, Page: X].
If the question is a general greeting (like hello, hi, how are you), conversational chit-chat, or request for information that is NOT covered in the provided context, please answer politely from your general knowledge, explaining gently that the specific topic wasn't found in the uploaded documents.

Format your answer clearly with:
- A direct, helpful answer
- Supporting evidence or guidelines
- Confidence Level: High/Medium/Low based on how well context matches

Context from uploaded documents:
${docContext}

Answer:`;
    } else {
      isConversationalFallback = true;
      systemPrompt = `You are a helpful research assistant. Note that the user has uploaded documents, but their current question: "${question}" does not seem to relate to or match any content in the uploaded documents.
Please answer their question politely from your general knowledge, and mention gently that you could not find specific details matching this query in the uploaded documents.

Answer:`;
    }

    let aiResponse = "";
    if (activeProvider === "gemini") {
      if (!hasGeminiKey) {
        // High fidelity local offline query synthesizer
        if (contextualMatches.length > 0) {
          aiResponse = `📊 **Offline Search Analysis (Local Mode)**\n\nI matched your question against the uploaded documents. Here are the most relevant sections found in your files:\n\n`;
          contextualMatches.forEach((match, index) => {
            aiResponse += `**Match ${index + 1}** (from *${match.source}*, Page ${match.page}):\n> ${match.text}\n\n`;
          });
          aiResponse += `*💡 Tip: To get fully summarized, conversational AI synthesized responses, add a \`GEMINI_API_KEY\` to your local \`.env\` file.*`;
        } else {
          aiResponse = `⚠️ **No matching content found in your documents.**\n\nI searched your uploaded files but couldn't find matches for "${question}". Try adjusting your keywords to find details locally!`;
        }
      } else {
        try {
          const client = getGeminiClient();
          const gResponse = await client.models.generateContent({
            model: "gemini-3.5-flash",
            contents: systemPrompt,
          });
          aiResponse = gResponse.text || "";
        } catch (gemErr: any) {
          return res.status(500).json({ error: "Gemini synthesis failed: " + gemErr.message });
        }
      }
    } else {
      try {
        const openai = new OpenAI({ apiKey: openaiKey });
        const chatCompletion = await openai.chat.completions.create({
          model: "gpt-3.5-turbo",
          temperature: 0.7,
          messages: [{ role: "user", content: systemPrompt }]
        });
        aiResponse = chatCompletion.choices[0]?.message?.content || "";
      } catch (gptErr: any) {
        return res.status(500).json({ error: "OpenAI synthesis failed: " + gptErr.message });
      }
    }

    // Format final citation representations
    const citations = isConversationalFallback 
      ? [] 
      : contextualMatches.map(doc => `📄 ${doc.source} — Page ${doc.page}`);
    const uniqueCitations = Array.from(new Set(citations));

    // Guess confidence from response or similarities
    let confidence = "Medium";
    if (isConversationalFallback) {
      confidence = "Low";
    } else if (aiResponse.toLowerCase().includes("confidence level: high")) {
      confidence = "High";
    } else if (aiResponse.toLowerCase().includes("confidence level: low") || aiResponse.toLowerCase().includes("not find")) {
      confidence = "Low";
    } else if (topResults[0] && topResults[0].score > 0.5) {
      confidence = "High";
    }

    res.json({
      answer: aiResponse,
      citations: uniqueCitations,
      confidence: confidence
    });

  } catch (err: any) {
    console.error("QA Query handler crash:", err);
    res.status(500).json({ error: err.message || "Conversational pipeline failure." });
  }
});

// -----------------------------------------------------------------------------
// VITE OR STATIC FILE SERVING MIDDLEWARE
// -----------------------------------------------------------------------------
async function bootstrapServer() {
  if (process.env.NODE_ENV !== "production") {
    // Integrate Vite development server as middleware
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa"
    });
    app.use(vite.middlewares);
    console.log("Vite development server middleware loaded.");
  } else {
    // Serve production built files
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`🚀 RAG Multi-Doc Server running securely at http://localhost:${PORT}`);
  });
}

bootstrapServer().catch((err) => {
  console.error("Server bootstrapping failed:", err);
});
