import React, { useState, useEffect, useRef } from "react";
import { 
  FileText, UploadCloud, Database, Download, RefreshCw, 
  Send, Trash2, Layers, AlertCircle, BookOpen, ShieldCheck
} from "lucide-react";
import { motion, AnimatePresence } from "motion/react";

interface UploadedFileStatus {
  name: string;
  size: number;
  pages: number;
  chunks: number;
}

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  citations?: string[];
  timestamp: string;
  confidence?: string;
  error?: boolean;
}

export default function App() {
  // App Core States
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [dragActive, setDragActive] = useState<boolean>(false);
  const [indexedChunksCount, setIndexedChunksCount] = useState<number>(0);
  const [processedFiles, setProcessedFiles] = useState<UploadedFileStatus[]>([]);
  
  // Chat States
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [inputMessage, setInputMessage] = useState<string>("");
  const [isQuerying, setIsQuerying] = useState<boolean>(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const chatEndRef = useRef<HTMLDivElement>(null);

  // Load current index and documents history from server on boot
  useEffect(() => {
    fetchStatus();
  }, []);

  // Sync scroll to base of chat messages
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isQuerying]);

  const fetchStatus = async () => {
    try {
      const res = await fetch("/api/status");
      if (res.ok) {
        const data = await res.json();
        setIndexedChunksCount(data.indexedChunks || 0);
        setProcessedFiles(data.files || []);
      }
    } catch (err) {
      console.error("Failed to read server RAG state:", err);
    }
  };

  // Drag and Drop files handlers
  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFilesUpload(e.dataTransfer.files);
    }
  };

  const handleFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFilesUpload(e.target.files);
    }
  };

  // Post files to server upload parser
  const handleFilesUpload = async (filesList: FileList) => {
    const validFiles: File[] = [];
    setErrorBanner(null);

    for (let i = 0; i < filesList.length; i++) {
      const file = filesList[i];
      if (!file.name.toLowerCase().endsWith(".pdf")) {
        setErrorBanner(`Invalid File format: ${file.name} is not a PDF.`);
        return;
      }
      if (file.size > 10 * 1024 * 1024) {
        setErrorBanner(`File size exceeded: ${file.name} is larger than 10MB.`);
        return;
      }
      validFiles.push(file);
    }

    if (validFiles.length === 0) return;

    setIsUploading(true);
    const formData = new FormData();
    validFiles.forEach(file => {
      formData.append("files", file);
    });
    // Simplified default strategy: Gemini-powered semantic indexing
    formData.append("openaiApiKey", "");
    formData.append("aiProvider", "gemini");
    formData.append("useEmbeddings", "true");

    try {
      const res = await fetch("/api/upload", {
        method: "POST",
        body: formData
      });

      if (!res.ok) {
        const errData = await res.json();
        throw new Error(errData.error || "File parsing failed.");
      }

      await fetchStatus();
      
      setMessages(prev => [
        ...prev,
        {
          role: "assistant",
          content: `🎉 **Documents uploaded successfully!**\n\nI have parsed **${validFiles.length} file(s)** and updated the knowledge base semantic index. Go ahead and ask me anything about their content!`,
          timestamp: new Date().toLocaleTimeString()
        }
      ]);
    } catch (err: any) {
      setErrorBanner(err.message || "An error occurred parsing the PDF documents.");
    } finally {
      setIsUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  // Submit actual user question to RAG processor endpoint
  const handleAskQuestion = async (e: React.FormEvent) => {
    e.preventDefault();
    const query = inputMessage.trim();
    if (!query) return;

    setInputMessage("");
    setErrorBanner(null);

    const userMsg: ChatMessage = {
      role: "user",
      content: query,
      timestamp: new Date().toLocaleTimeString()
    };
    setMessages(prev => [...prev, userMsg]);
    setIsQuerying(true);

    try {
      const res = await fetch("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: query,
          openaiApiKey: "",
          aiProvider: "gemini",
          useEmbeddings: true
        })
      });

      if (!res.ok) {
        const errData = await res.json();
        throw new Error(errData.error || "Failed to process search query.");
      }

      const data = await res.json();

      setMessages(prev => [
        ...prev,
        {
          role: "assistant",
          content: data.answer,
          citations: data.citations || [],
          timestamp: new Date().toLocaleTimeString(),
          confidence: data.confidence
        }
      ]);
    } catch (err: any) {
      setMessages(prev => [
        ...prev,
        {
          role: "assistant",
          content: `⚠️ **Query Error:**\n\n${err.message || "The server could not compile a response."}\n\nPlease verify that your server environment has a valid credentials profile setup.`,
          timestamp: new Date().toLocaleTimeString(),
          error: true
        }
      ]);
    } finally {
      setIsQuerying(false);
    }
  };

  // Complete wipe of references and state
  const handleClearAll = async () => {
    try {
      await fetch("/api/clear", { method: "POST" });
      setMessages([]);
      setProcessedFiles([]);
      setIndexedChunksCount(0);
      setErrorBanner(null);
    } catch (err) {
      console.error("Clear command failed:", err);
    }
  };

  const handleLoadSampleDoc = async () => {
    setIsUploading(true);
    setErrorBanner(null);
    try {
      const res = await fetch("/api/load-sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          openaiApiKey: "",
          aiProvider: "gemini",
          useEmbeddings: true
        })
      });

      if (!res.ok) {
        throw new Error("Failed to load sample document.");
      }

      await fetchStatus();

      setMessages(prev => [
        ...prev,
        {
          role: "assistant",
          content: `📊 **Sample reference document loaded!**\n\nI have pre-indexed the **RAG_Primer_Guide.pdf** in memory. You can ask questions about RAG pipelines, TF-IDF mechanisms, or semantic vector spaces right away!`,
          timestamp: new Date().toLocaleTimeString()
        }
      ]);
    } catch (err: any) {
      setErrorBanner(err.message || "An error occurred loading the sample guide.");
    } finally {
      setIsUploading(false);
    }
  };

  // Plain-text chat flow log export helper
  const handleExportTxt = () => {
    if (messages.length === 0) return;
    const header = [
      "==========================================================================",
      "             📚 DOCUMENT SEARCH ASSISTANT — CHAT DIARY",
      `             Exported: ${new Date().toLocaleString()}`,
      "==========================================================================\n"
    ].join("\n");

    const body = messages.map(msg => {
      const tag = msg.role === "user" ? "🧑 USER" : "🤖 ASSISTANT";
      let section = `[${msg.timestamp}] ${tag}:\n${msg.content}`;
      if (msg.citations && msg.citations.length > 0) {
        section += "\nCitations:\n" + msg.citations.map(c => `  - ${c}`).join("\n");
      }
      return section + "\n" + "-".repeat(74);
    }).join("\n\n");

    const element = document.createElement("a");
    const file = new Blob([header + body], { type: "text/plain" });
    element.href = URL.createObjectURL(file);
    element.download = "Doc_Research_Assistant_Journal.txt";
    document.body.appendChild(element);
    element.click();
    document.body.removeChild(element);
  };

  return (
    <div className="min-h-screen bg-[#0d091a] text-slate-100 flex flex-col font-sans antialiased" id="rag_master_workspace">
      
      {/* HEADER SECTION */}
      <header className="border-b border-[#22163b] bg-[#06040c] px-6 py-4 flex items-center justify-between shadow-md shrink-0" id="rag_header_element">
        <div className="flex items-center gap-3">
          <div className="p-2 bg-violet-600 rounded-lg shadow-md" id="header_icon_frame">
            <Layers className="h-5 w-5 text-white" />
          </div>
          <div>
            <h1 className="text-lg font-bold font-sans tracking-tight text-white flex items-center gap-2">
              Doc Research Assistant
            </h1>
            <p className="text-xs text-violet-300/75">Ask questions about your uploaded PDF documents</p>
          </div>
        </div>

        {messages.length > 0 && (
          <button 
            onClick={handleExportTxt}
            className="text-violet-300 hover:text-white flex items-center gap-1.5 transition py-1.5 px-3 bg-[#110d1c] hover:bg-[#19132b] rounded-lg border border-[#2d1b4c] text-xs font-medium"
            id="btn_export_diary"
          >
            <Download className="h-3.5 w-3.5" />
            <span>Export Chat</span>
          </button>
        )}
      </header>

      {/* ERROR BANNER */}
      <AnimatePresence>
        {errorBanner && (
          <motion.div 
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            className="bg-rose-500/10 border-b border-rose-500/20 px-6 py-3 flex items-center justify-between text-xs text-[11px] text-rose-300 gap-4"
            id="workspace_error_banner"
          >
            <div className="flex items-center gap-2">
              <AlertCircle className="h-4 w-4 text-rose-400 shrink-0" />
              <span>{errorBanner}</span>
            </div>
            <button 
              onClick={() => setErrorBanner(null)}
              className="text-slate-400 hover:text-white font-semibold py-1 px-2 bg-slate-800 hover:bg-slate-750 rounded transition"
              id="btn_close_error"
            >
              Dismiss
            </button>
          </motion.div>
        )}
      </AnimatePresence>

      {/* VIEWPORT */}
      <div className="flex-1 max-w-full w-full flex flex-col lg:flex-row overflow-hidden" id="workspace_viewport_framework">
        
        {/* SIDEBAR: CONTROLS & UPLOADS */}
        <aside className="w-full lg:w-72 bg-[#080511] border-r lg:border-b-0 border-b border-[#22163b] p-5 flex flex-col gap-5 overflow-y-auto shrink-0" id="sidebar_flank">
          
          {/* UPLOAD BOX */}
          <div className="flex flex-col gap-2" id="uploader_section">
            <h3 className="font-semibold text-xs uppercase tracking-wider text-violet-400/80">Upload Documents</h3>
            
            <div 
              onDragEnter={handleDrag}
              onDragOver={handleDrag}
              onDragLeave={handleDrag}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              className={`border border-dashed p-4 rounded-xl flex flex-col items-center justify-center text-center cursor-pointer transition ${dragActive ? "border-violet-500 bg-violet-500/5" : "border-[#22163b] hover:border-[#3c2569] bg-[#140e26]/50"} ${isUploading ? "opacity-50 pointer-events-none" : ""}`}
              id="drag_drop_sensor"
            >
              <input 
                type="file"
                ref={fileInputRef}
                onChange={handleFileInputChange}
                accept=".pdf"
                multiple
                className="hidden"
                id="hidden_file_input"
              />
              
              {isUploading ? (
                <RefreshCw className="h-6 w-6 text-violet-500 animate-spin mb-2" id="uploading_spinner" />
              ) : (
                <UploadCloud className="h-6 w-6 text-violet-400 mb-2" id="upload_icon" />
              )}

              <span className="text-xs font-semibold text-slate-300">
                {isUploading ? "Extracting text..." : "Drag PDFs here or click"}
              </span>
              <span className="text-[10px] text-violet-400/40 mt-0.5">
                Maximum 10MB per file
              </span>
            </div>

            <div className="flex items-center justify-between text-xs mt-1 px-0.5">
              <span className="text-slate-400">Need sample files?</span>
              <button
                type="button"
                onClick={handleLoadSampleDoc}
                disabled={isUploading}
                className="text-violet-400 hover:text-violet-300 font-semibold transition animate-pulse"
                id="btn_sidebar_load_sample"
              >
                Load Sample Guide
              </button>
            </div>
          </div>

          <hr className="border-[#1b1130]" />

          {/* ACTIVE DOCUMENTS LIST */}
          <div className="flex-1 flex flex-col gap-3 min-h-[120px]" id="active_docs_pane">
            <h3 className="font-semibold text-xs uppercase tracking-wider text-violet-400/80">Indexed Files</h3>
            {processedFiles.length === 0 ? (
              <p className="text-xs text-slate-500 italic mt-1">No documents uploaded yet.</p>
            ) : (
              <div className="flex flex-col gap-1.5 max-h-48 overflow-y-auto pr-1" id="active_files_pills">
                {processedFiles.map((file, idx) => (
                  <div 
                    key={idx} 
                    className="bg-[#140e26] border border-[#22163b] text-slate-300 py-2 px-3 rounded-lg flex items-center justify-between text-xs"
                    id={`active_pill_${idx}`}
                  >
                    <div className="flex items-center gap-2 overflow-hidden mr-2">
                      <FileText className="h-3.5 w-3.5 text-violet-400 shrink-0" />
                      <strong className="truncate font-medium">{file.name}</strong>
                    </div>
                    <span className="text-[10px] font-mono text-violet-400/60 shrink-0">
                      {file.pages} {file.pages === 1 ? "page" : "pages"}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* ASSETS METRICS */}
          <div className="pt-4 border-t border-[#1b1130] flex flex-col gap-3" id="flank_stats_panel">
            <div className="flex items-center justify-between text-xs" id="stats_total_chunks">
              <span className="text-slate-400">Total Chunks:</span>
              <span className="font-mono bg-[#140e26] py-0.5 px-2 rounded border border-[#22163b] text-violet-400 font-semibold">
                {indexedChunksCount}
              </span>
            </div>

            {processedFiles.length > 0 && (
              <button
                type="button"
                onClick={handleClearAll}
                className="w-full bg-[#140e26]/30 hover:bg-[#28111c]/40 text-rose-400 hover:text-rose-350 border border-[#24173d] hover:border-rose-950/40 font-medium text-xs py-2 px-3 rounded-lg flex items-center justify-center gap-1.5 transition"
                id="btn_clear_data_history"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Clear Documents
              </button>
            )}
          </div>

        </aside>

        {/* CHAT MAIN BOX */}
        <main className="flex-1 bg-[#0d091a]/45 flex flex-col overflow-hidden relative" id="chat_main_arena">
          
          {/* DIALOGUE THREAD */}
          <div className="flex-1 overflow-y-auto px-6 py-6 flex flex-col gap-5" id="canvas_scroller">
            {messages.length === 0 ? (
              <div className="flex-1 flex flex-col items-center justify-center p-8 text-center max-w-sm mx-auto my-auto" id="chat_empty_fallback">
                <BookOpen className="h-10 w-10 text-violet-500/60 mb-3" />
                <p className="font-semibold text-sm text-slate-200">Start your research session</p>
                <p className="text-xs text-slate-400 leading-relaxed mt-1 mb-4">
                  Drag and drop your PDF documents on the left sidebar to start asking precise questions based on their content. No external accounts or API keys required.
                </p>
                <button
                  type="button"
                  onClick={handleLoadSampleDoc}
                  disabled={isUploading}
                  className="px-4 py-2 bg-violet-600 hover:bg-violet-500 disabled:bg-violet-800 text-white font-medium text-xs rounded-lg flex items-center gap-2 shadow-sm transition"
                  id="btn_load_sample_doc"
                >
                  <Database className="h-3.5 w-3.5" />
                  Load Sample Document Chunks
                </button>
              </div>
            ) : (
              messages.map((msg, idx) => (
                <div 
                  key={idx} 
                  className={`flex flex-col gap-1 ${msg.role === "user" ? "items-end" : "items-start"}`}
                  id={`chat_node_${idx}`}
                >
                  <span className="text-[10px] font-mono tracking-wide text-violet-400/60 px-1">
                    {msg.role === "user" ? "🧑 USER" : "🤖 ASSISTANT"} • {msg.timestamp}
                  </span>
                  
                  <div 
                    className={`text-sm py-3 px-4 rounded-xl max-w-[85%] whitespace-pre-wrap leading-relaxed shadow-sm ${msg.role === "user" ? "bg-violet-600 text-white rounded-tr-none" : msg.error ? "bg-rose-955/20 border border-rose-900/30 text-rose-200 rounded-tl-none" : "bg-[#06040c] border border-[#22163b] text-slate-100 rounded-tl-none"}`}
                    id={`chat_bubble_${idx}`}
                  >
                    {msg.content}

                    {/* Citations list */}
                    {msg.citations && msg.citations.length > 0 && (
                      <div className="mt-3.5 pt-2.5 border-t border-[#1e1435] flex flex-col gap-1" id={`citations_container_${idx}`}>
                        <span className="text-[9px] font-bold text-violet-400/80 tracking-wider flex items-center gap-1">
                          <ShieldCheck className="h-3 w-3 text-emerald-500" />
                          SOURCES REFERENCED:
                        </span>
                        <div className="flex flex-wrap gap-1" id={`citations_flair_box_${idx}`}>
                          {msg.citations.map((cite, cidx) => (
                            <span 
                              key={cidx} 
                              className="text-[9px] font-mono bg-[#140e26] text-violet-300 border border-violet-900/40 py-0.5 px-2 rounded"
                              id={`citation_${idx}_${cidx}`}
                            >
                              {cite}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>

                  {msg.role === "assistant" && msg.confidence && (
                    <div className="flex items-center gap-1 text-[10px] text-slate-500 px-1" id={`confidence_lbl_${idx}`}>
                      <span>Confidence:</span>
                      <span className={`font-semibold ${msg.confidence === "High" ? "text-emerald-400" : msg.confidence === "Medium" ? "text-amber-400" : "text-rose-400"}`}>
                        {msg.confidence}
                      </span>
                    </div>
                  )}
                </div>
              ))
            )}

            {isQuerying && (
              <div className="flex flex-col gap-1 items-start" id="is_thinking_indicator">
                <span className="text-[10px] font-mono text-violet-400/50 px-1">Thinking...</span>
                <div className="bg-[#06040c] border border-[#22163b] text-slate-100 py-3 px-4 rounded-xl rounded-tl-none flex items-center gap-2">
                  <div className="flex gap-1 shrink-0">
                    <span className="w-1.5 h-1.5 bg-violet-500 rounded-full animate-bounce"></span>
                    <span className="w-1.5 h-1.5 bg-violet-500 rounded-full animate-bounce [animation-delay:0.2s]"></span>
                    <span className="w-1.5 h-1.5 bg-violet-500 rounded-full animate-bounce [animation-delay:0.4s]"></span>
                  </div>
                  <span className="text-xs text-violet-455/80 font-mono">Searching reference files...</span>
                </div>
              </div>
            )}
            
            <div ref={chatEndRef} />
          </div>

          {/* INPUT BAR */}
          <div className="p-4 bg-[#06040c] border-t border-[#22163b]" id="input_bar_container">
            <form 
              onSubmit={handleAskQuestion}
              className="flex items-center gap-2"
              id="chat_input_form"
            >
              <input
                type="text"
                value={inputMessage}
                onChange={(e) => setInputMessage(e.target.value)}
                placeholder="Ask any question about your uploaded documents..."
                className="flex-1 bg-[#140e26] border border-[#22163b] rounded-xl px-4 py-3 text-sm text-slate-100 placeholder:text-violet-400/30 focus:outline-none focus:border-violet-600 transition disabled:opacity-50"
                disabled={isQuerying}
                id="input_chat_text"
              />
              
              <button
                type="submit"
                disabled={!inputMessage.trim() || isQuerying}
                className="bg-violet-600 hover:bg-violet-500 text-white disabled:bg-slate-800 disabled:text-slate-600 p-3 rounded-xl transition"
                id="btn_submit_query"
              >
                <Send className="h-4.5 w-4.5" />
              </button>
            </form>
          </div>

        </main>

      </div>
    </div>
  );
};
