# Doc Research Assistant — Document Research Assistant

Doc Research Assistant is a minimalist, fast, and secure document research assistant. Upload PDF files and query them immediately using semantic search and retrieval-augmented generation (RAG) powered by Google Gemini.

---

## 🚀 How to Run in VSCode with One-Click F5

Setting up and running the application in Visual Studio Code is extremely easy and takes less than 2 minutes!

### Prerequisites
Make sure you have [Node.js](https://nodejs.org/) (Version 18 or higher) installed on your system.

### Step 1: Open the Project in VSCode
1. Open VSCode.
2. Select **File > Open Folder...** and choose this project root directory.

### Step 2: Configure Environment Variables
1. Duplicate `.env.example` and rename the newly created copy to `.env` in the root folder.
2. Open `.env` and fill in your Google Gemini API Key:
   ```env
   GEMINI_API_KEY="your-actual-gemini-api-key"
   ```
   *You can get a free Gemini API Key from [Google AI Studio](https://aistudio.google.com/).*

### Step 3: Simply Press F5!
We have pre-configured a VSCode developer workspace launch routine.
- Just hit **`F5`** on your keyboard (or click **Run > Start Debugging** in the VSCode Menu).
- The workspace will automatically run the installation check and launch the unified dev server immediately!

Otherwise, you can run manually:
```bash
npm install
npm run dev
```

### Step 4: Start Chatting!
Once started, open your web browser and navigate to:
```
http://localhost:3000
```
*Upload any PDF, or click **Load Sample Guide** to test the system out immediately!*

---

## 📁 Codebase Structure Overview

The architecture is streamlined and modular:
- **`server.ts`** — Unified Express backend that handles PDF parsing (extracting raw page text), chunking, semantic database matching (in-memory document vector store), and Gemini LLM prompt orchestration.
- **`src/App.tsx`** — Elegant, responsive single-screen workspace centered around high-contrast typography, a clean drag-and-drop file uploader, and responsive chat bubbles.
- **`vite.config.ts`** — Preconfigured asset bundle manager routing requests smoothly across proxy lines.
