<<<<<<< HEAD
# 🎬 VideoMind — YouTube RAG Chatbot

Paste any YouTube link, and chat with it. VideoMind pulls the video's transcript,
indexes it with embeddings, and uses **Retrieval-Augmented Generation (RAG)** with
**Gemini 2.5 Flash-Lite** to answer your questions — with clickable timestamps that
jump straight to the relevant moment in the video.

## ✨ Features

- 🔗 **Just paste a link** — no manual transcript upload needed.
- ⚡ **Fast** — lightweight numpy-based vector search (no native/C++ deps to install), batched embeddings.
- 💬 **Chat interface** — ask follow-up questions, full conversation history kept in-session.
- ⏱️ **Timestamped answers** — every answer shows the exact video segments it was grounded in.
- ▶️ **Jump-to-timestamp** — click a source to re-cue the embedded video player to that second.
- 🔑 **Bring your own key** — you paste your free Gemini API key in the sidebar; it's kept only in
  your browser session, never written to disk.

## 🧠 How it works (RAG pipeline)

```
YouTube URL
   │
   ▼
1. Transcript extraction  (youtube-transcript-api)
   │  → list of {text, start, duration}
   ▼
2. Chunking  (rag/chunker.py)
   │  → merges captions into ~30-45s topic chunks, each keeping its start timestamp
   ▼
3. Embedding  (Gemini "text-embedding-004")
   │  → one vector per chunk, batched for speed
   ▼
4. Vector store  (rag/vector_store.py — numpy cosine similarity)
   │  → in-memory index for this session
   ▼
5. User asks a question
   │  → question is embedded, top-k most similar chunks retrieved
   ▼
6. Answer generation  (Gemini "gemini-2.5-flash-lite")
      → answers strictly from the retrieved transcript excerpts,
        UI shows the timestamps used as clickable sources
```

## 🚀 Setup

1. **Clone / unzip this project**, then create a virtual environment:

   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the app:**

   ```bash
   streamlit run app.py
   ```

4. In the sidebar:
   - Paste your **Gemini API key** ([get one free here](https://aistudio.google.com/apikey)).
   - Paste a **YouTube video link**.
   - Click **Process Video**, then start asking questions.

That's it — no other API keys, databases, or accounts needed.

## 📁 Project structure

```
youtube-rag-chatbot/
├── app.py                  # Streamlit UI + chat loop
├── requirements.txt
├── .streamlit/config.toml  # theme
└── rag/
    ├── youtube_loader.py   # video id extraction, transcript + metadata fetch
    ├── chunker.py           # groups captions into timestamped chunks
    ├── vector_store.py      # numpy cosine-similarity vector store
    ├── gemini_client.py     # Gemini embeddings + chat generation wrapper
    └── pipeline.py           # orchestrates the end-to-end RAG flow
```

## 🛠️ Tech stack

`Python` · `Streamlit` · `Google Gemini API (gemini-2.5-flash-lite, text-embedding-004)` ·
`youtube-transcript-api` · `NumPy`

## 📝 Notes / limitations

- Works on videos that have **captions available** (auto-generated captions work fine).
- Video length isn't capped, but very long videos (2h+) will take longer to embed the first time.
- The vector store is **in-memory per session** — reprocessing is needed if you refresh the page.
  Swapping in a persistent store (e.g. FAISS + disk cache, or a vector DB) is a natural next step
  if you want to cache videos across sessions.
- `gemini-2.5-flash-lite` was chosen for speed/cost; swap the `CHAT_MODEL` constant in
  `rag/gemini_client.py` for a different Gemini model if you'd like.

## 💡 Resume blurb (feel free to adapt)

> **VideoMind — YouTube RAG Chatbot** — Built a Retrieval-Augmented Generation app that lets users
> query any YouTube video conversationally. Implemented transcript extraction, semantic chunking,
> Gemini-based embeddings, a custom vector similarity search, and grounded answer generation with
> Gemini 2.5 Flash-Lite, returning cited, clickable timestamps back to the source video. Built with
> Python and Streamlit.
=======
# Youtube-RAG
>>>>>>> 6a3a139eeaf8753706a143e1679c7f18a200c4a9
