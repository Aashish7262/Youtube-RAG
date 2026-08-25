"""
Orchestrates the full flow: YouTube URL -> transcript -> chunks -> embeddings
-> vector store, and later, question -> retrieval -> Gemini answer + sources.
"""
from . import gemini_client
from .chunker import chunk_transcript
from .vector_store import SimpleVectorStore
from .youtube_loader import extract_video_id, fetch_transcript, fetch_video_meta, TranscriptError


class VideoNotFoundError(Exception):
    pass


def process_video(url: str, api_key: str, progress=None) -> dict:
    """
    progress: optional callable(str) for status updates (e.g. st.status text).
    Returns a dict with video_id, meta, chunks, vector_store.
    """
    if progress:
        progress("Reading the link…")
    video_id = extract_video_id(url)
    if not video_id:
        raise VideoNotFoundError("That doesn't look like a valid YouTube link or video ID.")

    gemini_client.configure(api_key)

    if progress:
        progress("Fetching the video transcript…")
    transcript = fetch_transcript(video_id)
    if not transcript:
        raise TranscriptError("This video doesn't seem to have any transcript available.")

    if progress:
        progress("Grabbing video info…")
    meta = fetch_video_meta(video_id)

    if progress:
        progress("Splitting the transcript into topic chunks…")
    chunks = chunk_transcript(transcript)
    for c in chunks:
        c["watch_url"] = f"https://youtu.be/{video_id}?t={int(c['start'])}"

    if progress:
        progress(f"Generating embeddings for {len(chunks)} chunks… (this respects free-tier rate limits, so it may take a bit for long videos)")
    texts = [c["text"] for c in chunks]

    def embed_progress(done, total):
        if progress:
            progress(f"Embedding chunk {done}/{total}…")

    embeddings = gemini_client.embed_texts(texts, task_type="retrieval_document", on_progress=embed_progress)

    store = SimpleVectorStore()
    store.add(embeddings, chunks)

    if progress:
        progress("Done! Ask away.")

    return {"video_id": video_id, "meta": meta, "chunks": chunks, "vector_store": store}


def answer_question(vector_store: SimpleVectorStore, question: str, history=None, top_k: int = 5):
    q_embedding = gemini_client.embed_query(question)
    results = vector_store.search(q_embedding, top_k=top_k)
    context_chunks = [meta for meta, _score in results]

    answer = gemini_client.generate_answer(question, context_chunks, history=history)

    sources = [
        {
            "start": c["start"],
            "timestamp_str": c["timestamp_str"],
            "text": c["text"],
            "watch_url": c["watch_url"],
        }
        for c in context_chunks
    ]
    return answer, sources