"""
Thin wrapper around google-generativeai so the rest of the app never touches
the SDK directly. Uses:
  - models/gemini-embedding-001 -> embeddings (document + query)
  - gemini-3.5-flash-lite       -> answer generation

Includes basic rate-limiting + retry/backoff, since the Gemini free tier caps
embedContent calls at ~100 requests/minute and a long video can easily produce
more chunks than that.
"""
import re
import time

import google.generativeai as genai

# text-embedding-004 was deprecated by Google on Jan 14, 2026; gemini-embedding-001 is
# its replacement. We ask for a reduced 768-dim output (instead of the 3072 default) to
# keep embedding + similarity search fast and lightweight — gemini-embedding-001 requires
# the caller to re-normalize truncated vectors, which our vector store already does.
EMBED_MODEL = "models/gemini-embedding-001"
EMBED_DIMENSIONS = 768
CHAT_MODEL = "gemini-3.5-flash-lite"

# Free-tier embedContent quota is ~100 requests/minute. We space individual
# calls out so we (almost) never hit it, and retry with backoff if we do.
MIN_SECONDS_BETWEEN_EMBED_CALLS = 0.7
MAX_RETRIES = 6

_last_embed_call_time = 0.0


def configure(api_key: str):
    genai.configure(api_key=api_key)


def _throttle():
    """Sleep just enough to keep us under the free-tier requests/minute cap."""
    global _last_embed_call_time
    elapsed = time.monotonic() - _last_embed_call_time
    wait = MIN_SECONDS_BETWEEN_EMBED_CALLS - elapsed
    if wait > 0:
        time.sleep(wait)
    _last_embed_call_time = time.monotonic()


def _extract_retry_delay(err: Exception, default: float) -> float:
    """Pull the server-suggested retry delay (in seconds) out of a 429 error message, if present."""
    match = re.search(r"retry_delay\s*{\s*seconds:\s*(\d+)", str(err))
    if match:
        return float(match.group(1)) + 1.0  # small buffer
    return default


def _is_rate_limit_error(e: Exception) -> bool:
    return "429" in str(e) or "quota" in str(e).lower() or "ResourceExhausted" in type(e).__name__


def _embed_with_retry(**kwargs):
    """Calls genai.embed_content with throttling + exponential backoff on 429s."""
    delay = 2.0
    last_err = None
    for attempt in range(MAX_RETRIES):
        _throttle()
        try:
            return genai.embed_content(**kwargs)
        except Exception as e:
            last_err = e
            if not _is_rate_limit_error(e) or attempt == MAX_RETRIES - 1:
                raise
            wait_for = _extract_retry_delay(e, default=delay)
            time.sleep(wait_for)
            delay = min(delay * 2, 30.0)
    raise last_err  # pragma: no cover


def embed_texts(
    texts: list[str],
    task_type: str = "retrieval_document",
    batch_size: int = 20,
    on_progress=None,
):
    """
    Embed many chunks, batching where the API allows it (falling back to
    one-at-a-time if a batch call fails), throttled and retried to respect
    the free-tier rate limit.

    on_progress: optional callable(done_count, total_count) for UI progress bars.
    """
    all_embeddings: list[list[float]] = []
    total = len(texts)
    done = 0

    for i in range(0, total, batch_size):
        batch = texts[i : i + batch_size]
        try:
            result = _embed_with_retry(
                model=EMBED_MODEL,
                content=batch,
                task_type=task_type,
                output_dimensionality=EMBED_DIMENSIONS,
            )
            embs = result["embedding"]
            if embs and isinstance(embs[0], float):  # SDK returned a single vector, not a batch
                embs = [embs]
            all_embeddings.extend(embs)
            done += len(batch)
            if on_progress:
                on_progress(done, total)
        except Exception:
            # Batch call unsupported/failed outright -> fall back to one request per chunk.
            for t in batch:
                result = _embed_with_retry(
                    model=EMBED_MODEL,
                    content=t,
                    task_type=task_type,
                    output_dimensionality=EMBED_DIMENSIONS,
                )
                all_embeddings.append(result["embedding"])
                done += 1
                if on_progress:
                    on_progress(done, total)
    return all_embeddings


def embed_query(text: str):
    result = _embed_with_retry(
        model=EMBED_MODEL,
        content=text,
        task_type="retrieval_query",
        output_dimensionality=EMBED_DIMENSIONS,
    )
    return result["embedding"]


SYSTEM_INSTRUCTIONS = """You are a sharp, friendly AI tutor helping someone understand a YouTube video.
Answer the user's question using ONLY the transcript excerpts provided below — they are numbered
segments, each tagged with the timestamp where it occurs in the video.

Rules:
- Base your answer strictly on the excerpts. Do not invent facts that aren't there.
- If the excerpts don't contain enough information to answer, say so honestly and suggest
  what part of the video might help instead.
- Be clear and well-structured. Use short paragraphs or bullet points where helpful.
- Do not repeat the raw excerpts verbatim at length — synthesize them into a real answer.
- Do not mention "segment numbers" in your answer; the app will show timestamps separately.
"""


def generate_answer(question: str, context_chunks: list[dict], history: list[dict] | None = None) -> str:
    context_str = "\n\n".join(
        f"[Segment {i + 1} | {c['timestamp_str']}] {c['text']}"
        for i, c in enumerate(context_chunks)
    )

    history_block = ""
    if history:
        recent = history[-6:]  # keep the prompt small & fast
        history_lines = "\n".join(f"{h['role'].upper()}: {h['content']}" for h in recent)
        history_block = "RECENT CONVERSATION:\n" + history_lines + "\n\n"

    prompt = f"""{SYSTEM_INSTRUCTIONS}

TRANSCRIPT EXCERPTS:
{context_str}

{history_block}USER QUESTION: {question}

Answer:"""

    delay = 2.0
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            model = genai.GenerativeModel(CHAT_MODEL)
            response = model.generate_content(prompt)
            return (response.text or "").strip()
        except Exception as e:
            last_err = e
            if not _is_rate_limit_error(e) or attempt == MAX_RETRIES - 1:
                raise
            wait_for = _extract_retry_delay(e, default=delay)
            time.sleep(wait_for)
            delay = min(delay * 2, 30.0)
    raise last_err  # pragma: no cover