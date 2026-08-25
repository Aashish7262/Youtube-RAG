"""
Turns a raw transcript (list of tiny caption lines) into larger, semantically
useful chunks that still remember exactly where in the video they came from.
"""


def format_timestamp(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def chunk_transcript(
    transcript: list[dict],
    max_chunk_seconds: float = 45.0,
    max_chunk_chars: int = 900,
) -> list[dict]:
    """
    Groups consecutive caption lines into chunks up to ~max_chunk_seconds long
    (or max_chunk_chars, whichever comes first), so each chunk is a coherent
    "topic slice" of the video rather than a single caption fragment.
    """
    chunks = []
    buffer_texts: list[str] = []
    chunk_start = None
    chunk_end = None

    def flush():
        if not buffer_texts:
            return
        text = " ".join(t.strip() for t in buffer_texts if t.strip())
        text = " ".join(text.split())  # collapse whitespace
        if not text:
            return
        chunks.append(
            {
                "start": chunk_start,
                "end": chunk_end,
                "text": text,
                "timestamp_str": format_timestamp(chunk_start),
            }
        )

    for line in transcript:
        start = float(line.get("start", 0.0))
        duration = float(line.get("duration", 0.0))
        end = start + duration

        if chunk_start is None:
            chunk_start = start

        buffer_texts.append(line.get("text", ""))
        chunk_end = end

        elapsed = chunk_end - chunk_start
        joined_len = len(" ".join(buffer_texts))

        if elapsed >= max_chunk_seconds or joined_len >= max_chunk_chars:
            flush()
            buffer_texts = []
            chunk_start = None
            chunk_end = None

    flush()  # trailing partial chunk
    return chunks
