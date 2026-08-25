"""
Utilities to pull a YouTube video id, its transcript (with per-line timestamps),
and basic metadata (title / author / thumbnail) without needing a YouTube API key.
"""
import re
import requests
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
)


class TranscriptError(Exception):
    """Raised when a transcript cannot be retrieved for a video."""


def extract_video_id(url: str) -> str | None:
    """Pull the 11-character YouTube video id out of pretty much any YouTube URL."""
    url = url.strip()
    patterns = [
        r"(?:youtube\.com\/watch\?v=)([0-9A-Za-z_-]{11})",
        r"(?:youtube\.com\/live\/)([0-9A-Za-z_-]{11})",
        r"(?:youtube\.com\/embed\/)([0-9A-Za-z_-]{11})",
        r"(?:youtube\.com\/shorts\/)([0-9A-Za-z_-]{11})",
        r"(?:youtu\.be\/)([0-9A-Za-z_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    # Maybe the user just pasted the raw 11-char id
    if re.fullmatch(r"[0-9A-Za-z_-]{11}", url):
        return url
    return None


def fetch_transcript(video_id: str, languages=("en", "en-US", "en-GB", "hi")):
    """
    Returns a list of {"text": str, "start": float, "duration": float} dicts,
    working across old (<1.0) and new (>=1.0) youtube-transcript-api versions.
    """
    try:
        # youtube-transcript-api >= 1.0 uses an instance-based API
        api = YouTubeTranscriptApi()
        fetched = api.fetch(video_id, languages=list(languages))
        return [
            {"text": s.text, "start": s.start, "duration": s.duration} for s in fetched
        ]
    except AttributeError:
        pass  # older library version -> fall through to classic static call
    except (TranscriptsDisabled, NoTranscriptFound, VideoUnavailable) as e:
        raise TranscriptError(_friendly_message(e)) from e
    except Exception as e:
        # Some versions raise generic errors for "no captions" cases too.
        if "Transcript" in type(e).__name__ or "transcript" in str(e).lower():
            raise TranscriptError(_friendly_message(e)) from e
        raise

    try:
        return YouTubeTranscriptApi.get_transcript(video_id, languages=list(languages))
    except (TranscriptsDisabled, NoTranscriptFound, VideoUnavailable) as e:
        raise TranscriptError(_friendly_message(e)) from e


def _friendly_message(e: Exception) -> str:
    name = type(e).__name__
    if name == "TranscriptsDisabled":
        return "This video has captions/transcripts disabled by the uploader."
    if name == "NoTranscriptFound":
        return "No transcript could be found for this video in a supported language."
    if name == "VideoUnavailable":
        return "This video is unavailable (private, deleted, or region-locked)."
    return f"Could not fetch transcript: {e}"


def fetch_video_meta(video_id: str) -> dict:
    """Best-effort video title/author/thumbnail via YouTube's public oEmbed endpoint (no API key needed)."""
    default = {
        "title": f"Video {video_id}",
        "author_name": "",
        "thumbnail_url": f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg",
    }
    try:
        resp = requests.get(
            "https://www.youtube.com/oembed",
            params={"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"},
            timeout=6,
        )
        if resp.ok:
            data = resp.json()
            default["title"] = data.get("title", default["title"])
            default["author_name"] = data.get("author_name", "")
            default["thumbnail_url"] = data.get("thumbnail_url", default["thumbnail_url"])
    except Exception:
        pass
    return default
