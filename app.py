import streamlit as st
import streamlit.components.v1 as components

from rag.pipeline import process_video, answer_question, VideoNotFoundError
from rag.youtube_loader import TranscriptError

st.set_page_config(
    page_title="VideoMind • YouTube RAG Chatbot",
    page_icon="🎬",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem;}
    .source-card {
        background: rgba(120, 120, 255, 0.07);
        border: 1px solid rgba(120, 120, 255, 0.25);
        border-radius: 10px;
        padding: 10px 14px;
        margin-bottom: 8px;
    }
    .source-time {
        font-weight: 700;
        color: #6c63ff;
    }
    .video-meta-title {
        font-size: 1.05rem;
        font-weight: 600;
        margin-bottom: 0.2rem;
    }
    .video-meta-author {
        color: #888;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
defaults = {
    "api_key": "",
    "video_data": None,      # dict from process_video()
    "chat_history": [],      # list[{"role": "user"/"assistant", "content": str, "sources": list}]
    "seek_seconds": 0,
    "last_error": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def reset_video():
    st.session_state.video_data = None
    st.session_state.chat_history = []
    st.session_state.seek_seconds = 0
    st.session_state.last_error = None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🎬 VideoMind")
    st.caption("RAG chatbot for any YouTube video, powered by Gemini 2.5 Flash-Lite")

    st.subheader("1. Gemini API Key")
    api_key_input = st.text_input(
        "Google AI Studio API key",
        type="password",
        value=st.session_state.api_key,
        placeholder="AIza...",
        help="Get a free key at https://aistudio.google.com/apikey",
    )
    st.session_state.api_key = api_key_input
    st.markdown(
        "[Get a free API key →](https://aistudio.google.com/apikey)",
        help="Opens Google AI Studio in a new tab",
    )

    st.divider()

    st.subheader("2. YouTube video")
    video_url = st.text_input("Paste a YouTube video link", placeholder="https://www.youtube.com/watch?v=...")

    process_clicked = st.button("🚀 Process Video", use_container_width=True, type="primary")
    if st.session_state.video_data:
        if st.button("🔄 Start over with a new video", use_container_width=True):
            reset_video()
            st.rerun()

    st.divider()
    st.caption(
        "Your API key is only kept in this browser session — it's never written to disk "
        "or sent anywhere except Google's Gemini API."
    )

# ---------------------------------------------------------------------------
# Handle "Process Video"
# ---------------------------------------------------------------------------
if process_clicked:
    if not st.session_state.api_key.strip():
        st.session_state.last_error = "Please enter your Gemini API key in the sidebar first."
    elif not video_url.strip():
        st.session_state.last_error = "Please paste a YouTube video link."
    else:
        st.session_state.last_error = None
        status_box = st.empty()
        try:
            with st.spinner("Working on it…"):
                progress_placeholder = st.sidebar.empty()

                def report(msg):
                    progress_placeholder.info(msg)

                data = process_video(video_url.strip(), st.session_state.api_key.strip(), progress=report)
                st.session_state.video_data = data
                st.session_state.chat_history = []
                st.session_state.seek_seconds = 0
                progress_placeholder.empty()
        except VideoNotFoundError as e:
            st.session_state.last_error = str(e)
        except TranscriptError as e:
            st.session_state.last_error = str(e)
        except Exception as e:
            st.session_state.last_error = f"Something went wrong: {e}"

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
st.title("Ask your YouTube video anything")
st.caption("Paste a link, let it index the transcript, then chat — every answer comes with clickable timestamps.")

if st.session_state.last_error:
    st.error(st.session_state.last_error)

if not st.session_state.video_data:
    st.info("👈 Add your Gemini API key and a YouTube link in the sidebar, then hit **Process Video** to get started.")
    with st.expander("How this works"):
        st.markdown(
            """
            1. **Transcript extraction** — pulls the full timestamped transcript of the video.
            2. **Chunking** — groups captions into ~30-45s topic-sized chunks, each remembering its timestamp.
            3. **Embeddings** — each chunk is embedded with Gemini's `gemini-embedding-001` model.
            4. **Retrieval** — your question is embedded too, and the most relevant chunks are retrieved
               with cosine similarity search.
            5. **Generation** — `gemini-2.5-flash-lite` answers your question using only those retrieved
               chunks, and the app shows you exactly which timestamps it used — click one to jump straight
               to that moment in the video.
            """
        )
    st.stop()

# --- Video header + player -------------------------------------------------
data = st.session_state.video_data
meta = data["meta"]
video_id = data["video_id"]

col_player, col_info = st.columns([2, 1])

with col_player:
    start_seconds = int(st.session_state.seek_seconds)
    components.html(
        f"""
        <iframe width="100%" height="380"
            src="https://www.youtube.com/embed/{video_id}?start={start_seconds}&autoplay=0&rel=0"
            title="YouTube video player" frameborder="0"
            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
            allowfullscreen>
        </iframe>
        """,
        height=390,
    )

with col_info:
    st.markdown(f"<div class='video-meta-title'>{meta['title']}</div>", unsafe_allow_html=True)
    if meta.get("author_name"):
        st.markdown(f"<div class='video-meta-author'>by {meta['author_name']}</div>", unsafe_allow_html=True)
    st.metric("Transcript chunks indexed", len(data["chunks"]))
    st.caption("Ask questions below — answers cite exact moments in the video.")

st.divider()

# --- Chat --------------------------------------------------------------
for i, msg in enumerate(st.session_state.chat_history):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("📍 Watch these moments in the video", expanded=False):
                for j, src in enumerate(msg["sources"]):
                    c1, c2 = st.columns([0.18, 0.82])
                    with c1:
                        if st.button(f"▶ {src['timestamp_str']}", key=f"jump_{i}_{j}"):
                            st.session_state.seek_seconds = int(src["start"])
                            st.rerun()
                    with c2:
                        st.markdown(
                            f"<div class='source-card'>{src['text'][:220]}"
                            f"{'…' if len(src['text']) > 220 else ''}<br>"
                            f"<a href='{src['watch_url']}' target='_blank'>Open at {src['timestamp_str']} on YouTube ↗</a>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

question = st.chat_input("Ask a question about this video…")
if question:
    st.session_state.chat_history.append({"role": "user", "content": question, "sources": []})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking through the video…"):
            try:
                answer, sources = answer_question(
                    data["vector_store"],
                    question,
                    history=st.session_state.chat_history[:-1],
                )
            except Exception as e:
                if "429" in str(e) or "quota" in str(e).lower():
                    answer, sources = (
                        "I hit Gemini's rate limit answering that — it should recover in a few seconds. "
                        "Please try asking again in a moment.",
                        [],
                    )
                else:
                    answer, sources = f"I ran into an error answering that: {e}", []
        st.markdown(answer)
        if sources:
            with st.expander("📍 Watch these moments in the video", expanded=False):
                for j, src in enumerate(sources):
                    c1, c2 = st.columns([0.18, 0.82])
                    with c1:
                        if st.button(f"▶ {src['timestamp_str']}", key=f"jump_new_{len(st.session_state.chat_history)}_{j}"):
                            st.session_state.seek_seconds = int(src["start"])
                            st.rerun()
                    with c2:
                        st.markdown(
                            f"<div class='source-card'>{src['text'][:220]}"
                            f"{'…' if len(src['text']) > 220 else ''}<br>"
                            f"<a href='{src['watch_url']}' target='_blank'>Open at {src['timestamp_str']} on YouTube ↗</a>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

    st.session_state.chat_history.append({"role": "assistant", "content": answer, "sources": sources})