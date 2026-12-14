"""Streamlit UI for the AI Video Assistant.  Run with: streamlit run app.py"""

# Must be first: makes chromadb work on Streamlit Cloud (no effect on Windows).
try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import html
import re
import tempfile
import threading
import time
import traceback
from pathlib import Path

import streamlit as st

from core.rag_engine import ask_question
from main import run_pipeline  # also loads .env

ALLOWED_TYPES = ["mp4", "mkv", "mov", "webm", "mp3", "wav", "m4a"]
SUGGESTIONS = [
    "What are the main topics?",
    "Who is responsible for what?",
    "What decisions were made?",
]
TYPING_HTML = '<div class="typing"><span></span><span></span><span></span></div>'

st.set_page_config(page_title="AI Video Assistant", page_icon="🎬", layout="wide")

CSS = """
<style>
@property --num {syntax: '<integer>'; initial-value: 0; inherits: false;}
@keyframes fadeUp {from {opacity: 0; transform: translateY(18px);} to {opacity: 1; transform: none;}}
@keyframes fadeIn {from {opacity: 0;} to {opacity: 1;}}
@keyframes slideIn {from {opacity: 0; transform: translateX(-24px);} to {opacity: 1; transform: none;}}
@keyframes gradientShift {0% {background-position: 0% 50%;} 50% {background-position: 100% 50%;} 100% {background-position: 0% 50%;}}
@keyframes floaty {0%, 100% {transform: translateY(0) scale(1);} 50% {transform: translateY(-14px) scale(1.08);}}
@keyframes wave {0%, 60%, 100% {transform: rotate(0);} 10%, 30% {transform: rotate(14deg);} 20% {transform: rotate(-8deg);} 40% {transform: rotate(-4deg);} 50% {transform: rotate(10deg);}}
@keyframes glow {0%, 100% {box-shadow: 0 0 0 0 rgba(139, 92, 246, .45);} 50% {box-shadow: 0 0 0 10px rgba(139, 92, 246, 0);}}
@keyframes dotBounce {0%, 80%, 100% {transform: scale(.6); opacity: .4;} 40% {transform: scale(1); opacity: 1;}}
.block-container {padding-top: 2rem; max-width: 1100px;}
[data-testid="stSidebar"] > div {animation: fadeIn .8s ease both;}
.wave {display: inline-block; transform-origin: 70% 70%; animation: wave 2.6s ease-in-out infinite;}
.hero {position: relative; overflow: hidden; padding: 1.6rem 1.9rem; border-radius: 18px; margin-bottom: 1.2rem; color: #fff;
  background: linear-gradient(120deg, #6366f1, #8b5cf6, #ec4899, #6366f1); background-size: 300% 300%;
  animation: fadeUp .7s ease both, gradientShift 10s ease infinite;}
.hero::before, .hero::after {content: ""; position: absolute; border-radius: 50%; background: rgba(255, 255, 255, .16); animation: floaty 6s ease-in-out infinite;}
.hero::before {width: 150px; height: 150px; right: -30px; top: -40px;}
.hero::after {width: 90px; height: 90px; right: 140px; bottom: -35px; animation-delay: 1.5s;}
.hero h1 {margin: 0; font-size: 1.9rem; color: #fff; line-height: 1.25; animation: fadeUp .7s .15s ease both;}
.hero p {margin: .35rem 0 0; opacity: .92; font-size: 1.02rem; animation: fadeUp .7s .3s ease both;}
.hero .tag {display: inline-block; font-size: .75rem; letter-spacing: .06em; text-transform: uppercase; opacity: .85; margin-bottom: .35rem; animation: fadeUp .7s .05s ease both;}
[class*="st-key-card"] {border-radius: 14px; animation: fadeUp .6s ease both; transition: transform .25s ease, box-shadow .25s ease, border-color .25s ease;}
[class*="st-key-card"]:hover {transform: translateY(-5px); box-shadow: 0 14px 30px rgba(99, 102, 241, .25); border-color: #8b5cf6;}
.st-key-card_1 {animation-delay: .1s;} .st-key-card_2 {animation-delay: .22s;} .st-key-card_3 {animation-delay: .34s;} .st-key-card_4 {animation-delay: .46s;}
.stat-num {font-size: 2rem; font-weight: 700; line-height: 1.2; counter-reset: n var(--num); background: linear-gradient(90deg, #6366f1, #ec4899); -webkit-background-clip: text; background-clip: text; color: transparent;}
.stat-num::after {content: counter(n) var(--suffix, "");}
.stat-label {opacity: .7; font-size: .9rem;}
[data-baseweb="tab-panel"] {animation: fadeUp .5s ease both;}
[data-baseweb="tab-panel"] [data-testid="stElementContainer"] {animation: fadeUp .5s ease both;}
[data-baseweb="tab-panel"] [data-testid="stElementContainer"]:nth-child(2) {animation-delay: .08s;}
[data-baseweb="tab-panel"] [data-testid="stElementContainer"]:nth-child(3) {animation-delay: .16s;}
[data-baseweb="tab-panel"] [data-testid="stElementContainer"]:nth-child(4) {animation-delay: .24s;}
[data-testid="stChatMessage"] {animation: slideIn .45s ease both;}
.stButton > button, .stDownloadButton > button {transition: transform .2s ease, box-shadow .2s ease;}
.stButton > button:hover, .stDownloadButton > button:hover {transform: translateY(-2px); box-shadow: 0 8px 18px rgba(99, 102, 241, .28);}
[data-testid="stBaseButton-primary"] {animation: glow 2.4s ease-in-out infinite;}
.typing {display: flex; gap: 6px; padding: .4rem 0;}
.typing span {width: 9px; height: 9px; border-radius: 50%; background: #8b5cf6; animation: dotBounce 1.2s infinite ease-in-out;}
.typing span:nth-child(2) {animation-delay: .15s;} .typing span:nth-child(3) {animation-delay: .3s;}
@media (prefers-reduced-motion: reduce) {
  * {animation: none !important; transition: none !important;}
  .stat-num {--num: var(--final);}
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------- Helpers ----------------

def hero(title: str, subtitle: str, tag: str = "AI Video Assistant") -> None:
    st.markdown(
        f'<div class="hero"><div class="tag">{html.escape(tag)}</div>'
        f"<h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>",
        unsafe_allow_html=True,
    )


def stat_card(index: int, label: str, value: int, suffix: str = "") -> None:
    """Card with a number that counts up from 0 (pure CSS animation)."""
    css = (
        f"<style>@keyframes count{index}{{from{{--num:0}}to{{--num:{value}}}}}"
        f".n{index}{{animation:count{index} 1.4s .3s ease-out both}}</style>"
    )
    body = (
        f'<div class="stat-num n{index}" style="--suffix:\'{suffix}\';--final:{value}"></div>'
        f'<div class="stat-label">{html.escape(label)}</div>'
    )
    with st.container(border=True, key=f"card_{index}"):
        st.markdown(css + body, unsafe_allow_html=True)


def typewriter(text: str, delay: float = 0.015):
    for word in text.split(" "):
        yield word + " "
        time.sleep(delay)


def save_upload(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
    return tmp.name


def count_items(text: str) -> int:
    return len(re.findall(r"^\s*\d+\.", text, flags=re.MULTILINE))


def build_report(result: dict) -> str:
    return (
        f"# {result['title']}\n\n"
        f"## Summary\n{result['summary']}\n\n"
        f"## Action Items\n{result['action_items']}\n\n"
        f"## Key Decisions\n{result['key_decisions']}\n\n"
        f"## Open Questions\n{result['open_questions']}\n"
    )


class Job:
    """A pipeline run that lives in a background thread."""

    def __init__(self):
        self.logs: list[str] = []
        self.result = None
        self.error = None
        self.done = False
        self.started = time.time()


def start_job(source: str, language: str) -> None:
    job = Job()

    def worker():
        try:
            job.result = run_pipeline(source, language, on_progress=job.logs.append)
        except Exception:
            job.error = traceback.format_exc()
            print(job.error)
        finally:
            job.done = True

    threading.Thread(target=worker, daemon=True).start()
    st.session_state.job = job


@st.fragment(run_every=1.5)
def progress_panel() -> None:
    """Polls the background job and shows live progress."""
    job = st.session_state.get("job")
    if job is None:
        return

    if job.done and job.error:
        st.error("The analysis failed. Details below:")
        st.code(job.error, language="text")
        if st.button("Dismiss"):
            st.session_state.pop("job", None)
            st.rerun()
        return

    if job.done:
        st.session_state.result = job.result
        st.session_state.messages = []
        st.session_state.pop("job", None)
        st.toast("Analysis complete!", icon="🎉")
        st.rerun()

    elapsed = int(time.time() - job.started)
    lines = [f"✅ {m}" for m in job.logs[:-1]] + [f"⏳ {m}..." for m in job.logs[-1:]]
    with st.container(border=True, key="card_1"):
        st.markdown("\n\n".join(lines) or "⏳ Starting...")
        st.caption(f"Elapsed: {elapsed // 60}m {elapsed % 60}s. Keep this tab open.")


def reset() -> None:
    for key in ("result", "messages", "pending"):
        st.session_state.pop(key, None)


# ---------------- Sidebar ----------------

job = st.session_state.get("job")
busy = bool(job and not job.done)

with st.sidebar:
    st.markdown('### <span class="wave">🎬</span> Video Assistant', unsafe_allow_html=True)
    input_type = st.radio("Source", ["Upload file", "YouTube URL"], horizontal=True)
    language = st.selectbox(
        "Spoken language",
        ["english", "hinglish"],
        help="Hinglish is transcribed and translated to English with Sarvam AI.",
    )

    source = None
    if input_type == "YouTube URL":
        source = st.text_input("Video URL", placeholder="https://youtube.com/...").strip() or None
        st.caption("YouTube links may be blocked on the hosted version. Upload a file if it fails.")
    else:
        uploaded = st.file_uploader("Video or audio file", type=ALLOWED_TYPES)
        if uploaded:
            source = save_upload(uploaded)

    analyze_clicked = st.button(
        "Analyze", type="primary", use_container_width=True, disabled=busy
    )
    if st.session_state.get("result"):
        st.button("Start over", on_click=reset, use_container_width=True)

    st.caption("Longer videos take longer. Free-tier API limits may add short pauses.")

if analyze_clicked:
    if source:
        start_job(source, language)
    else:
        st.sidebar.warning("Add a URL or upload a file first.")

# ---------------- Main area ----------------

if st.session_state.get("job"):
    hero("Analyzing your video", "This can take a few minutes.", tag="Working")
    progress_panel()
    st.stop()

result = st.session_state.get("result")

if not result:
    hero(
        "Turn any video into notes you can chat with",
        "Transcribe, summarize, extract action items, and ask questions.",
    )
    steps = [
        ("1. Add a source", "Upload a video or audio file, or paste a YouTube link."),
        ("2. Analyze", "Whisper or Sarvam transcribes it, then an LLM structures it."),
        ("3. Explore", "Read the summary, grab action items, and chat with the video."),
    ]
    for i, (col, (head, body)) in enumerate(zip(st.columns(3), steps), 1):
        with col, st.container(border=True, key=f"card_{i}"):
            st.markdown(f"**{head}**")
            st.caption(body)
    st.stop()

# Results view
hero(result["title"], "Your video, analyzed.", tag="Analysis ready")

words = len(result["transcript"].split())
cards = [
    ("Words", words, ""),
    ("Reading time", max(1, round(words / 200)), " min"),
    ("Action items", count_items(result["action_items"]), ""),
    ("Decisions", count_items(result["key_decisions"]), ""),
]
for i, (col, (label, value, suffix)) in enumerate(zip(st.columns(4), cards), 1):
    with col:
        stat_card(i, label, value, suffix)

dl1, dl2, _ = st.columns([1, 1, 3])
dl1.download_button(
    "Download report", build_report(result),
    file_name="video_report.md", mime="text/markdown", use_container_width=True,
)
dl2.download_button(
    "Download transcript", result["transcript"],
    file_name="transcript.txt", mime="text/plain", use_container_width=True,
)

tabs = st.tabs(["Summary", "Action Items", "Key Decisions", "Open Questions", "Transcript", "Chat"])

for tab, key in zip(tabs[:4], ["summary", "action_items", "key_decisions", "open_questions"]):
    with tab:
        st.markdown(result[key])

with tabs[4]:
    st.text_area("Full transcript", result["transcript"], height=420, label_visibility="collapsed")

with tabs[5]:
    for msg in st.session_state.get("messages", []):
        st.chat_message(msg["role"]).write(msg["content"])

    st.caption("Try a suggestion:")
    for col, suggestion in zip(st.columns(len(SUGGESTIONS)), SUGGESTIONS):
        if col.button(suggestion, use_container_width=True):
            st.session_state.pending = suggestion

    question = st.chat_input("Ask something about the video") or st.session_state.pop("pending", None)
    if question:
        st.chat_message("user").write(question)
        with st.chat_message("assistant"):
            holder = st.empty()
            holder.markdown(TYPING_HTML, unsafe_allow_html=True)  # animated dots
            try:
                answer = ask_question(result["rag_chain"], question)
            except Exception as exc:
                answer = f"Sorry, something went wrong: {exc}"
            holder.empty()
            st.write_stream(typewriter(answer))  # typing effect
        st.session_state.messages += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]