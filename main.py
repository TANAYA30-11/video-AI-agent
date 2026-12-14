from dotenv import load_dotenv

load_dotenv()  # must run before the imports below read any env vars

from typing import Callable, Optional  # noqa: E402

from core.extractor import (  # noqa: E402
    extract_action_items,
    extract_key_decisions,
    extract_questions,
)
from core.rag_engine import ask_question, build_rag_chain  # noqa: E402
from core.summarizer import generate_title, summarize  # noqa: E402
from core.transcriber import transcribe_all  # noqa: E402
from utils.audio_processor import process_input  # noqa: E402

# Run one at a time: Groq's free tier has a low tokens-per-minute limit.
LLM_STEPS = {
    "title": ("Generating title", generate_title),
    "summary": ("Writing summary", summarize),
    "action_items": ("Finding action items", extract_action_items),
    "key_decisions": ("Finding key decisions", extract_key_decisions),
    "open_questions": ("Finding open questions", extract_questions),
}


def run_pipeline(
    source: str,
    language: str = "english",
    on_progress: Optional[Callable[[str], None]] = None,
) -> dict:
    """Full pipeline. `on_progress(message)` lets a UI show live status."""
    log = on_progress or print

    log("Downloading and preparing audio")
    chunks = process_input(source)

    log(f"Transcribing {len(chunks)} audio chunk(s)")
    transcript = transcribe_all(chunks, language)
    if not transcript.strip():
        raise ValueError("Transcription produced no text. Check the audio source.")

    results = {}
    for name, (message, step) in LLM_STEPS.items():
        log(message)
        results[name] = step(transcript)

    log("Building chat index")
    return {
        **results,
        "transcript": transcript,
        "rag_chain": build_rag_chain(transcript),
    }


def print_report(result: dict) -> None:
    print("\n" + "=" * 60)
    print(f"Title: {result['title']}")
    print(f"\nSummary:\n{result['summary']}")
    print(f"\nAction Items:\n{result['action_items']}")
    print(f"\nKey Decisions:\n{result['key_decisions']}")
    print(f"\nOpen Questions:\n{result['open_questions']}")
    print("=" * 60)


def chat_loop(rag_chain) -> None:
    print("\nChat with your video (type 'exit' to quit)\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        if question:
            print(f"\nAssistant: {ask_question(rag_chain, question)}\n")


if __name__ == "__main__":
    source = input("Enter YouTube URL or local file path: ").strip()
    language = input("Language (english/hinglish): ").strip() or "english"

    result = run_pipeline(source, language)
    print_report(result)
    chat_loop(result["rag_chain"])