"""Map-reduce summary and title generation."""

from core.llm import build_chain, split_text

CHUNK_SIZE = 3000
CHUNK_OVERLAP = 200

MAP_PROMPT = (
    "Summarize this portion of a transcript concisely. "
    "Preserve important facts, decisions and key information."
)
REDUCE_PROMPT = (
    "You are an expert summarizer. Combine these partial summaries "
    "into one professional, well-organized summary using bullet points."
)
SINGLE_PROMPT = (
    "You are an expert summarizer. Summarize this transcript into a "
    "professional, well-organized summary using bullet points."
)
TITLE_PROMPT = (
    "Generate a short, professional title (maximum 8 words). Return only the title."
)


def summarize(transcript: str) -> str:
    if not transcript.strip():
        return "No transcript available to summarize."

    chunks = split_text(transcript, CHUNK_SIZE, CHUNK_OVERLAP)

    # Short transcript: one call is enough.
    if len(chunks) == 1:
        return build_chain(SINGLE_PROMPT).invoke({"text": chunks[0]})

    map_chain = build_chain(MAP_PROMPT)
    partials = [map_chain.invoke({"text": chunk}) for chunk in chunks]
    return build_chain(REDUCE_PROMPT).invoke({"text": "\n\n".join(partials)})


def generate_title(transcript: str) -> str:
    if not transcript.strip():
        return "Untitled Video"
    return build_chain(TITLE_PROMPT).invoke({"text": transcript[:2000]}).strip()