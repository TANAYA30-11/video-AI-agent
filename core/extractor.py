"""Extract action items, decisions and open questions (chunk-safe)."""

from core.llm import build_chain, split_text

CHUNK_SIZE = 12000
CHUNK_OVERLAP = 500
EMPTY_MSG = "No transcript available."

ACTION_ITEMS_PROMPT = (
    "You are an expert meeting analyst. From the transcript, extract all action "
    "items. For each provide:\n"
    "- Task description\n"
    "- Owner (who is responsible)\n"
    "- Deadline (if mentioned, otherwise write 'Not specified')\n\n"
    "Format as a numbered list. If none are found, say 'No action items found.'"
)
DECISIONS_PROMPT = (
    "You are an expert meeting analyst. From the transcript, extract all key "
    "decisions made. Format as a numbered list. "
    "If none are found, say 'No key decisions found.'"
)
QUESTIONS_PROMPT = (
    "From the transcript, extract all unresolved questions or topics needing "
    "follow-up. Format as a numbered list. "
    "If none are found, say 'No open questions found.'"
)
MERGE_PROMPT = (
    "You are given several partial lists extracted from different parts of one "
    "transcript. Merge them into a single numbered list, remove duplicates, "
    "and keep the original format of each item. Ignore any 'No ... found' lines "
    "unless every list says so."
)


def _extract(transcript: str, system_prompt: str) -> str:
    if not transcript.strip():
        return EMPTY_MSG

    chain = build_chain(system_prompt, temperature=0.2)
    chunks = split_text(transcript, CHUNK_SIZE, CHUNK_OVERLAP)

    if len(chunks) == 1:
        return chain.invoke({"text": chunks[0]})

    partials = [chain.invoke({"text": chunk}) for chunk in chunks]
    return build_chain(MERGE_PROMPT, temperature=0.2).invoke(
        {"text": "\n\n---\n\n".join(partials)}
    )


def extract_action_items(transcript: str) -> str:
    return _extract(transcript, ACTION_ITEMS_PROMPT)


def extract_key_decisions(transcript: str) -> str:
    return _extract(transcript, DECISIONS_PROMPT)


def extract_questions(transcript: str) -> str:
    return _extract(transcript, QUESTIONS_PROMPT)