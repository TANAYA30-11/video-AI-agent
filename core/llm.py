"""Shared LLM helpers (single place for model config and chain building)."""

import os

from groq import RateLimitError
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_MODEL = "openai/gpt-oss-20b"


def get_llm(temperature: float = 0.3) -> Runnable:
    """Groq chat model that waits and retries when the rate limit is hit."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing from .env")

    llm = ChatGroq(
        model=os.getenv("GROQ_MODEL", DEFAULT_MODEL),
        groq_api_key=api_key,
        temperature=temperature,
        max_retries=2,
    )
    return llm.with_retry(
        retry_if_exception_type=(RateLimitError,),
        wait_exponential_jitter=True,
        exponential_jitter_params={"initial": 6, "max": 30},
        stop_after_attempt=6,
    )


def build_chain(system_prompt: str, temperature: float = 0.3) -> Runnable:
    """Prompt -> LLM -> string. The input variable is `text`."""
    prompt = ChatPromptTemplate.from_messages(
        [("system", system_prompt), ("human", "{text}")]
    )
    return prompt | get_llm(temperature) | StrOutputParser()


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return splitter.split_text(text)