"""Chroma vector store helpers (in-memory, one collection per transcript)."""

import uuid
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

_last_store = None


@lru_cache(maxsize=1)
def get_embeddings() -> FastEmbedEmbeddings:
    return FastEmbedEmbeddings(model_name=EMBEDDING_MODEL)


def build_vector_store(transcript: str) -> Chroma:
    """Index a transcript into a fresh, private in-memory collection."""
    global _last_store

    if not transcript.strip():
        raise ValueError("Cannot build a vector store from an empty transcript.")

    print("Building vector store...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    docs = [
        Document(page_content=chunk, metadata={"chunk_index": i})
        for i, chunk in enumerate(splitter.split_text(transcript))
    ]

    store = Chroma(
        collection_name=f"transcript_{uuid.uuid4().hex}",
        embedding_function=get_embeddings(),
    )
    store.add_documents(docs)
    _last_store = store
    return store


def load_vector_store() -> Chroma:
    if _last_store is None:
        raise RuntimeError("No transcript has been indexed yet.")
    return _last_store


def get_retriever(store: Chroma, k: int = 5):
    return store.as_retriever(search_type="similarity", search_kwargs={"k": k})