"""Chroma vector store helpers."""

from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHROMA_DIR = "vector_db"
COLLECTION_NAME = "meeting_transcript"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL, model_kwargs={"device": "cpu"}
    )


def _open_store() -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR,
    )


def build_vector_store(transcript: str) -> Chroma:
    """Index a transcript, replacing anything stored from earlier runs."""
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

    store = _open_store()
    store.reset_collection()  # prevents mixing transcripts from different videos
    store.add_documents(docs)
    return store


def load_vector_store() -> Chroma:
    return _open_store()


def get_retriever(store: Chroma, k: int = 5):
    return store.as_retriever(search_type="similarity", search_kwargs={"k": k})