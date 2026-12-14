"""Question answering over the transcript (RAG)."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from core.llm import get_llm
from core.vector_store import build_vector_store, get_retriever, load_vector_store

RAG_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert meeting assistant. Answer the user's question "
        "based ONLY on the meeting transcript context provided below.\n\n"
        "If the answer is not found in the context, say:\n"
        '"I could not find this information in the meeting transcript."\n\n'
        "Be concise and precise. If quoting someone, say so clearly.\n\n"
        "Context from meeting transcript:\n{context}",
    ),
    ("human", "{question}"),
])


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def _make_chain(vector_store) -> Runnable:
    retriever = get_retriever(vector_store)
    return (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | RAG_PROMPT
        | get_llm(temperature=0.3)
        | StrOutputParser()
    )


def build_rag_chain(transcript: str) -> Runnable:
    return _make_chain(build_vector_store(transcript))


def load_rag_chain() -> Runnable:
    return _make_chain(load_vector_store())


def ask_question(rag_chain: Runnable, question: str) -> str:
    return rag_chain.invoke(question)