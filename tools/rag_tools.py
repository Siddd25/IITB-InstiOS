import re
from collections import defaultdict
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

# Always resolves to <project_root>/storage/chroma_db regardless of CWD
BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "storage" / "chroma_db"


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


_embed_model = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")
_reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")

_vectorstore = Chroma(
    collection_name="iitb_campus_kb",
    embedding_function=_embed_model,
    persist_directory=str(CHROMA_DIR),
)
_vector_retriever = _vectorstore.as_retriever(search_kwargs={"k": 12})

_stored = _vectorstore.get(include=["documents", "metadatas"])
_all_docs = [
    Document(page_content=text, metadata=meta or {})
    for text, meta in zip(_stored.get("documents", []), _stored.get("metadatas", []))
]
print(f"[RAG Init] Loaded {len(_all_docs)} chunks from {CHROMA_DIR}")

_bm25_retriever = (
    BM25Retriever.from_documents(_all_docs, preprocess_func=_tokenize)
    if _all_docs
    else None
)
if _bm25_retriever:
    _bm25_retriever.k = 12

def add_documents_to_kb(new_chunks: list[Document]) -> None:
    """Add new Document chunks to Chroma and refresh the in-memory BM25 index."""
    global _bm25_retriever
    if not new_chunks:
        return

    # 1. Persist vectors and text to Chroma
    _vectorstore.add_documents(new_chunks)

    # 2. Update in-memory list and rebuild BM25
    _all_docs.extend(new_chunks)
    _bm25_retriever = BM25Retriever.from_documents(_all_docs, preprocess_func=_tokenize)
    _bm25_retriever.k = 12
    print(f"[RAG] Added {len(new_chunks)} chunks. Total docs: {len(_all_docs)}")


@tool
def search_knowledge_base(query: str) -> str:
    """
    Search the IITB campus knowledge base (running courses, slots, instructors,
    eligibility restrictions, ASC rules, circulars, and emails) using hybrid RAG.
    Args:
        query: Specific search query (e.g., 'IE 624 slot and instructor').
    """
    print(f"[RAG Tool] Searching for: {query!r} (Total docs: {len(_all_docs)})")
    if not _all_docs or _bm25_retriever is None:
        return "Knowledge base is currently empty."

    bm25_docs = _bm25_retriever.invoke(query)
    vec_docs = _vector_retriever.invoke(query)

    scores: dict[str, float] = defaultdict(float)
    doc_map: dict[str, Document] = {}
    k_rrf = 60

    for rank, doc in enumerate(bm25_docs, start=1):
        scores[doc.page_content] += 0.5 / (k_rrf + rank)
        doc_map[doc.page_content] = doc

    for rank, doc in enumerate(vec_docs, start=1):
        scores[doc.page_content] += 0.5 / (k_rrf + rank)
        doc_map[doc.page_content] = doc

    candidates = [doc_map[c] for c in sorted(scores, key=scores.get, reverse=True)][:15]
    if not candidates:
        return "No relevant documents found in the knowledge base."

    pairs = [[query, d.page_content] for d in candidates]
    rerank_scores = _reranker.predict(pairs)
    top_docs = [
        doc for _, doc in sorted(zip(rerank_scores, candidates), key=lambda x: x[0], reverse=True)[:5]
    ]

    expanded_results = []
    seen_sources = set()

    for doc in top_docs:
        src = doc.metadata.get("source", "unknown")
        if src in seen_sources:
            continue
        seen_sources.add(src)

        # If it's a single-entity page (like a course info or grading doc), pull all its chunks
        if src != "unknown":
            full_doc = _vectorstore.get(where={"source": src}, include=["documents"])
            combined_text = "\n".join(full_doc.get("documents", []))
            expanded_results.append(f"[Source: {src}]\n{combined_text}")
        else:
            expanded_results.append(f"[Source: {src}]\n{doc.page_content}")

    return "\n\n---\n\n".join(expanded_results[:3])  # Keep top 3 full sources