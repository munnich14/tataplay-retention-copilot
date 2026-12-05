"""rag.py -- shared retrieval code: chunking, the Chroma collection, retrieve() and the grounded answer().

Embedding model: all-MiniLM-L6-v2. By default Chroma's built-in ONNXMiniLM_L6_V2 embedding function is used
(same model, no PyTorch). Set EMBEDDINGS=sentence-transformers to use SentenceTransformerEmbeddingFunction instead
(needs `pip install sentence-transformers`).
"""
import glob
import os

import chromadb
from chromadb.utils import embedding_functions

from llm_client import call_llm

POLICY_DIR = os.path.join("data", "policies")
FALLBACK = "I don't have enough information to answer that."
GROUNDED_SYSTEM = ("POLICY ASSISTANT. You answer subscriber questions about company policy. Answer using only the "
                   "context below. If the context does not contain the answer, say that you do not have enough "
                   "information to answer.")
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."
_EF = None


def embedding_function():
    """Return (and cache) the all-MiniLM-L6-v2 embedding function."""
    global _EF
    if _EF is None:
        if os.environ.get("EMBEDDINGS", "").lower() == "sentence-transformers":
            _EF = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        else:
            _EF = embedding_functions.ONNXMiniLM_L6_V2()
    return _EF


def embedding_name():
    """Human-readable name of the embedding function in use."""
    return type(embedding_function()).__name__


def chunk_text(text, size=400, overlap=60):
    """Fixed-size character chunks starting every size - overlap characters.

    A start position is used only while start + overlap < len(text), so no chunk is made only of text
    already covered by the previous chunk.
    """
    step, chunks, start = size - overlap, [], 0
    while start == 0 or start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step
        if start + overlap >= len(text):
            break
    return chunks


def load_policies():
    """Return {file name: text} for every policy file."""
    out = {}
    for path in sorted(glob.glob(os.path.join(POLICY_DIR, "*.txt"))):
        with open(path, encoding="utf-8") as f:
            out[os.path.basename(path)] = f.read()
    return out


def build_collection(size=400, overlap=60, name=None):
    """Chunk every policy file and store the chunks in an in-memory Chroma collection with cosine distance."""
    client = chromadb.Client()
    name = name or f"policies_{size}_{overlap}"
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name=name, embedding_function=embedding_function(),
                                   configuration={"hnsw": {"space": "cosine"}})
    ids, docs, metas = [], [], []
    for source, text in load_policies().items():
        for i, ch in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{source}::{i}")
            docs.append(ch)
            metas.append({"source": source, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col


def retrieve(col, query, k=3):
    """Top-k chunks for a query: list of {source, chunk, similarity (= 1 - cosine distance), text}."""
    res = col.query(query_texts=[query], n_results=k)
    return [{"source": m["source"], "chunk": m["chunk"], "similarity": 1 - d, "text": doc}
            for m, d, doc in zip(res["metadatas"][0], res["distances"][0], res["documents"][0])]


def format_context(hits):
    """Each chunk preceded by [<file name>] on its own line, chunks separated by blank lines."""
    return "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)


def answer(col, question, threshold, grounded=True):
    """Grounded policy answer.

    grounded=True: below the similarity threshold return FALLBACK without calling the model; otherwise send the
    POLICY ASSISTANT system message and a 'CONTEXT: ... QUESTION: ...' user message.
    grounded=False: the ungrounded system prompt, no threshold.
    Returns (answer_text, hits).
    """
    hits = retrieve(col, question, k=3)
    if grounded and hits[0]["similarity"] < threshold:
        return FALLBACK, hits
    user = f"CONTEXT:\n{format_context(hits)}\nQUESTION:\n{question}"
    system = GROUNDED_SYSTEM if grounded else UNGROUNDED_SYSTEM
    return call_llm([{"role": "system", "content": system}, {"role": "user", "content": user}]), hits
