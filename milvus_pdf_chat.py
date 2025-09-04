import os
import glob
import uuid
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from pymilvus import (
    connections, utility, FieldSchema, CollectionSchema, DataType, Collection
)

# ---------------------------
# Config (env overrides optional)
# ---------------------------
MILVUS_HOST = os.environ.get("MILVUS_HOST", "127.0.0.1")
MILVUS_PORT = os.environ.get("MILVUS_PORT", "19530")
COLLECTION = os.environ.get("MILVUS_COLLECTION", "pdf_knowledge_base")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")  # 384-dim
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", 200))
TOP_K = int(os.environ.get("TOP_K", 10))

# ---------------------------
# Data structs
# ---------------------------
@dataclass
class Chunk:
    doc_id: str
    source: str
    page: int
    chunk_id: int
    text: str

# ---------------------------
# PDF loading & chunking
# ---------------------------
def read_pdf(path: str) -> List[Tuple[int, str]]:
    reader = PdfReader(path)
    out = []
    for i, page in enumerate(reader.pages, start=1):
        txt = page.extract_text() or ""
        txt = " ".join(txt.split())
        if txt.strip():
            out.append((i, txt))
    return out

def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    if not text:
        return []
    chunks = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size]
        if chunk.strip():
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks

def load_and_chunk_pdfs(paths: List[str]) -> List[Chunk]:
    all_chunks: List[Chunk] = []
    for path in paths:
        doc_id = str(uuid.uuid4())
        pages = read_pdf(path)
        cid = 0
        for page_no, page_text in pages:
            for chunk_text_str in chunk_text(page_text, CHUNK_SIZE, CHUNK_OVERLAP):
                all_chunks.append(
                    Chunk(
                        doc_id=doc_id,
                        source=os.path.basename(path),
                        page=page_no,
                        chunk_id=cid,
                        text=chunk_text_str,
                    )
                )
                cid += 1
    return all_chunks

# ---------------------------
# Embeddings
# ---------------------------
def embed_texts(model: SentenceTransformer, texts: List[str]) -> np.ndarray:
    embs = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    return np.asarray(embs, dtype=np.float32)

# ---------------------------
# Milvus helpers
# ---------------------------
def connect_milvus():
    connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)

def ensure_collection(vector_dim: int) -> Collection:
    if utility.has_collection(COLLECTION):
        col = Collection(COLLECTION)
        return col

    id_f = FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True)
    source_f = FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=512)
    page_f = FieldSchema(name="page", dtype=DataType.INT64)
    chunk_id_f = FieldSchema(name="chunk_id", dtype=DataType.INT64)
    text_f = FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535)
    vec_f = FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=vector_dim)

    schema = CollectionSchema(
        fields=[id_f, source_f, page_f, chunk_id_f, text_f, vec_f],
        description="PDF knowledge base"
    )
    col = Collection(name=COLLECTION, schema=schema)

    # Create a vector index (HNSW here; IVF_* also fine)
    index_params = {
        "index_type": "HNSW",
        "metric_type": "COSINE",
        "params": {"M": 16, "efConstruction": 200}
    }
    col.create_index(field_name="vector", index_params=index_params)
    return col

def upsert_chunks(col: Collection, chunks: List[Chunk], vectors: np.ndarray):
    assert len(chunks) == len(vectors)
    sources, pages, chunk_ids, texts = [], [], [], []
    for ch in chunks:
        sources.append(ch.source)
        pages.append(int(ch.page))
        chunk_ids.append(int(ch.chunk_id))
        texts.append(ch.text)

    entities = [sources, pages, chunk_ids, texts, vectors.tolist()]
    # Order matters: it must align with schema fields excluding the auto_id pk.
    # Schema: [id (auto), source, page, chunk_id, text, vector]
    col.insert(entities)
    col.flush()

def search(
    col: Collection,
    query_vec: np.ndarray,
    top_k: int = 10,
    source_filter: Optional[str] = None
):
    # Build an optional filter expression on the scalar fields (e.g., source)
    expr = None
    if source_filter:
        # NOTE: make sure source_filter doesn't contain quotes in real apps
        expr = f'source == "{source_filter}"'

    # Load the collection into memory for search (no-op if already loaded)
    col.load()

    search_params = {"metric_type": "COSINE", "params": {"ef": 64}}  # for HNSW
    results = col.search(
        data=[query_vec.tolist()],
        anns_field="vector",
        param=search_params,
        limit=top_k,
        expr=expr,
        output_fields=["source", "page", "chunk_id", "text"]
    )
    return results

# ---------------------------
# Tiny “chat” loop
# ---------------------------
def answer_question(col: Collection, model: SentenceTransformer, question: str, top_k: int = TOP_K) -> str:
    qv = embed_texts(model, [question])[0]
    results = search(col, qv, top_k=top_k)

    if not results or len(results[0]) == 0:
        return "No relevant context found."

    lines = []
    for i, hit in enumerate(results[0], start=1):
        src = hit.entity.get("source")
        page = hit.entity.get("page")
        txt = hit.entity.get("text") or ""
        snippet = txt[:600]
        score = hit.distance if hit.distance is not None else None  # COSINE distance → similarity
        lines.append(f"[{i}] {src} p.{page} • score={score:.3f}\n{snippet}")

    return (
        f"Question: {question}\n\n"
        f"Most relevant excerpts:\n\n" + "\n\n".join(lines) +
        "\n\nTip: /filter <filename.pdf> to restrict by file."
    )

# ---------------------------
# Main
# ---------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Simple PDF→Milvus→Chat retriever")
    parser.add_argument("--pdf_dir", type=str, default="./pdfs", help="Folder with PDFs")
    parser.add_argument("--index", action="store_true", help="Index/refresh the collection from PDFs")
    parser.add_argument("--drop", action="store_true",
                    help="Drop the collection before indexing (clears duplicates).")
    args = parser.parse_args()

    print(f"Connecting to Milvus at {MILVUS_HOST}:{MILVUS_PORT}")
    connect_milvus()
    model = SentenceTransformer(EMBED_MODEL)

    col = ensure_collection(vector_dim=model.get_sentence_embedding_dimension())

    if args.drop and utility.has_collection(COLLECTION):
        print(f"Dropping existing collection '{COLLECTION}'...")
        utility.drop_collection(COLLECTION)

    if args.index:
        paths = sorted(glob.glob(os.path.join(args.pdf_dir, "*.pdf")))
        if not paths:
            print(f"No PDFs found in {args.pdf_dir}. Put files there and re-run with --index.")
            return

        print(f"Found {len(paths)} PDFs. Chunking…")
        chunks = load_and_chunk_pdfs(paths)
        print(f"Total chunks: {len(chunks)}")

        print("Embedding chunks…")
        vecs = embed_texts(model, [c.text for c in chunks])

        print("Upserting to Milvus…")
        upsert_chunks(col, chunks, vecs)
        print("Done indexing.\n")

    print("Chat mode: ask questions about your PDFs. Type 'exit' to quit.")
    print("You can filter to a specific file with `/filter filename.pdf`")
    active_filter = None

    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        if q.startswith("/filter"):
            parts = q.split(maxsplit=1)
            active_filter = parts[1].strip() if len(parts) > 1 else None
            print(f"(Filter set to: {active_filter})")
            continue

        qv = embed_texts(model, [q])[0]
        res = search(col, qv, top_k=TOP_K, source_filter=active_filter)

        if not res or len(res[0]) == 0:
            print("Bot: No relevant context found.")
            continue

        lines = []
        for i, hit in enumerate(res[0], start=1):
            src = hit.entity.get("source")
            print("hit: ", hit)
            page = hit.entity.get("page")
            txt = hit.entity.get("text") or ""
            snippet = txt[:800]
            sim = 1 - hit.distance if hit.distance is not None else None
            lines.append(f"[{i}] {src} p.{page} • score={sim:.3f}\n{snippet}")

        print("\nBot:\n" + "\n\n".join(lines))

if __name__ == "__main__":
    main()
