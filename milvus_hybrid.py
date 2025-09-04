from __future__ import annotations

import os
import glob
import math
import argparse
import uuid
from dataclasses import dataclass
from typing import List, Tuple, Iterable, Dict
from pymilvus import IndexType, DataType, FunctionType, MilvusClient, Function, connections,utility


connections.connect(uri="http://localhost:19530")
print("Server:", utility.get_server_version())          # e.g., v2.6.x/v2.5.x required for BM25 builtin
client = MilvusClient(uri="http://localhost:19530")
d = client.describe_collection("docs_hybrid")
for f in d.get("fields", []):
    print(f["name"], "is_primary:", f.get("is_primary"), "auto_id:", f.get("auto_id"))


from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

# -------------------------
# Config
# -------------------------
MILVUS_URI = os.getenv("MILVUS_URI", "http://localhost:19530")
COLL       = os.getenv("COLLECTION", "docs_hybrid")
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Chunking params
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

# -------------------------
# Helpers
# -------------------------

def _chunks(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    out = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + size)
        out.append(text[start:end])
        if end == n:
            break
        start = max(0, end - overlap)
    return out


def load_pdfs(pdf_paths: List[str]) -> List[Tuple[str, str, int]]:
    """Return list of (doc_id, chunk_text, page_no)."""
    rows: List[Tuple[str, str, int]] = []
    for path in pdf_paths:
        try:
            reader = PdfReader(path)
            base_id = os.path.splitext(os.path.basename(path))[0]
            for i, page in enumerate(reader.pages):
                try:
                    raw = page.extract_text() or ""
                except Exception:
                    raw = ""
                for ch in _chunks(raw):
                    rid = f"{base_id}:{i}:{uuid.uuid4().hex[:8]}"
                    rows.append((rid, ch, i))
        except Exception as e:
            print(f"[WARN] Failed to read {path}: {e}")
    return rows


# -------------------------
# Milvus schema + indexes
# -------------------------

def ensure_collection(client: MilvusClient, embedding_dim: int) -> None:
    if client.has_collection(COLL):
        return

    print(f"[Milvus] Creating collection '{COLL}' …")
    schema = client.create_schema(auto_id=False, enable_dynamic_fields=True)

    # always present
    schema.add_field("id",    DataType.VARCHAR, is_primary=True, max_length=128)
    schema.add_field("text",  DataType.VARCHAR, max_length=65535, enable_analyzer=True)
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=embedding_dim)
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)

    try:
        schema.add_function(Function(
            name="text_bm25",
            input_field_names=["text"],
            output_field_names=["sparse"],
            function_type=FunctionType.BM25,
        ))
    except Exception as e:
      
        print("[Milvus][WARN] BM25 function unavailable; continuing dense-only.", e)
      
        _has_sparse_for_index = False
    else:
        _has_sparse_for_index = True
   

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="dense",
        index_type=IndexType.HNSW,     # this enum exists even on old builds
        metric_type="COSINE",
        params={"M": 16, "efConstruction": 200},
    )

    # add sparse/BM25 index only when fully supported
    if _has_sparse_for_index:
        index_params.add_index(
            field_name="sparse",
            index_name="sparse_inverted_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="BM25",
            params={"bm25_k1": 1.2, "bm25_b": 0.75}, 
        )

    client.create_collection(collection_name=COLL, schema=schema, index_params=index_params)
    print("[Milvus] Collection created.")


# -------------------------
# Ingestion
# -------------------------

def index_pdfs(client: MilvusClient, embedder: SentenceTransformer, pdf_dir: str):
    paths = sorted(glob.glob(os.path.join(pdf_dir, "*.pdf")))
    if not paths:
        print(f"[Index] No PDFs found in {pdf_dir}")
        return

    ensure_collection(client, embedding_dim=embedder.get_sentence_embedding_dimension())

    print(f"[Index] Reading {len(paths)} PDFs …")
    chunks = load_pdfs(paths)
    print(f"[Index] Total chunks: {len(chunks)}")

    batch, B = [], 128
    for rid, text, page_no in chunks:
        vec = embedder.encode(text)
        batch.append({"id": rid, "text": text, "dense": vec})
        if len(batch) >= B:
            client.insert(collection_name=COLL, data=batch)
            batch.clear()
    if batch:
        client.insert(collection_name=COLL, data=batch)
    client.flush(COLL)
    print("[Index] Done.")


# -------------------------
# Retrieval: dense + BM25, fused in Python
# -------------------------

@dataclass
class Hit:
    id: str
    text: str
    score: float  # higher is better after fusion


def _rrf_fuse(dense_hits: List[Hit], sparse_hits: List[Hit], k: int = 60, top_k: int = 5) -> List[Hit]:
    ranks: Dict[str, float] = {}
    payload: Dict[str, Hit] = {}

    def add(list_hits: List[Hit]):
        for r, h in enumerate(list_hits, start=1):
            ranks[h.id] = ranks.get(h.id, 0.0) + 1.0 / (k + r)
            if h.id not in payload:
                payload[h.id] = h

    add(dense_hits)
    add(sparse_hits)

    fused = [Hit(id=i, text=payload[i].text, score=s) for i, s in ranks.items()]
    fused.sort(key=lambda x: x.score, reverse=True)
    return fused[:top_k]


def _normalize(vals: List[float]) -> List[float]:
    if not vals:
        return []
    mn, mx = min(vals), max(vals)
    if mx <= mn + 1e-9:
        return [0.0 for _ in vals]
    return [(v - mn) / (mx - mn) for v in vals]


def _weighted_fuse(dense_hits: List[Hit], sparse_hits: List[Hit], w_dense: float = 0.6, top_k: int = 5) -> List[Hit]:
    # Map id -> scores
    d_map = {h.id: h for h in dense_hits}
    s_map = {h.id: h for h in sparse_hits}
    ids = set(d_map.keys()) | set(s_map.keys())

    d_scores = _normalize([d_map.get(i, Hit(i, "", 0.0)).score for i in ids])
    s_scores = _normalize([s_map.get(i, Hit(i, "", 0.0)).score for i in ids])
    id_list = list(ids)

    fused: List[Hit] = []
    for i, did in enumerate(id_list):
        ds = d_scores[i]
      
        ss = s_scores[i]
        text = (d_map.get(did) or s_map.get(did)).text
        fused.append(Hit(did, text, w_dense * ds + (1 - w_dense) * ss))
    fused.sort(key=lambda x: x.score, reverse=True)
    return fused[:top_k]


def dense_search(client: MilvusClient, embedder: SentenceTransformer, query: str, overfetch: int = 15) -> List[Hit]:
    qv = embedder.encode(query)
    res = client.search(
        collection_name=COLL,
        data=[qv],
        anns_field="dense",
        limit=overfetch,
        search_params={"metric_type": "COSINE", "params": {"ef": 64}},
        output_fields=["id", "text"],
    )
    hits = []
    for h in res[0]:
        # pymilvus returns distance for COSINE by default; convert to similarity = 1 - dist
        sim = float(h.distance)
        hits.append(Hit(id=h["id"], text=h["text"], score=sim))
    return hits


def sparse_bm25_search(client: MilvusClient, query: str, overfetch: int = 15) -> List[Hit]:
    # Note: for BM25 sparse search, pass raw query string in data
    res = client.search(
        collection_name=COLL,
        data=[query],
        anns_field="sparse",
        limit=overfetch,
        search_params={"params": {"drop_ratio_search": 0.2}},
        output_fields=["id", "text"],
    )
    hits = []
    # For sparse BM25, higher score is better and returned as 'score' (not distance)
    for h in res[0]:
        score = float(getattr(h, "score", 0.0) or 0.0)
        hits.append(Hit(id=h["id"], text=h["text"], score=score))
    return hits


def hybrid_retrieve(client: MilvusClient, embedder: SentenceTransformer, query: str, top_k: int = 6,
                    mode: str = "rrf", dense_weight: float = 0.6) -> List[Hit]:
    d_hits = dense_search(client, embedder, query, overfetch=max(20, top_k * 3))
    print("d hits" , d_hits)
    s_hits = sparse_bm25_search(client, query, overfetch=max(20, top_k * 3))
    print("s    hits" , s_hits)
    if mode == "weighted":
        print("WEIGHTED FUSE")
        return _weighted_fuse(d_hits, s_hits, w_dense=dense_weight, top_k=top_k)
    print("RRF FUSE")
    return _rrf_fuse(d_hits, s_hits, k=60, top_k=top_k)


# -------------------------
# Tiny QA loop (plug your own LLM)
# -------------------------

def build_context(hits: List[Hit]) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        parts.append(f"[Chunk {i}]\n document : {h.id} \n   text: {h.text}")
    return "\n\n".join(parts)


# def simple_answer(query: str, context: str) -> str:
#     # Placeholder: rule-based summary. Replace with your LLM call.
#     # This keeps the script runnable without API keys.
#     lines = context.splitlines()
#     out = ["(Demo answer — replace 'simple_answer' with an LLM call)", f"Q: {query}", "Key context lines:"]
#     for ln in lines[:12]:
#         if ln.strip():
#             out.append("- " + ln.strip()[:800])
#     return "\n".join(out)


# -------------------------
# CLI
# -------------------------

def main():
    ap = argparse.ArgumentParser(description="Simple PDF→Milvus→Chat (Hybrid)")
    ap.add_argument("--pdf_dir", type=str, default="./pdfs", help="Folder with PDFs")
    ap.add_argument("--index", action="store_true", help="Index/refresh the collection from PDFs")
    ap.add_argument("--drop", action="store_true", help="Drop the collection")
    ap.add_argument("--chat", action="store_true", help="Start interactive QA loop")
    ap.add_argument("--mode", type=str, default="rrf", choices=["rrf", "weighted"], help="Hybrid fusion mode")
    ap.add_argument("--dense_weight", type=float, default=0.6, help="Weight for dense in 'weighted' mode")
    args = ap.parse_args()

    print(f"Connecting to Milvus at {MILVUS_URI}")
    client = MilvusClient(uri=MILVUS_URI)
    embedder = SentenceTransformer(EMBED_MODEL_NAME)

    if args.drop:
        if client.has_collection(COLL):
            print(f"[Drop] Dropping '{COLL}' …")
            client.drop_collection(COLL)
            print("[Drop] Done.")
        else:
            print(f"[Drop] Collection '{COLL}' does not exist.")

    if args.index:
        index_pdfs(client, embedder, args.pdf_dir)

    if args.chat:
        ensure_collection(client, embedder.get_sentence_embedding_dimension())
        print("\n== Chat mode ==  (Ctrl+C to exit)")
        while True:
            try:
                q = input("\nYou: ").strip()
                if not q:
                    continue
                hits = hybrid_retrieve(client, embedder, q, top_k=6, mode="weighted", dense_weight=args.dense_weight)

                print("hits : " , hits)
                ctx = build_context(hits)
                print("ctx:" ,f"\n{ctx}")
                # ans = simple_answer(q, ctx)
                # print("\n" + ans)
            except KeyboardInterrupt:
                print("\nBye!")
                break


if __name__ == "__main__":
    main()
