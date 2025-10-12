# utils.py - UPDATED
import os, pickle, faiss, numpy as np
from sentence_transformers import SentenceTransformer

INDEX_DIR = "./rag_index"
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def load_index(index_dir=INDEX_DIR):
    index_path = os.path.join(index_dir, "faiss_index.bin")
    meta_path = os.path.join(index_dir, "metadatas.pkl")
    ids_path = os.path.join(index_dir, "ids.pkl")
    
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"No FAISS index found at {index_path}. Run build_rag_index.py first.")
    
    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        metadatas = pickle.load(f)
    with open(ids_path, "rb") as f:
        ids = pickle.load(f)
    
    return index, metadatas, ids

class RAGRetriever:
    def __init__(self):
        self.index, self.metadatas, self.ids = load_index()
        self.embedder = SentenceTransformer(EMB_MODEL)
        print(f"RAG initialized with {len(self.metadatas)} chunks")
    
    def search(self, query: str, top_k: int = 5):
        query_emb = self.embedder.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_emb)
        
        scores, idxs = self.index.search(query_emb, top_k)
        
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0 or idx >= len(self.metadatas):
                continue
            md = self.metadatas[idx]
            results.append({
                "score": float(score),
                "source": md.get("source"),
                "chunk_index": md.get("chunk_index"),
                "doc_id": md.get("doc_id"),
                "text": md.get("text")
            })
        return results

# Global retriever instance
retriever = None

def retrieve(query: str, top_k: int = 5):
    global retriever
    if retriever is None:
        retriever = RAGRetriever()
    return retriever.search(query, top_k)
