import pickle
import faiss
import numpy as np
from models.ollama_client import EmbeddingModel
from config import FAISS_INDEX_PATH, METADATA_PATH

from typing import List, Tuple



class Retriever:
    # Class-level variables to ensure we only load FAISS index and metadata ONCE
    _index = None
    _metadata = None
    _global_cache = {}

    def __init__(self):
        self.embedding_model = EmbeddingModel()
        
        # Load FAISS index and metadata only once across all instances
        if Retriever._index is None:
            Retriever._index = faiss.read_index(FAISS_INDEX_PATH)
            
        if Retriever._metadata is None:
            with open(METADATA_PATH, 'rb') as f:
                Retriever._metadata = pickle.load(f)

    def retrieve(self, query: str, k: int = 10) -> Tuple[List[str], np.ndarray]:
        # Use our own class-level cache to prevent lru_cache memory leak with `self`
        cache_key = f"{query}_{k}"
        if cache_key in Retriever._global_cache:
            return Retriever._global_cache[cache_key]

        formatted_query = f"query: {query}"
        query_embedding = self.embedding_model.encode(formatted_query)
        
        distances, indices = Retriever._index.search(query_embedding, k)
        chunks = [Retriever._metadata[idx] for idx in indices[0]]

        result = (chunks, distances[0])
        Retriever._global_cache[cache_key] = result
        return result

    def retrieve_batch(self, queries: List[str], k: int = 10) -> List[Tuple[List[str], np.ndarray]]:
        results = []
        for query in queries:
            results.append(self.retrieve(query, k))
        return results
