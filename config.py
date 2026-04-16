import os
import torch

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECTOR_DB_DIR = os.path.join(BASE_DIR, "vector_db")
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Vector DB files
FAISS_INDEX_PATH = os.path.join(VECTOR_DB_DIR, "faiss.index")
METADATA_PATH = os.path.join(VECTOR_DB_DIR, "metadata.pkl")

# Dataset prompt files
DATASET_PROMPTS = {
    "hotpotqa": os.path.join(DATA_DIR, "prompt_hotpotQA.json"),
    "squad2": os.path.join(DATA_DIR, "prompt_squad2.json")
}

# Ollama Models Configuration
GENERATOR_MODELS = [
    "qwen2.5:3b",
    "deepseek-r1:1.5b",
    "gemma2:2b",
    "phi3:3.8b",
    "llama3.2:3b"
]

JUDGE_MODEL = "llama3.2:3b"

# Model-specific max tokens
MODEL_SPECIFIC_SETTINGS = {
    "deepseek-r1:1.5b": {"max_tokens": 250},
    "qwen2.5:3b": {"max_tokens": 50},
    "gemma2:2b": {"max_tokens": 50},
    "phi3:3.8b": {"max_tokens": 50},
    "llama3.2:3b": {"max_tokens": 50}
}

# BGE Embedding Model (on CPU)
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

# Supporting models (all on CPU)
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"  # FEVER trained, highly accurate for claims and lightweight (~350MB)

# Generation settings
MAX_NEW_TOKENS = 50

# Batch settings
BATCH_SIZE = 8

# Retrieval settings
VANILLA_K = 10
VARIABLE_K_VALUES = [5, 10, 20]
RERANK_INITIAL_K = 20
RERANK_FINAL_K = 5
CLAIM_K = 5

# Claim verification thresholds
ENTAILMENT_THRESHOLD = 0.45
CONTRADICTION_THRESHOLD = 0.4
ABSTENTION_THRESHOLD = 0.6
ABSTENTION_MIN_VALID_CLAIMS = 1

# Device settings - LLM on GPU via Ollama, everything else on CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Memory optimization
CLEAR_CACHE_BETWEEN_TECHNIQUES = True

# Ollama settings
OLLAMA_TIMEOUT = 60
OLLAMA_MAX_RETRIES = 2

# Chunking parameters
CHUNK_SIZE = 300
OVERLAP = 50
