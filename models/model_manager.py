import torch
import logging
import gc
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


class ModelManager:
    """Singleton manager that loads all models once and keeps them"""

    _instance = None
    _initialized = False

    # Singleton instances
    _embedding_model = None
    _reranker_model = None
    _reranker_tokenizer = None
    _nli_model = None
    _nli_tokenizer = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def initialize(cls):
        """Initialize all models once"""
        if cls._initialized:
            logger.info("Models already initialized, reusing...")
            return

        logger.info("="*60)
        logger.info("INITIALIZING ALL MODELS (This happens only once)")
        logger.info("="*60)

        # Force garbage collection before loading
        gc.collect()

        # Load embedding model
        cls._load_embedding_model()

        # Load reranker model
        cls._load_reranker_model()

        # Load NLI model
        cls._load_nli_model()

        cls._initialized = True
        logger.info("✅ All models initialized successfully!")

    @classmethod
    def _load_embedding_model(cls):
        """Load embedding model on CPU with memory optimization"""
        try:
            from sentence_transformers import SentenceTransformer
            from config import EMBEDDING_MODEL

            logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
            # Load with specific settings to reduce memory
            cls._embedding_model = SentenceTransformer(
                EMBEDDING_MODEL,
                device="cpu",
                cache_folder=None  # Don't cache to disk
            )
            # Put in evaluation mode
            cls._embedding_model.eval()
            logger.info("✅ Embedding model loaded on CPU")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise

    @classmethod
    def _load_reranker_model(cls):
        """Load reranker model on CPU with memory optimization"""
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            from config import RERANKER_MODEL
            import torch

            logger.info(f"Loading reranker model: {RERANKER_MODEL}")
            cls._reranker_model = AutoModelForSequenceClassification.from_pretrained(
                RERANKER_MODEL,
                torch_dtype=torch.float32
            )
            cls._reranker_tokenizer = AutoTokenizer.from_pretrained(
                RERANKER_MODEL)
            cls._reranker_model = cls._reranker_model.to("cpu")
            cls._reranker_model.eval()

            # Clear any temporary memory
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            gc.collect()

            logger.info("✅ Reranker model loaded on CPU")
        except Exception as e:
            logger.error(f"Failed to load reranker model: {e}")
            raise

    @classmethod
    def _load_nli_model(cls):
        """Load NLI model on CPU with memory optimization"""
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            from config import NLI_MODEL
            import torch

            logger.info(f"Loading NLI model: {NLI_MODEL}")
            logger.info("This may take a minute on first run...")

            cls._nli_model = AutoModelForSequenceClassification.from_pretrained(
                NLI_MODEL,
                torch_dtype=torch.float32
            )
            cls._nli_tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL)
            cls._nli_model = cls._nli_model.to("cpu")
            cls._nli_model.eval()

            # Clear any temporary memory
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            gc.collect()

            logger.info("✅ NLI model loaded on CPU")
        except Exception as e:
            logger.warning(f"Failed to load NLI model: {e}")
            logger.warning("NLI will use simple keyword matching fallback")
            cls._nli_model = None
            cls._nli_tokenizer = None

    @classmethod
    def get_embedding_model(cls):
        """Get embedding model (already loaded)"""
        if not cls._initialized:
            cls.initialize()
        return cls._embedding_model

    @classmethod
    def get_reranker_model(cls):
        """Get reranker model (already loaded)"""
        if not cls._initialized:
            cls.initialize()
        return cls._reranker_model, cls._reranker_tokenizer

    @classmethod
    def get_nli_model(cls):
        """Get NLI model (already loaded)"""
        if not cls._initialized:
            cls.initialize()
        return cls._nli_model, cls._nli_tokenizer

    @classmethod
    def clear_models(cls):
        """Clear all models from memory"""
        logger.info("Clearing HuggingFace models from CPU memory...")

        if cls._embedding_model is not None:
            del cls._embedding_model
            cls._embedding_model = None

        if cls._reranker_model is not None:
            del cls._reranker_model
            cls._reranker_model = None

        if cls._reranker_tokenizer is not None:
            del cls._reranker_tokenizer
            cls._reranker_tokenizer = None

        if cls._nli_model is not None:
            del cls._nli_model
            cls._nli_model = None

        if cls._nli_tokenizer is not None:
            del cls._nli_tokenizer
            cls._nli_tokenizer = None

        # Force garbage collection
        gc.collect()

        # Clear CUDA cache if available
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        cls._initialized = False
        logger.info("✅ All HuggingFace models cleared from CPU memory")

    @classmethod
    def is_initialized(cls):
        return cls._initialized
