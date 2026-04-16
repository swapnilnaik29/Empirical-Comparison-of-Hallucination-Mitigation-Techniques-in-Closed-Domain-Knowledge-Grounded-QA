import requests
import json
import time
import re
import concurrent.futures
from typing import List, Optional
import logging
import numpy as np
import gc

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OllamaClient:
    """Client for Ollama API - LLM runs on GPU via Ollama"""

    def __init__(self, base_url="http://localhost:11434", timeout=60, max_retries=2):
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()

    def check_ollama_running(self):
        try:
            response = self.session.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except:
            return False

    def unload_model(self, model: str):
        """Unload a model from Ollama to free GPU memory"""
        try:
            url = f"{self.base_url}/api/generate"
            payload = {
                "model": model,
                "keep_alive": 0  # Set to 0 to unload immediately
            }
            response = self.session.post(url, json=payload, timeout=10)
            if response.status_code == 200:
                logger.info(f"✅ Unloaded model: {model} from GPU")
                return True
            else:
                logger.warning(
                    f"Failed to unload {model}: HTTP {response.status_code}")
                return False
        except Exception as e:
            logger.warning(f"Failed to unload {model}: {e}")
            return False

    def extract_answer_from_deepseek(self, response_text):
        """Extract final answer from DeepSeek-R1 response."""
        if not response_text:
            return ""

        think_pattern = r'</think>\s*(.*?)$'
        match = re.search(think_pattern, response_text, re.DOTALL)
        if match:
            answer = match.group(1).strip()
            if "Answer:" in answer:
                answer = answer.split("Answer:")[-1].strip()
            sentences = answer.split('.')
            if len(sentences) > 1:
                answer = sentences[0].strip() + "."
            return answer

        response_text = response_text.strip()
        if "Answer:" in response_text:
            response_text = response_text.split("Answer:")[-1].strip()
        sentences = response_text.split('.')
        if len(sentences) > 1:
            response_text = sentences[0].strip() + "."
        return response_text

    def generate(self, model: str, prompt: str, max_tokens: int = 50,
                 temperature: float = 0.0):
        """Generate using Ollama (runs on GPU)"""
        if not self.check_ollama_running():
            return "[ERROR] Ollama service not running"

        url = f"{self.base_url}/api/generate"

        actual_max_tokens = max_tokens
        if "deepseek" in model.lower():
            actual_max_tokens = max_tokens + 200

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": actual_max_tokens,
                "temperature": temperature,
            }
        }

        for attempt in range(self.max_retries):
            try:
                response = self.session.post(
                    url, json=payload, timeout=self.timeout)

                if response.status_code == 200:
                    result = response.json()
                    raw_response = result.get("response", "").strip()

                    if "deepseek" in model.lower():
                        return self.extract_answer_from_deepseek(raw_response)
                    return raw_response
                else:
                    if attempt < self.max_retries - 1:
                        time.sleep(1)
                        continue
                    return f"[ERROR] HTTP {response.status_code}"

            except requests.exceptions.Timeout:
                if attempt < self.max_retries - 1:
                    time.sleep(1)
                else:
                    return "[ERROR] Timeout"
            except Exception as e:
                if attempt < self.max_retries - 1:
                    time.sleep(1)
                else:
                    return f"[ERROR] {str(e)}"

        return "[ERROR] All retries exhausted"

    def generate_batch(self, model: str, prompts: List[str], max_tokens: int = 50):
        if not prompts:
            return []
            
        # Optimization: Use ThreadPoolExecutor to fire requests to Ollama concurrently.
        # This will perfectly overlap GPU ops if Ollama's OLLAMA_NUM_PARALLEL is > 1.
        responses = [None] * len(prompts)
        
        def execute_prompt(index, prompt):
            responses[index] = self.generate(model, prompt, max_tokens)
            
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(prompts), 4)) as executor:
            for i, prompt in enumerate(prompts):
                executor.submit(execute_prompt, i, prompt)
                
        return responses

    def check_model_available(self, model: str) -> bool:
        try:
            response = self.session.get(
                f"{self.base_url}/api/tags", timeout=10)
            if response.status_code == 200:
                models = response.json().get("models", [])
                available_models = [m["name"] for m in models]
                return model in available_models
            return False
        except:
            return False


class Generator:
    """Generator wrapper for Ollama models (GPU via Ollama)"""

    def __init__(self, model_name: str, batch_size: int = 4):
        self.model_name = model_name
        self.batch_size = batch_size
        self.client = OllamaClient()

    def get_max_tokens(self):
        try:
            from config import MODEL_SPECIFIC_SETTINGS
            if self.model_name in MODEL_SPECIFIC_SETTINGS:
                return MODEL_SPECIFIC_SETTINGS[self.model_name].get("max_tokens", 50)
        except:
            pass
        return 50

    def unload(self):
        """Unload the model from Ollama to free GPU memory"""
        return self.client.unload_model(self.model_name)

    def generate_batch(self, prompts: List[str], max_new_tokens: int = 50) -> List[str]:
        if not prompts:
            return []

        if max_new_tokens == 50:
            max_new_tokens = self.get_max_tokens()

        responses = []
        for i in range(0, len(prompts), self.batch_size):
            batch_prompts = prompts[i:i + self.batch_size]
            batch_responses = self.client.generate_batch(
                self.model_name,
                batch_prompts,
                max_tokens=max_new_tokens
            )
            responses.extend(batch_responses)

        return responses

    def generate(self, prompt: str, max_new_tokens: int = 50) -> str:
        return self.generate_batch([prompt], max_new_tokens)[0]


class EmbeddingModel:
    """BGE Embedding model - uses global singleton"""

    def __init__(self):
        from models.model_manager import ModelManager
        self.model = ModelManager.get_embedding_model()

    def encode(self, texts, normalize=True):
        if isinstance(texts, str):
            texts = [texts]
        embeddings = self.model.encode(
            texts, normalize_embeddings=normalize, show_progress_bar=False)
        return np.array(embeddings).astype('float32')


class Reranker:
    """Reranker model - uses global singleton"""

    def __init__(self):
        from models.model_manager import ModelManager
        self.model, self.tokenizer = ModelManager.get_reranker_model()

    def rerank(self, query, documents, top_k=5):
        import torch

        pairs = [[query, doc] for doc in documents]
        inputs = self.tokenizer(
            pairs, padding=True, truncation=True, return_tensors="pt", max_length=512)

        with torch.no_grad():
            outputs = self.model(**inputs)
            scores = outputs.logits.squeeze(-1).numpy()

        sorted_indices = np.argsort(scores)[::-1][:top_k]
        return [documents[i] for i in sorted_indices], scores[sorted_indices]


class NLI:
    """NLI model - uses global singleton"""

    def __init__(self, batch_size=8):
        self.batch_size = batch_size
        self.model = None
        self.tokenizer = None

        from models.model_manager import ModelManager
        self.model, self.tokenizer = ModelManager.get_nli_model()

    def _simple_nli(self, premise, hypothesis):
        """Simple keyword-based NLI fallback (lightweight)"""
        premise_words = set(premise.lower().split())
        hypothesis_words = set(hypothesis.lower().split())

        if not hypothesis_words:
            return {"contradiction": 0.0, "neutral": 0.0, "entailment": 1.0}

        overlap = len(premise_words.intersection(hypothesis_words))
        ratio = overlap / len(hypothesis_words)

        if ratio > 0.7:
            return {"contradiction": 0.0, "neutral": 0.2, "entailment": 0.8}
        elif ratio > 0.4:
            return {"contradiction": 0.1, "neutral": 0.6, "entailment": 0.3}
        elif ratio > 0.2:
            return {"contradiction": 0.3, "neutral": 0.5, "entailment": 0.2}
        else:
            return {"contradiction": 0.6, "neutral": 0.3, "entailment": 0.1}

    def predict_batch(self, premises, hypotheses):
        """Batch prediction with memory optimization and vectorized PyTorch execution"""
        if not premises or not hypotheses:
            return []

        results = []
        
        if self.model is not None and self.tokenizer is not None:
            try:
                import torch
                import torch.nn.functional as F

                # Process in proper batches instead of sequentially to massively speed up CPU evaluation
                batch_size = self.batch_size
                for i in range(0, len(premises), batch_size):
                    batch_premises = premises[i:i + batch_size]
                    batch_hypotheses = hypotheses[i:i + batch_size]

                    inputs = self.tokenizer(
                        batch_premises, batch_hypotheses,
                        return_tensors="pt",
                        truncation=True,
                        max_length=512,
                        padding=True
                    )

                    with torch.no_grad():
                        outputs = self.model(**inputs)
                        probs_batch = F.softmax(outputs.logits, dim=-1).numpy()

                    # Dynamically map labels based on model config to prevent indexing errors
                    id2label = self.model.config.id2label
                    
                    for probs in probs_batch:
                        label2prob = {id2label[j].lower(): float(probs[j]) for j in range(len(probs))}
                        results.append({
                            "contradiction": label2prob.get("contradiction", 0.0),
                            "neutral": label2prob.get("neutral", 0.0),
                            "entailment": label2prob.get("entailment", 0.0)
                        })

                    # Clear tensors iteratively
                    del inputs
                    del outputs

            except Exception as e:
                logger.warning(f"NLI batch inference failed: {e}, using fallback")
                results = [self._simple_nli(p, h) for p, h in zip(premises, hypotheses)]
        else:
            results = [self._simple_nli(p, h) for p, h in zip(premises, hypotheses)]

        return results

    def predict(self, premise, hypothesis):
        return self.predict_batch([premise], [hypothesis])[0]
