from retrieval.retriever import Retriever
from models.ollama_client import Generator, Reranker
from config import RERANK_INITIAL_K, RERANK_FINAL_K, MAX_NEW_TOKENS, BATCH_SIZE
from typing import List


class RerankRAG:
    def __init__(self, generator_model_name, batch_size=BATCH_SIZE):
        self.retriever = Retriever()
        self.generator = Generator(generator_model_name, batch_size=batch_size)
        self.reranker = Reranker()
        self.initial_k = RERANK_INITIAL_K
        self.final_k = RERANK_FINAL_K

    def _clean_answer(self, answer: str) -> str:
        if not answer:
            return ""
            
        # ALWAYS strip <think> blocks FIRST before splitting by punctuation!
        if "<think>" in answer:
            import re
            # Remove completed think blocks AND unclosed think blocks
            answer = re.sub(r'<think>.*?(</think>|$)', '', answer, flags=re.DOTALL).strip()
            
        if "Answer:" in answer:
            answer = answer.split("Answer:")[-1].strip()
            
        sentences = answer.split('.')
        if len(sentences) > 1:
            answer = sentences[0].strip() + "."
            
        answer = answer.replace('\n', ' ').strip()
        
        if len(answer) > 150:
            answer = answer[:150] + "..."
            
        return answer

    def answer_batch(self, questions: List[str]) -> List[dict]:
        results = []
        for question in questions:
            chunks, _ = self.retriever.retrieve(question, k=self.initial_k)
            reranked_chunks, _ = self.reranker.rerank(
                question, chunks, top_k=self.final_k)
            context = "\n".join(reranked_chunks)
            prompt = f"""You are a factual QA system.

Answer using ONLY the given context.

CRITICAL RULES:
- Return ONLY the final answer in ONE SHORT SENTENCE
- Do NOT include reasoning, explanation, or any text before the answer
- Do NOT include phrases like "Answer:" or "The answer is"
- Maximum 10 words

Context:
{context}

Question:
{question}

Answer (one short sentence):"""

            answer = self.generator.generate(
                prompt, max_new_tokens=MAX_NEW_TOKENS)
            answer = self._clean_answer(answer)

            results.append({
                "answer": answer,
                "retrieved_chunks": reranked_chunks,
                "technique": "rerank",
                "question": question
            })
        return results

    def answer(self, question: str) -> dict:
        return self.answer_batch([question])[0]
