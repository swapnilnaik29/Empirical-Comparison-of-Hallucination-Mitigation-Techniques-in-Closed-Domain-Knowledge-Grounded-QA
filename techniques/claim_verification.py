from retrieval.retriever import Retriever
from models.ollama_client import Generator, NLI
from verification.claim_extractor import ClaimExtractor
from config import CLAIM_K, ENTAILMENT_THRESHOLD, CONTRADICTION_THRESHOLD, MAX_NEW_TOKENS, BATCH_SIZE
from typing import List
import logging

logger = logging.getLogger(__name__)


class ClaimVerificationRAG:
    def __init__(self, generator_model_name, batch_size=BATCH_SIZE):
        self.retriever = Retriever()
        self.generator = Generator(generator_model_name, batch_size=batch_size)
        self.nli = NLI(batch_size=8)
        self.claim_extractor = ClaimExtractor()
        self.k = CLAIM_K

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

    def _claim_appears_in_chunks(self, claim: str, chunks: List[str]) -> bool:
        claim_lower = claim.lower()
        for chunk in chunks:
            if claim_lower in chunk.lower():
                return True
        return False

    def _get_evidence_for_claim(self, claim: str, chunks: List[str]) -> str:
        claim_lower = claim.lower()
        for chunk in chunks:
            if claim_lower in chunk.lower():
                return chunk[:300]
        return "No evidence found"

    def answer_batch(self, questions: List[str]) -> List[dict]:
        results = []

        for question in questions:
            initial_chunks, _ = self.retriever.retrieve(question, k=self.k)
            context = "\n".join(initial_chunks)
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

            initial_answer = self.generator.generate(
                prompt, max_new_tokens=MAX_NEW_TOKENS)
            initial_answer = self._clean_answer(initial_answer)

            claims = self.claim_extractor.extract_with_positions(
                initial_answer)
            if not claims and initial_answer:
                claims = [{"text": initial_answer, "position": 0}]

            if not claims:
                results.append({
                    "answer": initial_answer,
                    "retrieved_chunks": initial_chunks,
                    "claims": [],
                    "valid_claims": [],
                    "invalid_claims": [],
                    "technique": "claim_verification",
                    "question": question
                })
                continue

            claims_details = []
            valid_claims = []
            invalid_claims = []

            premises = []
            hypotheses = []
            claim_chunks_list = []

            for claim in claims:
                claim_text = claim["text"]
                claim_chunks, _ = self.retriever.retrieve(claim_text, k=self.k)
                premises.append("\n".join(claim_chunks))
                
                # NLI models fail on single-word claims because they lack grammatical structure.
                # Wrap it into a full declarative sentence relating back to the question.
                hypothesis = f"The answer to the question '{question}' is '{claim_text}'."
                hypotheses.append(hypothesis)
                
                claim_chunks_list.append(claim_chunks)

            nli_results = self.nli.predict_batch(premises, hypotheses)

            for claim_info, nli_result, claim_chunks in zip(claims, nli_results, claim_chunks_list):
                claim_text = claim_info["text"]
                entailment = nli_result["entailment"]
                contradiction = nli_result["contradiction"]
                neutral = nli_result["neutral"]
                appears = self._claim_appears_in_chunks(
                    claim_text, claim_chunks)
                evidence = self._get_evidence_for_claim(
                    claim_text, claim_chunks)

                is_valid = (entailment > ENTAILMENT_THRESHOLD and contradiction <
                            CONTRADICTION_THRESHOLD) or appears

                claim_detail = {
                    "claim_text": claim_text,
                    "position": claim_info["position"],
                    "verification": {
                        "is_valid": is_valid,
                        "entailment_score": round(entailment, 3),
                        "contradiction_score": round(contradiction, 3),
                        "neutral_score": round(neutral, 3),
                        "appears_in_retrieved_chunks": appears
                    },
                    "evidence_chunks": [c[:200] + "..." for c in claim_chunks[:2]],
                    "best_evidence": evidence
                }

                claims_details.append(claim_detail)

                if is_valid:
                    valid_claims.append(claim_text)
                else:
                    invalid_claims.append(claim_text)

            if valid_claims:
                final_answer = " ".join(valid_claims)
            else:
                final_answer = initial_answer

            final_answer = self._clean_answer(final_answer)

            results.append({
                "answer": final_answer,
                "retrieved_chunks": initial_chunks,
                "claims": claims_details,
                "valid_claims": valid_claims,
                "invalid_claims": invalid_claims,
                "valid_count": len(valid_claims),
                "invalid_count": len(invalid_claims),
                "original_answer": initial_answer,
                "technique": "claim_verification",
                "question": question
            })

        return results

    def answer(self, question: str) -> dict:
        return self.answer_batch([question])[0]
