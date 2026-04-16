from techniques.claim_verification import ClaimVerificationRAG
from config import ABSTENTION_THRESHOLD, ABSTENTION_MIN_VALID_CLAIMS, BATCH_SIZE
from typing import List
import logging

logger = logging.getLogger(__name__)


class AbstentionRAG:
    def __init__(self, generator_model_name, batch_size=BATCH_SIZE):
        self.claim_verifier = ClaimVerificationRAG(
            generator_model_name, batch_size=batch_size)

    def answer_batch(self, questions: List[str]) -> List[dict]:
        results = []

        for question in questions:
            result = self.claim_verifier.answer(question)

            valid_count = len(result.get("valid_claims", []))
            invalid_count = len(result.get("invalid_claims", []))
            total_claims = valid_count + invalid_count

            if total_claims > 0:
                confidence_score = valid_count / total_claims
            else:
                confidence_score = 0

            if valid_count >= ABSTENTION_MIN_VALID_CLAIMS:
                final_answer = result["answer"]
                abstention_reason = f"Using answer with {valid_count} valid claims"
            elif confidence_score < ABSTENTION_THRESHOLD:
                final_answer = "I don't know"
                abstention_reason = f"Abstaining - confidence {confidence_score:.2f} < {ABSTENTION_THRESHOLD}"
            else:
                final_answer = result["answer"]
                abstention_reason = f"Using answer (confidence {confidence_score:.2f})"

            results.append({
                "answer": final_answer,
                "retrieved_chunks": result.get("retrieved_chunks", []),
                "claims": result.get("claims", []),
                "valid_claims": result.get("valid_claims", []),
                "invalid_claims": result.get("invalid_claims", []),
                "valid_count": valid_count,
                "invalid_count": invalid_count,
                "total_claims": total_claims,
                "confidence_score": confidence_score,
                "abstention_reason": abstention_reason,
                "technique": "abstention",
                "question": question
            })

        return results

    def answer(self, question: str) -> dict:
        return self.answer_batch([question])[0]
