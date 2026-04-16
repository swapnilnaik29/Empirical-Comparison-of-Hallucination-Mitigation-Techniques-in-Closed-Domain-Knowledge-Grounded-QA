from models.ollama_client import NLI
from retrieval.retriever import Retriever
from config import CLAIM_K, ENTAILMENT_THRESHOLD, CONTRADICTION_THRESHOLD


class Verifier:
    def __init__(self):
        self.nli = NLI()
        self.retriever = Retriever()

    def verify_claim(self, claim: str, context: str) -> dict:
        """Verify a single claim against context"""
        nli_result = self.nli.predict(context, claim)
        entailment_score = nli_result["entailment"]
        contradiction_score = nli_result["contradiction"]

        is_verified = (entailment_score > ENTAILMENT_THRESHOLD and
                       contradiction_score < CONTRADICTION_THRESHOLD)

        return {
            "verified": is_verified,
            "entailment": entailment_score,
            "contradiction": contradiction_score,
            "neutral": nli_result["neutral"]
        }

    def verify_with_retrieval(self, claim: str, question: str) -> dict:
        """Verify claim with retrieved context"""
        chunks, _ = self.retriever.retrieve(claim, k=CLAIM_K)
        context = "\n".join(chunks)
        return self.verify_claim(claim, context)
