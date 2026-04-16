import time
from tqdm import tqdm
from techniques.vanilla import VanillaRAG
from techniques.variable_k import VariableKRAG
from techniques.rerank import RerankRAG
from techniques.claim_verification import ClaimVerificationRAG
from techniques.abstention import AbstentionRAG
from config import BATCH_SIZE
from typing import List


class PipelineRunner:
    def __init__(self, generator_model_name, batch_size=BATCH_SIZE):
        self.generator_model_name = generator_model_name
        self.batch_size = batch_size
        # Note: Models are now loaded globally, we just create technique instances
        self.techniques = {
            "vanilla": VanillaRAG(generator_model_name, batch_size=batch_size),
            "variable_k": VariableKRAG(generator_model_name, batch_size=batch_size),
            "rerank": RerankRAG(generator_model_name, batch_size=batch_size),
            "claim_verification": ClaimVerificationRAG(generator_model_name, batch_size=batch_size),
            "abstention": AbstentionRAG(generator_model_name, batch_size=batch_size)
        }

    def run_technique(self, technique_name: str, dataset: str, questions: List[str], answers: List[str]):
        technique = self.techniques[technique_name]
        results = []
        latencies = []

        print(f"\n{'='*80}")
        print(
            f"🚀 Running {technique_name} on {dataset} with {self.generator_model_name}")
        print(f"{'='*80}")

        if technique_name == "variable_k":
            for i, (q, a) in enumerate(tqdm(zip(questions, answers), total=len(questions), desc=f"Processing")):
                start_time = time.time()
                result = technique.answer(q)
                for k_val, k_result in result.items():
                    k_result["question"] = q
                    k_result["ground_truth"] = a
                    k_result["latency"] = time.time() - start_time
                    results.append(k_result)
                    latencies.append(time.time() - start_time)
                    print(f"  Q{i+1} {k_val}: {k_result['answer'][:80]}...")
        else:
            if hasattr(technique, 'answer_batch'):
                start_time = time.time()
                batch_results = technique.answer_batch(questions)
                for i, (result, answer) in enumerate(zip(batch_results, answers)):
                    result["ground_truth"] = answer
                    result["latency"] = time.time() - start_time
                    results.append(result)
                    latencies.append(result["latency"])
                    print(f"  Q{i+1}: {result['answer'][:80]}...")
            else:
                for i, (q, a) in enumerate(tqdm(zip(questions, answers), total=len(questions))):
                    start_time = time.time()
                    result = technique.answer(q)
                    result["question"] = q
                    result["ground_truth"] = a
                    result["latency"] = time.time() - start_time
                    results.append(result)
                    latencies.append(time.time() - start_time)
                    print(f"  Q{i+1}: {result['answer'][:80]}...")

        return results, latencies

    def run_variable_k_separate(self, dataset: str, questions: List[str], answers: List[str]):
        technique = self.techniques["variable_k"]
        all_results = {5: [], 10: [], 20: []}
        all_latencies = {5: [], 10: [], 20: []}

        print(f"\n{'='*80}")
        print(
            f"🚀 Running variable_k on {dataset} with {self.generator_model_name}")
        print(f"{'='*80}")

        for i, (q, a) in enumerate(tqdm(zip(questions, answers), total=len(questions), desc="Processing")):
            for k in [5, 10, 20]:
                start_time = time.time()
                result = technique.answer_with_k(q, k)
                result["ground_truth"] = a
                result["latency"] = time.time() - start_time
                all_results[k].append(result)
                all_latencies[k].append(time.time() - start_time)
                print(f"  Q{i+1} k={k}: {result['answer'][:80]}...")

        return all_results, all_latencies
