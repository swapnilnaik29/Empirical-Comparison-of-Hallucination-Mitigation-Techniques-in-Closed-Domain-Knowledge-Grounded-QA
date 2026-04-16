#!/usr/bin/env python
import os
import sys
import json
import time
import torch
import gc
import psutil
import requests
from pipeline.runner import PipelineRunner
from config import GENERATOR_MODELS, DATASET_PROMPTS, RESULTS_DIR, BATCH_SIZE, VARIABLE_K_VALUES


def get_memory_usage():
    """Get current memory usage"""
    process = psutil.Process(os.getpid())
    memory_mb = process.memory_info().rss / 1024 / 1024
    return memory_mb


def print_memory_usage(stage=""):
    """Print current memory usage"""
    mem_mb = get_memory_usage()
    print(f"💾 CPU Memory ({stage}): {mem_mb:.1f} MB")
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(
            f"💾 GPU Memory ({stage}): {allocated:.2f} GB allocated, {reserved:.2f} GB reserved")


def load_dataset(dataset_name):
    filepath = DATASET_PROMPTS[dataset_name]
    with open(filepath, 'r') as f:
        data = json.load(f)
    questions = [item["question"] for item in data]
    answers = [item["answer"] for item in data]
    return questions, answers


def save_detailed_results(results, technique_name, dataset_name, model_name, avg_latency, k_value=None):
    if technique_name == "variable_k" and k_value is not None:
        technique_dir = os.path.join(
            RESULTS_DIR, technique_name, f"k_{k_value}")
    else:
        technique_dir = os.path.join(RESULTS_DIR, technique_name)

    os.makedirs(technique_dir, exist_ok=True)
    filename = f"{dataset_name}_{model_name.replace(':', '_').replace('/', '_')}.json"
    filepath = os.path.join(technique_dir, filename)

    per_question_details = []

    for result in results:
        question_detail = {
            "question_id": len(per_question_details) + 1,
            "question": result.get("question", ""),
            "generated_answer": result.get("answer", ""),
            "ground_truth_answer": result.get("ground_truth", ""),
            "retrieved_chunks": result.get("retrieved_chunks", [])[:5],
            "total_chunks_retrieved": len(result.get("retrieved_chunks", [])),
            "latency_seconds": result.get("latency", 0),
            "MANUAL_EVALUATION": {
                "f1": "_____",
                "precision": "_____",
                "recall": "_____",
                "is_hallucinated": "_____ (Y/N)",
                "is_abstained": "_____ (Y/N)",
                "correct_claims": "_____",
                "incorrect_claims": "_____",
                "missing_claims": "_____"
            }
        }

        if "claims" in result:
            question_detail["claims"] = result["claims"]
        if "valid_claims" in result:
            question_detail["valid_claims"] = result["valid_claims"]
        if "invalid_claims" in result:
            question_detail["invalid_claims"] = result["invalid_claims"]
        if "valid_count" in result:
            question_detail["valid_count"] = result["valid_count"]
        if "invalid_count" in result:
            question_detail["invalid_count"] = result["invalid_count"]
        if "total_claims" in result:
            question_detail["total_claims"] = result["total_claims"]
        if "confidence_score" in result:
            question_detail["confidence_score"] = result["confidence_score"]
        if "k_value" in result:
            question_detail["k_value"] = result["k_value"]

        per_question_details.append(question_detail)

    total_chunks = sum(len(r.get("retrieved_chunks", [])) for r in results)
    avg_chunks = total_chunks / len(results) if results else 0

    output = {
        "technique": technique_name,
        "dataset": dataset_name,
        "model": model_name,
        "batch_size": BATCH_SIZE,
        "k_value": k_value if k_value else None,
        "summary": {
            "total_questions": len(results),
            "average_latency_seconds": avg_latency,
            "total_time_seconds": sum(r.get("latency", 0) for r in results),
            "total_chunks_retrieved": total_chunks,
            "average_chunks_per_question": avg_chunks,
            "manual_evaluation_required": True,
            "MANUAL_AVERAGES": {
                "average_f1": "_____",
                "average_precision": "_____",
                "average_recall": "_____",
                "hallucination_rate": "_____ (%)",
                "abstention_rate": "_____ (%)"
            }
        },
        "per_question_results": per_question_details
    }

    with open(filepath, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\n✅ Saved to {filepath}")


def clear_all_memory():
    """Clear both CPU and GPU memory"""
    # Python garbage collection
    gc.collect()

    # Clear CUDA cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    # Force memory release
    import ctypes
    ctypes.CDLL("libc.so.6").malloc_trim(
        0) if sys.platform != 'win32' else None

    print_memory_usage("After clearing")


def check_ollama():
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get("models", [])
            print(f"✅ Ollama running. Found {len(models)} models")
            return [m["name"] for m in models]
        return []
    except:
        print("❌ Ollama not running. Start with: ollama serve")
        return []


def main():
    print("="*100)
    print("🚀 RAG System Evaluation (LLM on GPU, everything else on CPU)")
    print("="*100)

    print_memory_usage("Start")

    # Check Ollama
    available_models = check_ollama()
    if not available_models:
        return

    # Find working models
    working_models = []
    for model in GENERATOR_MODELS:
        if model in available_models:
            print(f"✅ {model} available")
            working_models.append(model)
        else:
            print(f"⚠️ {model} not available. Pull with: ollama pull {model}")

    if not working_models:
        print("❌ No working models")
        return

    print(f"\nWorking models: {working_models}")

    # ============================================================
    # Initialize all HuggingFace models ONCE before processing
    # ============================================================
    print("\n" + "="*100)
    print("🔧 INITIALIZING HUGGINGFACE MODELS (This happens only once)")
    print("="*100)

    from models.model_manager import ModelManager
    ModelManager.initialize()

    print_memory_usage("After model initialization")

    print("\n✅ All HuggingFace models loaded and ready!")
    print("="*100)

    # Process datasets
    for dataset_name in DATASET_PROMPTS.keys():
        print(f"\n{'='*100}")
        print(f"📁 Dataset: {dataset_name}")
        print(f"{'='*100}")

        questions, ground_truths = load_dataset(dataset_name)
        print(f"✅ Loaded {len(questions)} questions")

        for model_name in working_models:
            print(f"\n{'#'*100}")
            print(f"🔹 MODEL: {model_name}")
            print(f"{'#'*100}")

            print_memory_usage(f"Before {model_name}")

            generator = None

            try:
                # Create generator for this model
                from models.ollama_client import Generator
                generator = Generator(model_name, batch_size=BATCH_SIZE)

                # Create runner
                runner = PipelineRunner(model_name, batch_size=BATCH_SIZE)

                for technique_name in ["vanilla", "variable_k", "rerank", "claim_verification", "abstention"]:
                    print(f"\n{'='*60}")
                    print(f"🔧 Technique: {technique_name.upper()}")
                    print(f"{'='*60}")

                    try:
                        if technique_name == "variable_k":
                            all_k_results, all_k_latencies = runner.run_variable_k_separate(
                                dataset_name, questions, ground_truths
                            )
                            for k in VARIABLE_K_VALUES:
                                results = all_k_results[k]
                                latencies = all_k_latencies[k]
                                avg_latency = sum(
                                    latencies) / len(latencies) if latencies else 0
                                save_detailed_results(
                                    results, "variable_k", dataset_name, model_name, avg_latency, k_value=k)
                        else:
                            start_time = time.time()
                            results, latencies = runner.run_technique(
                                technique_name, dataset_name, questions, ground_truths
                            )
                            total_time = time.time() - start_time
                            avg_latency = sum(latencies) / \
                                len(latencies) if latencies else 0
                            save_detailed_results(
                                results, technique_name, dataset_name, model_name, avg_latency)
                            print(
                                f"⏱️ Total: {total_time:.2f}s, Avg: {avg_latency:.2f}s")

                        # Clear memory after each technique
                        clear_all_memory()

                    except Exception as e:
                        print(f"❌ Error in {technique_name}: {e}")
                        import traceback
                        traceback.print_exc()
                        continue

                # IMPORTANT: Unload model from Ollama to free GPU memory
                print(f"\n🔄 Unloading {model_name} from GPU memory...")
                if generator:
                    generator.unload()

                # Wait for Ollama to release memory
                time.sleep(2)
                clear_all_memory()

            except Exception as e:
                print(f"❌ Failed to process model {model_name}: {e}")
                import traceback
                traceback.print_exc()

                # Try to unload even if there was an error
                try:
                    if generator:
                        generator.unload()
                except:
                    pass
                clear_all_memory()
                continue

            print_memory_usage(f"After {model_name}")
            print(f"\n✅ Completed {model_name}")

    # Clear models at the end
    print("\n" + "="*100)
    print("🧹 Cleaning up...")
    from models.model_manager import ModelManager
    ModelManager.clear_models()
    clear_all_memory()

    print_memory_usage("Final")

    # Run Automated Metrics Calculation
    print("\n" + "="*100)
    print("📊 CALCULATING EVALUATION METRICS")
    print("="*100)
    try:
        from metrics.evaluator import process_all_files
        process_all_files(input_root="results", output_root="results_with_metrics")
    except Exception as e:
        print(f"❌ Failed to calculate metrics: {e}")

    print("\n" + "="*100)
    print("🎉 Pipeline Run Complete!")
    print("="*100)


if __name__ == "__main__":
    # Install psutil if not available
    try:
        import psutil
    except ImportError:
        import subprocess
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "psutil"])
        import psutil

    main()
