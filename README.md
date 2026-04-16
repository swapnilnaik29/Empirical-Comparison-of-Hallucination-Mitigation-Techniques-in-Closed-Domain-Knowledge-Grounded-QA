# Empirical Comparison of Hallucination Mitigation Techniques in Closed-Domain Knowledge-Grounded QA

This repository contains the codebase for Empirical Comparison of Hallucination Mitigation Techniques in Closed-Domain Knowledge-Grounded QA. The framework evaluates small local LLMs (around 3B parameters) against various retrieval-augmented generation (RAG) enhancement techniques to measure their impact on reducing hallucinated outputs.

## Pipeline Overview

This pipeline loads question-answer datasets, processes them using a suite of local language models (via Ollama on GPU), and applies multiple RAG-based hallucination mitigation techniques. Specifically, tests are performed on:
- **Datasets**: HotpotQA, SQuAD 2.0
- **Mitigation Techniques**:
  - `vanilla` (Standard RAG)
  - `variable_k` (Dynamic context window size)
  - `rerank` (Re-ranking retrieved documents using Cross-Encoders)
  - `claim_verification` (NLI-based fact checking against source context)
  - `abstention` (Allowing models to confidently declare "I don't know")
- **Models Used**:
  - Qwen 2.5 (3B)
  - DeepSeek R1 (1.5B)
  - Gemma 2 (2B)
  - Phi-3 (3.8B)
  - Llama 3.2 (3B)

## Getting Started

### 1. Requirements

The project uses Python and relies heavily on local inference frameworks.
You can install the dependencies directly via:
```bash
pip install -r requirements.txt
```

**Vector Database Download**
Before running the pipeline, you need to download the pre-computed vector database needed for Retrieval Augmented Generation:
1. Download the contents from this Google Drive link: [Vector DB Storage](https://drive.google.com/drive/folders/1XYIzAQhCgzZAu2Rc68nktmlkn0Lx9zcF?usp=sharing)
2. Create a folder named `vector_db` in the root of the cloned project repository.
3. Place all downloaded files inside this `vector_db` folder.

Make sure you have [Ollama](https://ollama.com/) installed and running locally (`ollama serve`).
Pull the required LLMs beforehand:
```bash
ollama pull qwen2.5:3b
ollama pull deepseek-r1:1.5b
ollama pull gemma2:2b
ollama pull phi3:3.8b
ollama pull llama3.2:3b
```

### 2. Running the Pipeline

To execute all models against all datasets and techniques, simply run the driver script:

```bash
python run_all.py
```
*Note: The script dynamically handles memory. It runs the LLM generation on your GPU using Ollama, while keeping smaller operations (Vector DB embeddings, reranking models, NLI models) mostly on the CPU to prevent out-of-memory errors on setups with limited VRAM (e.g., 16/8GB).*

### 3. Results and Metrics Evaluation

Upon completion, output files containing generated answers, contexts, confidence scores, and latencies will be written directly to the `results/` folder under their corresponding technique names (e.g., `results/vanilla/hotpotqa_qwen2.5_3b.json`). 

**Automated Metrics Calculation:**
The pipeline automatically runs the evaluation logic (Precision, Recall, F1, Abstention rates) at the very end of the inference process. The final evaluated JSON files are saved structurally parallel in the `results_with_metrics/` directory.

**Research Paper Results:**
The actual inference and evaluated files generated during the study and used for writing the research paper are preserved permanently in the `Research_Paper_Results/` folder. It shares the exact same format containing both the raw `results` folder and the evaluated `results_with_metrics` folder.

## Directory Structure
- `config.py`: Core hyperparameters, target dataset paths, and model settings.
- `data/`: Dataset queries and prompts.
- `metrics/`: Automated metrics evaluator script utilizing BGE models for similarity matching.
- `models/`: HuggingFace/Faiss configuration (`model_manager.py`) and Ollama interface (`ollama_client.py`).
- `pipeline/`: Core orchestration components uniting RAG functionality (`runner.py`).
- `Research_Paper_Results/`: Frozen data used for the paper submission (contains both `results` and `results_with_metrics`).
- `results/`: Standard JSON output of inference, mapped to each technique.
- `results_with_metrics/`: Copied inference files containing added automated metric calculations. (Generated automatically at run-time).
- `techniques/`: Individual source files for all hallucination mitigation techniques.
- `vector_db/`: Compressed embeddings indexing.
