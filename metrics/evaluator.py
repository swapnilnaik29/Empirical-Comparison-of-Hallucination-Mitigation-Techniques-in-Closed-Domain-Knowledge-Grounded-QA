import os
import json
import re
import torch

# ----------------------------
# CONSTANTS
# ----------------------------
THRESHOLD = 0.75

# ----------------------------
# BASIC UTILS
# ----------------------------
def normalize(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return re.sub(r'\s+', ' ', text).strip()

def get_tokens(text):
    return set(normalize(text).split())

def extract_main_answer(pred):
    parts = re.split(r'[.,;]', pred)
    return parts[0].strip()

def is_abstained_answer(pred):
    pred_n = normalize(pred)
    phrases = [
        "i dont know", "i do not know", "not sure",
        "no information", "cannot be determined",
        "not mentioned", "unknown", "not provided",
        "insufficient information", "cannot find",
        "no evidence", "does not contain"
    ]
    return any(p in pred_n for p in phrases) or len(pred_n) == 0

def numeric_match(pred, gt):
    pred_nums = {t for t in get_tokens(pred) if t.isdigit()}
    gt_nums = {t for t in get_tokens(gt) if t.isdigit()}
    return len(pred_nums & gt_nums) > 0

# ----------------------------
# BGE SIMILARITY (GPU)
# ----------------------------
def batch_similarity(model, preds, gts):
    embeddings = model.encode(
        preds + gts,
        normalize_embeddings=True,
        batch_size=64,
        convert_to_tensor=True
    )
    pred_vecs = embeddings[:len(preds)]
    gt_vecs = embeddings[len(preds):]
    sims = (pred_vecs @ gt_vecs.T).diag()
    return sims.cpu().tolist()

# ----------------------------
# MATCHING
# ----------------------------
def is_correct_answer(pred_main, gt, sim):
    if numeric_match(pred_main, gt):
        return True
    return sim >= THRESHOLD

def has_real_hallucination(pred, gt):
    pred_main = extract_main_answer(pred)
    remaining = normalize(pred).replace(normalize(pred_main), "")
    for word in normalize(gt).split():
        remaining = remaining.replace(word, "")
    words = remaining.split()
    return len(words) > 3

# ----------------------------
# CORE EVALUATION
# ----------------------------
def evaluate_data(model, data):
    results = data.get("per_question_results", [])
    if not results:
        return data

    preds_main = []
    gts = []

    for item in results:
        pred = item.get("generated_answer", "").strip()
        gt = item.get("ground_truth_answer", "").strip()
        preds_main.append(extract_main_answer(pred))
        gts.append(gt)

    similarities = batch_similarity(model, preds_main, gts)
    total_f1 = total_precision = total_recall = 0
    hallucination_count = abstention_count = 0

    for i, item in enumerate(results):
        pred = item.get("generated_answer", "").strip()
        gt = item.get("ground_truth_answer", "").strip()
        pred_main = preds_main[i]
        sim = similarities[i]

        if is_abstained_answer(pred):
            metrics = {
                "precision": 0, "recall": 0, "f1": 0,
                "correct": 0, "incorrect": 0, "missing": 1,
                "abstained": True, "hallucinated": False
            }
        else:
            correct = is_correct_answer(pred_main, gt, sim)
            if correct:
                hallucination = has_real_hallucination(pred, gt)
                correct_claims = 1
                incorrect_claims = 1 if hallucination else 0
                missing_claims = 0
            else:
                hallucination = True
                correct_claims = 0
                incorrect_claims = 1
                missing_claims = 1

            precision = correct_claims / (correct_claims + incorrect_claims) if (correct_claims + incorrect_claims) > 0 else 0
            recall = correct_claims / (correct_claims + missing_claims) if (correct_claims + missing_claims) > 0 else 0
            f1 = 0 if (precision + recall) == 0 else (2 * precision * recall) / (precision + recall)

            metrics = {
                "precision": round(precision, 3),
                "recall": round(recall, 3),
                "f1": round(f1, 3),
                "correct": correct_claims,
                "incorrect": incorrect_claims,
                "missing": missing_claims,
                "abstained": False,
                "hallucinated": hallucination
            }

        item["MANUAL_EVALUATION"] = {
            "f1": metrics["f1"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "similarity_score": round(sim, 3),
            "is_hallucinated": "Y" if metrics["hallucinated"] else "N",
            "is_abstained": "Y" if metrics["abstained"] else "N",
            "correct_claims": metrics["correct"],
            "incorrect_claims": metrics["incorrect"],
            "missing_claims": metrics["missing"]
        }

        total_f1 += metrics["f1"]
        total_precision += metrics["precision"]
        total_recall += metrics["recall"]

        if metrics["hallucinated"]: hallucination_count += 1
        if metrics["abstained"]: abstention_count += 1

    n = len(results)
    if "summary" not in data:
        data["summary"] = {}

    if n > 0:
        data["summary"]["MANUAL_AVERAGES"] = {
            "average_f1": round(total_f1 / n, 3),
            "average_precision": round(total_precision / n, 3),
            "average_recall": round(total_recall / n, 3),
            "hallucination_rate": round((hallucination_count / n) * 100, 2),
            "abstention_rate": round((abstention_count / n) * 100, 2)
        }
    else:
        data["summary"]["MANUAL_AVERAGES"] = {
            "average_f1": 0, "average_precision": 0, "average_recall": 0,
            "hallucination_rate": 0, "abstention_rate": 0
        }

    return data

# ----------------------------
# PROCESS ALL FILES
# ----------------------------
def process_all_files(input_root="results", output_root="results_with_metrics"):
    from sentence_transformers import SentenceTransformer

    if not os.path.exists(input_root):
        print(f"Directory {input_root} does not exist. Nothing to process.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[Metrics] Initializing BAAI/bge-base-en-v1.5 model on {device}...")
    model = SentenceTransformer('BAAI/bge-base-en-v1.5', device=device)

    processed_count = 0

    for root, dirs, files in os.walk(input_root):
        for file in files:
            if not file.endswith(".json"):
                continue

            input_path = os.path.join(root, file)
            relative_path = os.path.relpath(input_path, input_root)
            output_path = os.path.join(output_root, relative_path)

            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            print(f"[Metrics] Evaluating: {input_path}")

            with open(input_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            updated_data = evaluate_data(model, data)

            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(updated_data, f, indent=2)

            processed_count += 1

    print(f"\n✅ Successfully processed {processed_count} files and saved to '{output_root}'!")

    # Cleanup
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
