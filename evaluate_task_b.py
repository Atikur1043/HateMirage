import os
import warnings
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from rouge_score import rouge_scorer

warnings.filterwarnings("ignore")

# ────────────────────────────────────────────────────────────
# Configuration — set your file paths here
# ────────────────────────────────────────────────────────────
PREDICTIONS_FILE = "task_b_val.csv"
GROUND_TRUTH_FILE = "Evaluation Phase/Val-Data-with-labels.xlsx"

# ────────────────────────────────────────────────────────────
# Load predictions
# ────────────────────────────────────────────────────────────
pred_df = pd.read_csv(PREDICTIONS_FILE)
print(f"Loaded predictions: {len(pred_df)} rows from '{PREDICTIONS_FILE}'")
print(f"  Prediction columns: {pred_df.columns.tolist()}")

# ────────────────────────────────────────────────────────────
# Load ground truth
# ────────────────────────────────────────────────────────────
gt_df = pd.read_excel(GROUND_TRUTH_FILE)
print(f"Loaded ground truth: {len(gt_df)} rows from '{GROUND_TRUTH_FILE}'")
print(f"  Ground truth columns: {gt_df.columns.tolist()}")

# Clean up column whitespace
pred_df.columns = pred_df.columns.str.strip()
gt_df.columns = gt_df.columns.str.strip()

# Identify ID columns
pred_id_col = "Index" if "Index" in pred_df.columns else ("id" if "id" in pred_df.columns else pred_df.columns[0])
gt_id_col = "Index" if "Index" in gt_df.columns else ("id" if "id" in gt_df.columns else gt_df.columns[0])

# Identify Intent & Implication columns
pred_intent_col = "Intent_Pred" if "Intent_Pred" in pred_df.columns else "Intent"
gt_intent_col = "Intent" if "Intent" in gt_df.columns else None

pred_imp_col = "Implication_Pred" if "Implication_Pred" in pred_df.columns else "Implication"
gt_imp_col = "Implication" if "Implication" in gt_df.columns else None

if not gt_intent_col or gt_intent_col not in gt_df.columns:
    print(f"\nERROR: Ground truth file does not contain an 'Intent' column!")
    exit(1)

if not gt_imp_col or gt_imp_col not in gt_df.columns:
    print(f"\nERROR: Ground truth file does not contain an 'Implication' column!")
    exit(1)

# ────────────────────────────────────────────────────────────
# ID Cleaning & Merging Fix
# ────────────────────────────────────────────────────────────

def normalize_id(series):
    """Converts floats/ints reliably to integer string representation (e.g., 1790.0 -> '1790')."""
    return pd.to_numeric(series, errors='coerce').astype('Int64').astype(str).str.strip()

# Normalize ID column formatting
pred_df[pred_id_col] = normalize_id(pred_df[pred_id_col])
gt_df[gt_id_col] = normalize_id(gt_df[gt_id_col])

# Handle duplication in predictions if present
if pred_df[pred_id_col].duplicated().any():
    num_dups = pred_df[pred_id_col].duplicated().sum()
    print(f"  [WARN] Found {num_dups} duplicate IDs in prediction file. Keeping first occurrence of each.")
    pred_df = pred_df.drop_duplicates(subset=[pred_id_col], keep='first')

# Merge predictions with ground truth
df = pd.merge(
    pred_df, 
    gt_df[[gt_id_col, gt_intent_col, gt_imp_col]], 
    left_on=pred_id_col, 
    right_on=gt_id_col, 
    how='inner'
)

if len(df) == 0:
    print(f"\nERROR: Merge failed! No matching IDs found.")
    print(f"  Prediction IDs (first 5): {pred_df[pred_id_col].head().tolist()}")
    print(f"  Ground truth IDs (first 5): {gt_df[gt_id_col].head().tolist()}")
    exit(1)

print(f"\n[OK] Successfully matched {len(df)} / {len(pred_df)} rows for evaluation.")

# Prepare evaluation text lists
preds_intent = df[pred_intent_col].fillna("").astype(str).str.strip().tolist()
refs_intent = df[gt_intent_col].fillna("").astype(str).str.strip().tolist()

preds_imp = df[pred_imp_col].fillna("").astype(str).str.strip().tolist()
refs_imp = df[gt_imp_col].fillna("").astype(str).str.strip().tolist()

# ────────────────────────────────────────────────────────────
# Load Official Models (Sentence Transformer & ROUGE Scorer)
# ────────────────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nLoading 'sentence-transformers/all-mpnet-base-v2' on device: {device}...")

model = SentenceTransformer(
    "sentence-transformers/all-mpnet-base-v2",
    device=device
)
rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

# ────────────────────────────────────────────────────────────
# Helper function to compute SBERT and ROUGE-L scores
# ────────────────────────────────────────────────────────────
def compute_generation_metrics(preds, refs):
    # SBERT Cosine Similarity
    ref_emb = model.encode(
        refs, batch_size=32, convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=False
    )
    pred_emb = model.encode(
        preds, batch_size=32, convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=False
    )
    sbert_scores = np.sum(ref_emb * pred_emb, axis=1)
    sbert_avg = float(np.mean(sbert_scores))

    # ROUGE-L F1 Score
    rouge_scores = [
        rouge.score(r, p)["rougeL"].fmeasure
        for r, p in zip(refs, preds)
    ]
    rouge_avg = float(np.mean(rouge_scores))

    return sbert_avg, rouge_avg

# ────────────────────────────────────────────────────────────
# Compute Official Task B Metrics
# ────────────────────────────────────────────────────────────
print("Computing metrics for Intent...")
intent_sbert, intent_rouge = compute_generation_metrics(preds_intent, refs_intent)
intent_overall = (intent_sbert + intent_rouge) / 2

print("Computing metrics for Implication...")
imp_sbert, imp_rouge = compute_generation_metrics(preds_imp, refs_imp)
imp_overall = (imp_sbert + imp_rouge) / 2

overall_task_b = (intent_overall + imp_overall) / 2

# ────────────────────────────────────────────────────────────
# Summary
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("OFFICIAL TASK B EVALUATION METRICS")
print("=" * 50)
print("INTENT:")
print(f"  SBERT Similarity : {intent_sbert:.4f}")
print(f"  ROUGE-L-F1       : {intent_rouge:.4f}")
print(f"  Intent Score     : {intent_overall:.4f}")
print("  " + "-" * 46)
print("IMPLICATION:")
print(f"  SBERT Similarity : {imp_sbert:.4f}")
print(f"  ROUGE-L-F1       : {imp_rouge:.4f}")
print(f"  Implication Score: {imp_overall:.4f}")
print("  " + "=" * 46)
print(f"OVERALL TASK B SCORE: {overall_task_b:.4f}")
print("=" * 50)

print("\n" + "-" * 50)
print("SAMPLE COMPARISONS (first 3)")
print("-" * 50)
for i in range(min(3, len(df))):
    idx = df[pred_id_col].iloc[i]
    print(f"\n[Index: {idx}]")
    print(f"  INTENT Pred : {preds_intent[i]}")
    print(f"  INTENT Truth: {refs_intent[i]}")
    print(f"  IMPL   Pred : {preds_imp[i]}")
    print(f"  IMPL   Truth: {refs_imp[i]}")