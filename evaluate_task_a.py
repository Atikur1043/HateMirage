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
PREDICTIONS_FILE = "task_a_val.csv"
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

# Identify Target columns
pred_target_col = "Target_Pred" if "Target_Pred" in pred_df.columns else ("target" if "target" in pred_df.columns else "Target")
gt_target_col = "Target" if "Target" in gt_df.columns else ("target" if "target" in gt_df.columns else None)

if gt_target_col is None or gt_target_col not in gt_df.columns:
    print(f"\nERROR: Ground truth file does not contain a 'Target' column!")
    print(f"  Available columns: {gt_df.columns.tolist()}")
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

# Handle 906 vs 453 row duplication in predictions
if pred_df[pred_id_col].duplicated().any():
    num_dups = pred_df[pred_id_col].duplicated().sum()
    print(f"  [WARN] Found {num_dups} duplicate IDs in prediction file. Keeping first occurrence of each.")
    pred_df = pred_df.drop_duplicates(subset=[pred_id_col], keep='first')

# Merge predictions with ground truth
df = pd.merge(pred_df, gt_df[[gt_id_col, gt_target_col]], left_on=pred_id_col, right_on=gt_id_col, how='inner')

if len(df) == 0:
    print(f"\nERROR: Merge failed! No matching IDs found.")
    print(f"  Prediction IDs (first 5): {pred_df[pred_id_col].head().tolist()}")
    print(f"  Ground truth IDs (first 5): {gt_df[gt_id_col].head().tolist()}")
    exit(1)

print(f"\n[OK] Successfully matched {len(df)} / {len(pred_df)} rows for evaluation.")

if len(df) < len(pred_df):
    missing = set(pred_df[pred_id_col]) - set(gt_df[gt_id_col])
    print(f"  [WARN] {len(missing)} prediction IDs had no matching ground truth.")

# Prepare target strings
preds = df[pred_target_col].fillna("").astype(str).str.strip().tolist()
refs = df[gt_target_col].fillna("").astype(str).str.strip().tolist()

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
# Compute Official Task A Metrics
# ────────────────────────────────────────────────────────────
print("Encoding sentences for SBERT similarity...")
ref_emb = model.encode(
    refs, batch_size=32, convert_to_numpy=True,
    normalize_embeddings=True, show_progress_bar=False
)
pred_emb = model.encode(
    preds, batch_size=32, convert_to_numpy=True,
    normalize_embeddings=True, show_progress_bar=False
)

sbert_scores = np.sum(ref_emb * pred_emb, axis=1)
sbert_a = float(np.mean(sbert_scores))

print("Computing ROUGE-L F1 scores...")
rouge_scores = [
    rouge.score(r, p)["rougeL"].fmeasure
    for r, p in zip(refs, preds)
]
rouge_l_a = float(np.mean(rouge_scores))

overall_a = (sbert_a + rouge_l_a) / 2

# ────────────────────────────────────────────────────────────
# Summary
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 45)
print("OFFICIAL TASK A EVALUATION METRICS")
print("=" * 45)
print(f"  Task A (SBERT Similarity) : {sbert_a:.4f}")
print(f"  Task A (ROUGE-L-F1)       : {rouge_l_a:.4f}")
print("  " + "-" * 41)
print(f"  OVERALL TASK A SCORE       : {overall_a:.4f}")
print("=" * 45)

print("\n" + "-" * 45)
print("SAMPLE COMPARISONS (first 5)")
print("-" * 45)
for i in range(min(5, len(df))):
    print(f"  [{df[pred_id_col].iloc[i]}] Pred: '{preds[i]}' | Truth: '{refs[i]}'")