"""Validation analysis for the report: metrics, confusion matrix, failure cases and uncertainty.

Run from the package directory after all trainings:
    uv run --locked python analysis.py
It reads the saved validation predictions of each model (output/<experiment>/predictions.csv)
and the validation labels (input/val_labels.csv). The test set is not used.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

MODELS = {  # experiment folder -> name used in the report
    "wsi_only": "WSI-only",
    "rna_only": "RNA-only",
    "baseline": "Supplied baseline",
    "cross_attention_v2": "Cross-attention v2",
    "gene_dropout": "Gene dropout (final)",
}
FINAL, BASELINE = "gene_dropout", "baseline"
OUTPUT = Path("output")
SEED, N_BOOT = 42, 2000

labels = pd.read_csv("input/val_labels.csv").set_index("patient_id")["label"]
y = labels.map({"LUAD": 0, "LUSC": 1}).to_numpy()


def load(experiment):
    """Validation predictions of one model, in the same patient order as the labels."""
    frame = pd.read_csv(OUTPUT / experiment / "predictions.csv").set_index("patient_id")
    return frame.loc[labels.index, "p_lusc"].to_numpy()


def metrics(p_lusc):
    predicted = (p_lusc >= 0.5).astype(int)  # same rule as the official evaluator
    return {
        "AUROC": roc_auc_score(y, p_lusc),
        "macro-F1": f1_score(y, predicted, labels=[0, 1], average="macro", zero_division=0),
        "balanced acc.": balanced_accuracy_score(y, predicted),
        "accuracy": accuracy_score(y, predicted),
        "errors": int((predicted != y).sum()),
    }


p = {name: load(name) for name in MODELS}
wrong = {name: set(labels.index[(p[name] >= 0.5).astype(int) != y]) for name in MODELS}

print(f"=== 1. Validation metrics ({len(y)} patients) ===")
table = pd.DataFrame({MODELS[name]: metrics(p[name]) for name in MODELS}).T
table["errors"] = table["errors"].astype(int)
print(table.round(4).to_string())

print("\n=== 2. Confusion matrix of the final model (rows = true class, columns = predicted class) ===")
matrix = confusion_matrix(y, (p[FINAL] >= 0.5).astype(int), labels=[0, 1])
print(pd.DataFrame(matrix, index=["true LUAD", "true LUSC"], columns=["pred LUAD", "pred LUSC"]).to_string())

print("\n=== 3. Failure cases ===")
for name in MODELS:
    print(f"{MODELS[name]:22s} wrong on {len(wrong[name]):2d}: {sorted(wrong[name])}")
rna, wsi = wrong["rna_only"], wrong["wsi_only"]
print(f"wrong for both RNA-only and WSI-only: {len(rna & wsi)}; only RNA-only wrong: {len(rna - wsi)}; "
      f"only WSI-only wrong: {len(wsi - rna)}")
print(f"baseline errors fixed by the final model: {sorted(wrong[BASELINE] - wrong[FINAL])}")
print(f"new errors made by the final model: {sorted(wrong[FINAL] - wrong[BASELINE])}")
detail = pd.DataFrame({
    "true": labels,
    "final p_lusc": p[FINAL],
    "baseline p_lusc": p[BASELINE],
    "RNA-only p_lusc": p["rna_only"],
    "WSI-only p_lusc": p["wsi_only"],
})
print("final-model errors (p_lusc >= 0.5 means LUSC was predicted):")
print(detail.loc[sorted(wrong[FINAL])].round(3).to_string())

print("\n=== 4. Uncertainty ===")
for name in MODELS:
    uncertain = int(((p[name] > 0.2) & (p[name] < 0.8)).sum())
    print(f"{MODELS[name]:22s} uncertain patients (0.2 < p_lusc < 0.8): {uncertain}")
rng = np.random.default_rng(SEED)
final_auc, difference = [], []
for _ in range(N_BOOT):
    sample = rng.integers(0, len(y), len(y))  # resample the validation patients with replacement
    if y[sample].min() == y[sample].max():
        continue  # AUROC needs both classes
    a_final = roc_auc_score(y[sample], p[FINAL][sample])
    final_auc.append(a_final)
    difference.append(a_final - roc_auc_score(y[sample], p[BASELINE][sample]))
low, high = np.percentile(final_auc, [2.5, 97.5])
d_low, d_high = np.percentile(difference, [2.5, 97.5])
print(f"final-model AUROC, 95% bootstrap interval ({len(final_auc)} resamples): [{low:.4f}, {high:.4f}]")
print(f"AUROC difference final - baseline, 95% interval: [{d_low:.4f}, {d_high:.4f}]; "
      f"share of resamples where the final model is better: {np.mean(np.array(difference) > 0):.2f}")
      