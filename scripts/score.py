"""Step 4: score Mistral's answers against the real blood test results.

Run from ~/Toxoplasma_Vickel with the venv active:
    python scripts/score.py results/no_papers_186.jsonl
(later, the same command works for the with-papers results file)

Label rule: risk_score >= 50 -> "higher risk" (predicted positive).
"""
import json, sys
import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, average_precision_score,
                             confusion_matrix)

path = sys.argv[1] if len(sys.argv) > 1 else "results/no_papers_186.jsonl"
rows = [json.loads(l) for l in open(path, encoding="utf-8")]
ok = [r for r in rows if r["answer"] is not None and r["true_label"] is not None]
failed = [r["pid"] for r in rows if r["answer"] is None]

y = np.array([r["true_label"] for r in ok])
score = np.array([r["answer"]["risk_score"] for r in ok]) / 100
pred = (score >= 0.5).astype(int)

tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
print(f"File: {path}")
print(f"People scored: {len(ok)}   unreadable answers: {len(failed)} {failed if failed else ''}")
print(f"Positive people scored: {y.sum()}   negative people scored: {(1 - y).sum()}\n")

print(f"Accuracy           {accuracy_score(y, pred):.3f}")
print(f"Weighted F1        {f1_score(y, pred, average='weighted'):.3f}   (the predecessor paper's main metric)")
print(f"Sensitivity        {tp / (tp + fn):.3f}   (positives correctly flagged)")
print(f"Specificity        {tn / (tn + fp):.3f}   (negatives correctly cleared)")

# ROC-AUC / PR-AUC need at least two different scores and both classes
if len(set(y)) == 2:
    auc = roc_auc_score(y, score)
    pr = average_precision_score(y, score)
    rng = np.random.default_rng(42)
    boots = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            boots.append(roc_auc_score(y[i], score[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"ROC-AUC            {auc:.3f}   (95% CI {lo:.3f}-{hi:.3f}; 0.5 = coin flip)")
    print(f"PR-AUC             {pr:.3f}   (baseline = {y.mean():.3f})")

print(f"\nConfusion matrix:  TP={tp}  FN={fn}  FP={fp}  TN={tn}")
print("Score spread:", np.percentile(score * 100, [0, 25, 50, 75, 100]).round().astype(int).tolist(),
      "(min, 25%, median, 75%, max)")
