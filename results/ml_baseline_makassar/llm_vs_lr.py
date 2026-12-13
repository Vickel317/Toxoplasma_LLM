"""Paired comparison: LLM risk score vs out-of-fold logistic regression, same Makassar women."""
import json, sys
import numpy as np, pandas as pd
from sklearn.metrics import brier_score_loss
src = open("scripts/compare.py").read().split("a, b = load(")[0]
ns = {}; exec(src, ns); delong = ns["delong"]
llm_path, ml_csv, map_csv = sys.argv[1:4]
ids = pd.read_csv(map_csv); ids["pid"] = ids.row_id.map(lambda r: f"P{int(r):03d}")
ml = pd.read_csv(ml_csv).merge(ids, on="id")
rows = {}
for l in open(llm_path):
    r = json.loads(l)
    if r["answer"]: rows[r["pid"]] = (r["true_label"], r["answer"]["risk_score"] / 100)
ml = ml[ml.pid.isin(rows)]
y = np.array([rows[p][0] for p in ml.pid]); llm = np.array([rows[p][1] for p in ml.pid])
for col in ["lr_all", "lr_exposures"]:
    a1, a2, z, p = delong(y, ml[col].to_numpy(), llm)
    print(f"{col:13} LR AUC {a1:.3f}  LLM AUC {a2:.3f}  diff {a2-a1:+.3f}  DeLong p={p:.4f}")
print(f"Brier  LLM {brier_score_loss(y, llm):.3f}   LR(all) {brier_score_loss(y, ml.lr_all):.3f}   constant {y.mean()*(1-y.mean()):.3f}")
