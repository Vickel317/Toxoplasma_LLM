"""Compare two runs on the SAME people (e.g. no papers vs with papers) with the DeLong test.

Run from ~/Toxoplasma_Vickel:
    python scripts/compare.py results/no_papers_makassar.jsonl results/with_papers_makassar.jsonl
    python scripts/compare.py results/no_papers_186.jsonl results/with_papers_186.jsonl

Only people readable in BOTH files are used, so the comparison is paired and fair.
"""
import json, sys
import numpy as np
from scipy.stats import norm
from sklearn.metrics import f1_score, roc_auc_score


def load(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("answer") and r.get("true_label") is not None:
            out[r["pid"]] = (r["true_label"], r["answer"]["risk_score"] / 100)
    return out


def midrank(x):
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong(y, s1, s2):
    """Paired DeLong test for two correlated ROC-AUCs (DeLong et al., 1988)."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    aucs, v01, v10 = [], [], []
    for s in (s1, s2):
        x, yy = s[pos], s[neg]
        tx, ty, tz = midrank(x), midrank(yy), midrank(np.concatenate([x, yy]))
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(auc)
        v01.append((tz[:m] - tx) / n)          # one value per positive person
        v10.append(1 - (tz[m:] - ty) / m)      # one value per negative person
    s01, s10 = np.cov(np.vstack(v01)), np.cov(np.vstack(v10))
    var = (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / m + (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / n
    z = (aucs[1] - aucs[0]) / np.sqrt(var) if var > 0 else 0.0
    return aucs[0], aucs[1], z, 2 * (1 - norm.cdf(abs(z)))


a, b = load(sys.argv[1]), load(sys.argv[2])
pids = sorted(set(a) & set(b))
y = np.array([a[p][0] for p in pids])
s1 = np.array([a[p][1] for p in pids])
s2 = np.array([b[p][1] for p in pids])
auc1, auc2, z, p = delong(y, s1, s2)
f1a = f1_score(y, (s1 >= 0.5).astype(int), average="weighted")
f1b = f1_score(y, (s2 >= 0.5).astype(int), average="weighted")

print(f"A: {sys.argv[1]}\nB: {sys.argv[2]}")
print(f"People in both: {len(pids)}  (positive {int(y.sum())}, negative {int((1 - y).sum())})\n")
print(f"ROC-AUC    A {auc1:.3f}   B {auc2:.3f}   difference {auc2 - auc1:+.3f}")
print(f"DeLong     z = {z:.2f}, p = {p:.4f}  ->  {'significant' if p < 0.05 else 'NOT significant'} at 0.05")
print(f"Weighted F1  A {f1a:.3f}   B {f1b:.3f}")
moved = np.mean(np.abs(s1 - s2) >= 0.2)
print(f"People whose score changed by 20+ points: {moved:.0%}")
