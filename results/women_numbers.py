import json, itertools, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, average_precision_score
ns = {}; exec(open("/home/binus/lecturers/feri/Toxoplasma_Timothy/scripts/compare.py").read().split("a, b = load(")[0], ns); delong = ns["delong"]
R = "/home/binus/lecturers/feri/"; M = {"Mistral": "Toxoplasma_Vickel", "Llama": "Toxoplasma_Timothy", "Qwen": "Toxoplasma_Qwen"}
d = pd.read_csv(R + "Toxoplasma_Vickel/data/women_llm_text.csv"); d["pid"] = d.row_id.map(lambda r: f"P{int(r):03d}"); d = d.set_index("pid")
y = d.serostatus.to_numpy(); site = (d.source == "Jakarta").to_numpy().astype(float)
def ci(y, s):
    rng = np.random.default_rng(42); b = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2: b.append(roc_auc_score(y[i], s[i]))
    return np.percentile(b, [2.5, 97.5])
def sc(m, c):
    r = {json.loads(l)["pid"]: json.loads(l) for l in open(f"{R}{M[m]}/results/{c}_papers_women.jsonl")}
    assert all(r[p]["true_label"] == d.serostatus[p] for p in d.index)
    return np.array([r[p]["answer"]["risk_score"] / 100 for p in d.index])
print("n", len(y), "pos", y.sum(), "| site-only AUC", round(roc_auc_score(y, site), 3), ci(y, site).round(3),
      "F1w", round(f1_score(y, site.astype(int), average="weighted"), 3), "sens", (site[y==1]).mean().round(3), "spec", (1-site[y==0]).mean().round(3))
S = {}
for m in M:
    for c in ("no", "with"):
        s = S[(m, c)] = sc(m, c); p = (s >= .5).astype(int); lo, hi = ci(y, s)
        mk, jk = site == 0, site == 1
        lm, hm = ci(y[mk], s[mk]); lj, hj = ci(y[jk], s[jk])
        a1, a2, z, pv = delong(y, site, s)
        print(f"{m:8}{c:5} AUC {roc_auc_score(y,s):.3f} [{lo:.3f},{hi:.3f}] F1 {f1_score(y,p,average='weighted'):.3f} sens {p[y==1].mean():.3f} ({p[y==1].sum()}/{y.sum()}) spec {(1-p[y==0]).mean():.3f} PR {average_precision_score(y,s):.3f} "
              f"| Mks {roc_auc_score(y[mk],s[mk]):.3f} [{lm:.3f},{hm:.3f}] Jkt {roc_auc_score(y[jk],s[jk]):.3f} [{lj:.3f},{hj:.3f}] "
              f"| mean score Mks {100*s[mk].mean():.0f} Jkt {100*s[jk].mean():.0f} median {np.median(s*100):.0f} | vs site-only d={a2-a1:+.3f} p={pv:.4f}")
print("\nwith vs without papers")
for m in M:
    for name, k in (("all", np.ones(len(y), bool)), ("Mks", site == 0), ("Jkt", site == 1)):
        a1, a2, z, pv = delong(y[k], S[(m, "no")][k], S[(m, "with")][k]); print(f"{m:8}{name:4} {a1:.3f}->{a2:.3f} d={a2-a1:+.3f} z={z:.2f} p={pv:.4f}")
print("\nmodel vs model")
for c in ("no", "with"):
    for a, b in itertools.combinations(M, 2):
        a1, a2, z, pv = delong(y, S[(a, c)], S[(b, c)]); print(f"{c:5}{a}-{b}: {a1:.3f} vs {a2:.3f} d={a2-a1:+.3f} p={pv:.4f}")
# main Makassar run vs same women in the women run (did the reworded profile change the ranking?)
print("\nMakassar: main-run profile vs women-run profile (same 182 women)")
for m in M:
    for c in ("no", "with"):
        r = {json.loads(l)["pid"]: json.loads(l) for l in open(f"{R}{M[m]}/results/{c}_papers_makassar.jsonl")}
        mk = d[d.source == "Makassar"]; ok = [p for p in mk.index if r.get(f"P{int(mk.original_id[p]):03d}", {}).get("answer")]
        s0 = np.array([r[f"P{int(mk.original_id[p]):03d}"]["answer"]["risk_score"] / 100 for p in ok]); idx = [d.index.get_loc(p) for p in ok]
        a1, a2, z, pv = delong(y[idx], s0, S[(m, c)][idx]); print(f"{m:8}{c:5} n={len(ok)} {a1:.3f}->{a2:.3f} p={pv:.4f}")
