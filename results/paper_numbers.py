"""All numbers for the IEEE draft (read-only on results)."""
import json, itertools
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, average_precision_score, brier_score_loss
ns = {}; exec(open("/home/binus/lecturers/feri/Toxoplasma_Timothy/scripts/compare.py").read().split("a, b = load(")[0], ns)
delong = ns["delong"]
R = "/home/binus/lecturers/feri/"
M = {"Mistral": R+"Toxoplasma_Vickel/results/", "Llama": R+"Toxoplasma_Timothy/results/", "Qwen": R+"Toxoplasma_Qwen/results/"}
SP = "/tmp/claude-1007/-home-binus-lecturers-feri-Toxoplasma-Timothy/b3c2aaff-cb9f-46ca-a4b4-856f90210fa2/scratchpad/"

def load(path, key="risk_score"):
    out = {}
    for l in open(path):
        r = json.loads(l)
        if r.get("answer") and r.get("true_label") is not None:
            a = r["answer"]
            out[r["pid"]] = (r["true_label"], (a["p_yes"] if key == "p_yes" else a["risk_score"] / 100))
    return out

def ci(y, s):
    rng = np.random.default_rng(42); b = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2: b.append(roc_auc_score(y[i], s[i]))
    return np.percentile(b, [2.5, 97.5])

def metrics(d):
    y = np.array([v[0] for v in d.values()]); s = np.array([v[1] for v in d.values()]); p = (s >= .5).astype(int)
    lo, hi = ci(y, s)
    tp = ((p==1)&(y==1)).sum(); fn = ((p==0)&(y==1)).sum(); tn = ((p==0)&(y==0)).sum(); fp = ((p==1)&(y==0)).sum()
    return dict(n=len(y), auc=roc_auc_score(y, s), lo=lo, hi=hi, f1=f1_score(y, p, average="weighted"),
                acc=accuracy_score(y, p), sens=tp/(tp+fn), tp=tp, P=tp+fn, spec=tn/(tn+fp), tn=tn, N=tn+fp,
                pr=average_precision_score(y, s), prev=y.mean(), med=np.median(s*100), brier=brier_score_loss(y, s))

def paired(a, b):
    pids = sorted(set(a) & set(b)); y = np.array([a[p][0] for p in pids])
    a1, a2, z, pv = delong(y, np.array([a[p][1] for p in pids]), np.array([b[p][1] for p in pids]))
    return len(pids), a1, a2, a2 - a1, z, pv

RUN = {("Jakarta","no"): "no_papers_186", ("Jakarta","with"): "with_papers_186",
       ("Makassar","no"): "no_papers_makassar", ("Makassar","with"): "with_papers_makassar"}
rows = []
print("== A. greedy + t03 mean screening metrics")
for (site, c), f in RUN.items():
    for m, d in M.items():
        g = metrics(load(d + f + ".jsonl")); t = metrics(load(d + f + "_t03_mean.jsonl"))
        seeds = [roc_auc_score(*zip(*load(d + f + f"_t03_s{k}.jsonl").values())) for k in (1,2,3)]
        # run-to-run: same label in all three seeds, mean per-person SD of score
        S = [load(d + f + f"_t03_s{k}.jsonl") for k in (1,2,3)]
        common = set(S[0]) & set(S[1]) & set(S[2])
        arr = np.array([[S[k][p][1]*100 for k in range(3)] for p in common])
        same = np.mean([len(set((r >= 50).astype(int))) == 1 for r in arr])
        rows.append(dict(site=site, cond=c, model=m, **{k: round(float(v),3) for k, v in g.items()},
                         t03=round(t["auc"],3), t03_lo=round(t["lo"],3), t03_hi=round(t["hi"],3), t03_n=t["n"],
                         seed_aucs="/".join(f"{x:.3f}" for x in seeds), same_label=round(same,3), sd=round(arr.std(1, ddof=1).mean(),1)))
df = pd.DataFrame(rows); pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
print(df.to_string(index=False))

print("\n== B. with vs without papers (paired DeLong)")
for site in ("Jakarta", "Makassar"):
    for m, d in M.items():
        for suf in ("", "_t03_mean"):
            n, a1, a2, dd, z, p = paired(load(d+RUN[(site,"no")]+suf+".jsonl"), load(d+RUN[(site,"with")]+suf+".jsonl"))
            print(f"{site:9}{m:8}{suf or 'greedy':10} n={n} {a1:.3f}->{a2:.3f} d={dd:+.3f} z={z:.2f} p={p:.4f}")

print("\n== C. model vs model (paired DeLong)")
for (site, c), f in RUN.items():
    for suf in ("", "_t03_mean"):
        for a, b in itertools.combinations(M, 2):
            n, a1, a2, dd, z, p = paired(load(M[a]+f+suf+".jsonl"), load(M[b]+f+suf+".jsonl"))
            print(f"{site:9}{c:5}{suf or 'greedy':10}{a}-{b}: n={n} {a1:.3f} vs {a2:.3f} d={dd:+.3f} p={p:.4f}")

print("\n== D. yes/no zero-shot, LoRA, QLoRA (Makassar, score = p(yes))")
for m, d in M.items():
    base = load(d+"yesno_zeroshot_makassar.jsonl", "p_yes")
    for tag in ("yesno_zeroshot", "lora", "qlora"):
        x = load(d+f"{tag}_makassar.jsonl", "p_yes"); g = metrics(x)
        extra = ""
        if tag != "yesno_zeroshot":
            n, a1, a2, dd, z, p = paired(base, x); extra = f" vs zero-shot d={dd:+.3f} p={p:.4f}"
        print(f"{m:8}{tag:15} n={g['n']} AUC {g['auc']:.3f} [{g['lo']:.3f},{g['hi']:.3f}] F1 {g['f1']:.3f} sens {g['sens']:.3f} spec {g['spec']:.3f} PR {g['pr']:.3f} brier {g['brier']:.3f}{extra}")
    # yes/no zero-shot vs the 0-100 risk score prompt
    n, a1, a2, dd, z, p = paired(load(d+"no_papers_makassar.jsonl"), base)
    print(f"{m:8}risk-score prompt -> yes/no: n={n} {a1:.3f}->{a2:.3f} p={p:.4f}")

print("\n== E. vs logistic regression (out-of-fold, Makassar)")
ids = pd.read_csv(SP+"row_id_to_woman_id.csv"); ids["pid"] = ids.row_id.map(lambda r: f"P{int(r):03d}")
ml = pd.read_csv(SP+"ml_predictions.csv").merge(ids, on="id")
for col in ("lr_all", "lr_exposures"):
    lr = {r.pid: (None, getattr(r, col)) for r in ml.itertuples()}
    for m, d in M.items():
        for f, key in (("no_papers_makassar", "risk_score"), ("no_papers_makassar_t03_mean", "risk_score"), ("with_papers_makassar", "risk_score"),
                       ("yesno_zeroshot_makassar", "p_yes"), ("lora_makassar", "p_yes"), ("qlora_makassar", "p_yes")):
            x = load(d+f+".jsonl", key); lrx = {p: (x[p][0], lr[p][1]) for p in x if p in lr}
            n, a1, a2, dd, z, p = paired(lrx, x)
            print(f"{col:13}{m:8}{f:28} n={n} LR {a1:.3f} LLM {a2:.3f} d={dd:+.3f} p={p:.4f}")
y = np.array([v[0] for v in load(M["Llama"]+"no_papers_makassar.jsonl").values()])
lrall = {r.pid: r.lr_all for r in ml.itertuples()}
d0 = load(M["Llama"]+"no_papers_makassar.jsonl"); yy = np.array([d0[p][0] for p in lrall]); ss = np.array([lrall[p] for p in lrall])
print("LR all n", len(ss), "AUC", round(roc_auc_score(yy, ss),3), "CI", ci(yy, ss).round(3), "brier", round(brier_score_loss(yy, ss),3))
ss = np.array([r.lr_exposures for r in ml.itertuples()]); yy = np.array([d0[p][0] for p in ml.pid])
print("LR exposures AUC", round(roc_auc_score(yy, ss),3), "CI", ci(yy, ss).round(3))
