"""Look at the reasons Mistral gave: which risk factors it names, in which direction,
and whether its scores differ between infected and uninfected people.

Run from ~/Toxoplasma_Vickel:
    python scripts/check_factors.py results/no_papers_186.jsonl

Prints a summary and saves every reason to a CSV (results/factors_<name>.csv)
so you can label each one by hand later (supported / unsupported / contradicted).
"""
import json, os, sys
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "results/no_papers_186.jsonl"
rows = [json.loads(l) for l in open(path, encoding="utf-8")]
ok = [r for r in rows if r["answer"]]

# 1. Scores by true result
sc = pd.DataFrame({"true_label": [r["true_label"] for r in ok],
                   "score": [r["answer"]["risk_score"] for r in ok]})
print("Risk score by real blood test result (1 = positive):")
print(sc.groupby("true_label")["score"].describe()[["count", "mean", "50%", "min", "max"]].round(1), "\n")

# 2. Every reason, one row each
facts = []
for r in ok:
    for n, f in enumerate(r["answer"].get("risk_factors", []), 1):
        if not isinstance(f, dict):
            continue
        facts.append({"pid": r["pid"], "true_label": r["true_label"], "score": r["answer"]["risk_score"],
                      "rank": n, "factor": str(f.get("factor", "")).strip(),
                      "direction": str(f.get("direction", "")).strip().lower(),
                      "passage": f.get("passage", ""), "label_by_hand": ""})
fx = pd.DataFrame(facts)
fx["factor_key"] = fx["factor"].str.lower().str.replace(r"[^a-z ]", "", regex=True).str.strip()
print(f"{len(fx)} reasons from {len(ok)} people ({len(fx) / len(ok):.1f} per person)")
print("Directions:", fx["direction"].value_counts().to_dict(), "\n")

# 3. Most common reasons
top = (fx.groupby("factor_key")
         .agg(times=("pid", "size"),
              increases=("direction", lambda d: (d == "increases").sum()),
              decreases=("direction", lambda d: (d == "decreases").sum()),
              mean_score=("score", "mean"),
              share_positive=("true_label", "mean"))
         .sort_values("times", ascending=False).head(25).round(2))
print("Top 25 reasons (share_positive = fraction of those people who really tested positive):")
print(top.to_string(), "\n")

# 4. Same reason pointed both ways = a sign the model is unsure or confused
both = top[(top.increases > 0) & (top.decreases > 0)]
if len(both):
    print("Reasons given in BOTH directions (worth a closer look):")
    print(both[["times", "increases", "decreases"]].to_string(), "\n")

# 5. Citations (with-papers runs only): how many reasons name a passage, and which papers are cited
if any("passages" in r for r in ok):
    num = pd.to_numeric(fx["passage"], errors="coerce")          # None/"" -> NaN
    cited = num.between(1, 5)
    print(f"Reasons that cite a passage: {cited.sum()} of {len(fx)} ({cited.mean():.0%})")
    by_pid = {r["pid"]: r.get("passages", []) for r in ok}
    papers = [by_pid[p][int(v) - 1].split("#")[0] for p, v in zip(fx["pid"], num)
              if v == v and 1 <= int(v) <= len(by_pid[p])]
    if papers:
        print("Most cited papers:")
        print(pd.Series(papers).value_counts().head(10).to_string(), "\n")

# 6. Explanations over the 120-word limit
long = sum(len(str(r["answer"].get("explanation", "")).split()) > 120 for r in ok)
print(f"Explanations over 120 words: {long} of {len(ok)}")

out = os.path.join("results", "factors_" + os.path.splitext(os.path.basename(path))[0] + ".csv")
fx.drop(columns="factor_key").to_csv(out, index=False)
print(f"All reasons saved to {out}")