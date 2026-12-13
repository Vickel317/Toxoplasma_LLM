"""Average several sampled runs (e.g. temperature 0.3, seeds 1-3) into one results file.

    python scripts/combine_runs.py results/with_papers_makassar_t03_s1.jsonl results/with_papers_makassar_t03_s2.jsonl \
        results/with_papers_makassar_t03_s3.jsonl --out results/with_papers_makassar_t03_mean.jsonl

Each person's risk score becomes the mean over the runs that gave a readable answer, so the output works
with score.py and compare.py. It also prints how much each person's score moves between runs.
"""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--out", required=True)
args = ap.parse_args()

runs = [{r["pid"]: r for r in map(json.loads, open(f, encoding="utf-8"))} for f in args.files]
pids = sorted(set().union(*runs))
spreads = []
with open(args.out, "w", encoding="utf-8") as out:
    for pid in pids:
        rs = [run[pid] for run in runs if pid in run]
        scores = [r["answer"]["risk_score"] for r in rs if r.get("answer")]
        if not scores:
            continue
        mean = float(np.mean(scores))
        spreads.append(max(scores) - min(scores))
        ans = {"risk_score": round(mean), "label": 1 if mean >= 50 else 0, "risk_factors": [],
               "explanation": "", "scores": scores}
        out.write(json.dumps({"pid": pid, "true_label": rs[0]["true_label"], "answer": ans,
                              "error": None, "raw": ""}) + "\n")
sp = np.array(spreads)
print(f"{len(spreads)} people averaged over {len(args.files)} runs -> {args.out}")
print(f"Score change between runs (max - min): median {np.median(sp):.0f}, "
      f"{(sp >= 20).mean():.0%} of people moved 20+ points, {(sp == 0).mean():.0%} never changed")
