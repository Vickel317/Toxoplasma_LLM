"""Re-read Mistral's saved raw replies with the current parser, to recover answers
that failed only because of a formatting slip (e.g. a missing closing brace).
Mistral is NOT run again: only the stored text is re-read.

Run from ~/Toxoplasma_Vickel:
    python scripts/reparse.py results/no_papers_186.jsonl
A backup of the original is kept as <file>.bak
"""
import json, re, shutil, sys

# Load parse() without loading the model libraries
src = open("scripts/run_no_papers.py", encoding="utf-8").read().split("def main")[0]
src = src.replace("import torch", "").replace("from transformers import AutoModelForCausalLM, AutoTokenizer", "")
ns = {}
exec(src, ns)
parse = ns["parse"]

path = sys.argv[1]
rows = [json.loads(l) for l in open(path, encoding="utf-8")]
fixed = []
for r in rows:
    if r["answer"] is None:
        ans, err = parse(r["raw"])
        if ans is not None:
            r["answer"], r["error"] = ans, None
            r["repaired"] = True
            fixed.append(r["pid"])
shutil.copy(path, path + ".bak")
with open(path, "w", encoding="utf-8") as out:
    for r in rows:
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
still = [r["pid"] for r in rows if r["answer"] is None]
print(f"Recovered {len(fixed)}: {fixed}   still unreadable: {len(still)} {still}")
