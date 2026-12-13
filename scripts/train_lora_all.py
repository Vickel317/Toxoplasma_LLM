"""Train ONE Llama LoRA adapter on all 182 Makassar women and save it (for a possible website use later).

Same settings as finetune_lora.py (rank 16, 3 epochs, lr 1e-4, 8 people per step, seed 2026), but trained once on
everyone instead of 5-fold. So it has NO honest test score of its own: for how well it ranks unseen people, use the
5-fold result in results/lora_makassar.jsonl (ROC-AUC 0.799). This script writes nothing to results/.

Privacy: the adapter is trained on patient answers and could memorise them. It must stay on this server
(adapters/ is private, never copy it into git or the website).

Run from ~/Toxoplasma_Timothy with the research venv:
    python -u scripts/train_lora_all.py
"""
import json, os, sys, time
from types import SimpleNamespace

import pandas as pd
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finetune_lora import MODEL, SEED, load_model, p_yes, set_seed, train

DATA = "data/makassar_llm_text.csv"
OUT = "adapters/lora_llama_makassar_all"

if os.path.exists(OUT):
    raise SystemExit(f"{OUT} already exists: delete it first to retrain.")
set_seed(SEED)
df = pd.read_csv(DATA)
people = [{"pid": f"P{int(r.row_id):03d}", "label": int(r.serostatus), "profile": r.text} for r in df.itertuples()]
tok = AutoTokenizer.from_pretrained(MODEL)
yes_id = tok.encode("yes", add_special_tokens=False)[0]
no_id = tok.encode("no", add_special_tokens=False)[0]
print(f"{len(people)} people, {sum(p['label'] for p in people)} positive | {MODEL}", flush=True)

t = time.time()
args = SimpleNamespace(epochs=3, lr=1e-4, rank=16, accum=8)
model = train(load_model(False), tok, list(people), yes_id, no_id, args)
print(f"trained in {time.time() - t:.0f}s", flush=True)

os.makedirs("adapters", exist_ok=True); os.chmod("adapters", 0o700)
model.save_pretrained(OUT)
json.dump({"base_model": MODEL, "data": DATA, "people": len(people), "positive": sum(p["label"] for p in people),
           "settings": vars(args), "seed": SEED, "trained": time.strftime("%Y-%m-%d %H:%M"),
           "honest_score": "use the 5-fold result (results/lora_makassar.jsonl), not the training score below",
           "private": "trained on patient answers: keep on this server only"},
          open(f"{OUT}/about.json", "w"), indent=2)
print(f"saved {OUT}", flush=True)

# Sanity check only: score the same people it trained on (flattering by design, NOT a result for the paper).
probs = [p_yes(model, tok, p["profile"], yes_id, no_id) for p in people]
print(f"training-set ROC-AUC {roc_auc_score([p['label'] for p in people], probs):.3f} (sanity check, not a result)")
