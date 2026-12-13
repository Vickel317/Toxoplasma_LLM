"""Exploratory fine-tuning (week 10): teach Mistral to answer "yes/no: infected?" with LoRA / QLoRA.

Run from ~/Toxoplasma_Vickel with the venv active (needs: pip install peft; for --qlora also bitsandbytes):
    python scripts/finetune_lora.py --data data/makassar_llm_text.csv --name makassar --epochs 0   # zero-shot yes/no baseline
    python scripts/finetune_lora.py --data data/makassar_llm_text.csv --name makassar             # LoRA, 5-fold CV
    python scripts/finetune_lora.py --data data/makassar_llm_text.csv --name makassar --qlora     # same, 4-bit (QLoRA)

How it stays fair: 5-fold cross-validation with a fixed seed. Each person is scored ONLY by a model
that never saw them in training, so every score is an honest "unseen person" score.
The risk score is the model's probability of answering "yes" (0-100), so score.py and compare.py
work on the output exactly as for the other runs:
    python scripts/score.py   results/lora_makassar.jsonl
    python scripts/compare.py results/yesno_zeroshot_makassar.jsonl results/lora_makassar.jsonl

Privacy: the adapters are trained on patient answers, so they could memorise them. They are NOT
saved by default (--save-adapters to keep them), and must stay on the server like the data.
"""
import argparse, json, os, random, time
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
SEED = 2026
FOLDS = 5
QUESTION = ("You are helping a health worker screen people for Toxoplasma gondii infection.\n"
            "Read the person's questionnaire answers and decide whether they have been infected.\n\n"
            "Person:\n{profile}\n\nHas this person been infected? Answer yes or no.")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load_model(qlora):
    if qlora:
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        m = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=q, device_map="cuda")
        m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=True)
    else:
        m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
        m.gradient_checkpointing_enable()
        m.enable_input_require_grads()
    m.config.use_cache = False
    return m


def prompt_ids(tok, profile):
    msgs = [{"role": "user", "content": QUESTION.format(profile=profile)}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    if not isinstance(ids, list):                          # newer transformers return a dict
        ids = ids["input_ids"]
    return list(ids)


@torch.no_grad()
def p_yes(model, tok, profile, yes_id, no_id):
    ids = torch.tensor([prompt_ids(tok, profile)], device=model.device)
    logits = model(input_ids=ids).logits[0, -1, [yes_id, no_id]].float()
    return torch.softmax(logits, -1)[0].item()


def train(model, tok, people, yes_id, no_id, args):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    model.train()
    steps = 0
    for ep in range(args.epochs):
        random.shuffle(people)
        total = 0.0
        for i, p in enumerate(people, 1):
            ids = prompt_ids(tok, p["profile"]) + [yes_id if p["label"] == 1 else no_id]
            x = torch.tensor([ids], device=model.device)
            labels = torch.full_like(x, -100)
            labels[0, -1] = x[0, -1]                       # loss only on the yes/no answer token
            loss = model(input_ids=x, labels=labels).loss / args.accum
            loss.backward()
            total += loss.item() * args.accum
            if i % args.accum == 0 or i == len(people):
                opt.step(); opt.zero_grad(); steps += 1
        print(f"    epoch {ep + 1}/{args.epochs}  mean loss {total / len(people):.3f}")
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CSV with row_id, text, serostatus")
    ap.add_argument("--name", required=True, help="tag for the output file, e.g. makassar")
    ap.add_argument("--epochs", type=int, default=3, help="0 = no training (zero-shot yes/no baseline)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--accum", type=int, default=8, help="people per optimiser step")
    ap.add_argument("--qlora", action="store_true", help="load the base model in 4-bit (QLoRA)")
    ap.add_argument("--save-adapters", action="store_true", help="keep the trained adapters (private!)")
    args = ap.parse_args()
    set_seed(SEED)

    df = pd.read_csv(args.data)
    people = [{"pid": f"P{int(r.row_id):03d}", "label": int(r.serostatus), "profile": r.text} for r in df.itertuples()]
    tag = "yesno_zeroshot" if args.epochs == 0 else ("qlora" if args.qlora else "lora")
    out_file = f"results/{tag}_{args.name}.jsonl"
    os.makedirs("results", exist_ok=True)
    if os.path.exists(out_file):
        raise SystemExit(f"{out_file} already exists: delete it first to rerun.")

    tok = AutoTokenizer.from_pretrained(MODEL)
    yes_id = tok.encode("yes", add_special_tokens=False)[0]
    no_id = tok.encode("no", add_special_tokens=False)[0]
    assert yes_id != no_id, "yes/no map to the same token"
    print(f"{len(people)} people, {sum(p['label'] for p in people)} positive | answer tokens: "
          f"{tok.convert_ids_to_tokens([yes_id, no_id])} | mode: {tag}")

    rows = []
    if args.epochs == 0:                                   # one pass, no training
        model = load_model(False); model.eval()
        for p in people:
            rows.append((p, p_yes(model, tok, p["profile"], yes_id, no_id), None))
    else:
        skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
        y = [p["label"] for p in people]
        for f, (tr, te) in enumerate(skf.split(people, y), 1):
            t = time.time()
            print(f"Fold {f}/{FOLDS}: train {len(tr)}, test {len(te)}")
            set_seed(SEED + f)
            model = train(load_model(args.qlora), tok, [people[i] for i in tr], yes_id, no_id, args)
            for i in te:
                rows.append((people[i], p_yes(model, tok, people[i]["profile"], yes_id, no_id), f))
            if args.save_adapters:
                model.save_pretrained(f"adapters/{tag}_{args.name}_fold{f}")
            del model; torch.cuda.empty_cache()
            print(f"    fold done in {time.time() - t:.0f}s")

    with open(out_file, "w", encoding="utf-8") as out:
        for p, prob, f in rows:
            score = int(round(prob * 100))
            ans = {"risk_score": score, "label": 1 if score >= 50 else 0, "risk_factors": [], "explanation": "",
                   "p_yes": prob, "fold": f}
            out.write(json.dumps({"pid": p["pid"], "true_label": p["label"], "answer": ans, "error": None,
                                  "raw": ""}, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} people to {out_file}")


if __name__ == "__main__":
    main()
