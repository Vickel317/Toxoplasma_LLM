"""Step 3: ask Mistral about each person WITHOUT any papers (the "no papers" baseline).

Run from ~/Toxoplasma_Vickel with the venv active:
    python scripts/run_no_papers.py --test     # 3 made-up people, to check the answer format
    python scripts/run_no_papers.py            # all 186 real people

Input : data/toxo_llm_text.csv     (columns: row_id, text, serostatus)
Output: results/no_papers_test.jsonl  or  results/no_papers_186.jsonl
The true label is never put in the prompt; it is only copied into the output for scoring later.
"""
import argparse, json, os, re, time, zlib
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
IN_FILE = "data/toxo_llm_text.csv"

PROMPT = """You are helping a health worker screen people for Toxoplasma gondii infection risk.
Read the person's questionnaire answers below and estimate how likely it is that they have been infected.

Person:
{profile}

Answer ONLY with a JSON object in exactly this format, and nothing else:
{{
  "risk_score": <whole number from 0 to 100>,
  "risk_factors": [
    {{"factor": "<short name>", "direction": "<increases or decreases>"}}
  ],
  "explanation": "<at most 120 words, in plain English>"
}}
List at most 5 risk factors, the most important first.
Each risk factor must describe this person's own answer, for example "never touches soil" or "eats raw beef often". Use "increases" if this person's answer raises their risk and "decreases" if it lowers it. Do not say anything that contradicts the person's answers."""

MADE_UP = [
    {"pid": "T01", "label": None, "profile": "This person is a man, aged 45, with did not finish junior high school. "
     "They eat raw beef 2-3 times a month and raw vegetables more than 4 times a week and rarely wash them first. "
     "They drink well, river or ground water. They garden or touch soil 2-3 times a week and never wear gloves. "
     "They kept cats in the past year (3 in total). Cat faeces are found near their home more than 4 times a week."},
    {"pid": "T02", "label": None, "profile": "This person is a woman, aged 24, with a university degree. "
     "They never eat raw meat or seafood, and always wash raw vegetables and fruit first. "
     "They drink branded bottled water. They did not touch soil in the past year and did not keep a cat. "
     "Cat faeces are never found near their home. They always wash their hands with soap before eating."},
    {"pid": "T03", "label": None, "profile": "This person is a man, aged 33, with did not finish university. "
     "They eat grilled chicken satay 2-3 times a week and raw fish less than twice a month. "
     "They drink refilled gallon water. They did not keep a cat, but cat faeces are found near their home 2-3 times a month. "
     "They have a tattoo and are not sure the needle was sterile. They often eat with their hands."},
]


def parse(text):
    """Pull the JSON object out of Mistral's reply. Returns (dict or None, error)."""
    start = text.find("{")
    if start < 0:
        return None, "no JSON found"
    m = re.search(r"\{.*\}", text, re.S)
    # Try the full object first; if the model stopped before the final brace(s), close them.
    candidates = ([m.group(0)] if m else []) + [text[start:] + end for end in ("}", "\n}", "]}", '"}')]
    ans, err = None, None
    for raw in candidates:
        # Repair a common slip: free text instead of a number, e.g. "passage": Not provided (...)
        raw = re.sub(r'("passage"\s*:[ \t]*)(?![ \t]|-?\d|null\b|")[^,\n}]*', r"\1null", raw)
        raw = re.sub(r"^\s*//.*$", "", raw, flags=re.M)           # drop // comment lines the model adds
        raw = re.sub(r",\s*([}\]])", r"\1", raw)                    # drop trailing commas
        try:
            ans = json.loads(raw)
            break
        except Exception as e:
            err = e
    if ans is None:
        return None, f"bad JSON: {err}"
    try:
        score = int(ans["risk_score"])
        if not 0 <= score <= 100:
            return None, "score out of range"
        ans["risk_score"] = score
        ans["label"] = 1 if score >= 50 else 0          # 1 = higher risk
        factors = []
        for f in ans.get("risk_factors", [])[:5]:
            if not isinstance(f, dict):
                continue
            d = str(f.get("direction", "")).strip().lower()
            f["direction_raw"] = f.get("direction")
            f["direction"] = ("increases" if d.startswith("increase") else
                              "decreases" if d.startswith("decrease") else "other")
            if "passage" in f:                           # grounded runs only
                try:
                    n = int(f["passage"])
                    f["passage"] = n if 1 <= n <= 5 else None
                except (TypeError, ValueError):
                    f["passage"] = None
            factors.append(f)
        ans["risk_factors"] = factors
        return ans, None
    except Exception as e:
        return None, f"bad JSON: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="use 3 made-up people instead of the real data")
    ap.add_argument("--data", default=IN_FILE, help="CSV with row_id, text, serostatus")
    ap.add_argument("--name", default="186", help="tag for the output file, e.g. 186 or makassar")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (default); e.g. 0.3 samples")
    ap.add_argument("--seed", type=int, default=1, help="random seed when temperature > 0")
    args = ap.parse_args()
    tag = "" if args.temperature == 0 else f"_t{args.temperature:g}".replace(".", "") + f"_s{args.seed}"

    if args.test:
        people = MADE_UP
    else:
        df = pd.read_csv(args.data)
        people = [{"pid": f"P{int(r.row_id):03d}", "label": int(r.serostatus), "profile": r.text}
                  for r in df.itertuples()]
    out_file = f"results/no_papers_test{tag}.jsonl" if args.test else f"results/no_papers_{args.name}{tag}.jsonl"
    os.makedirs("results", exist_ok=True)

    # Skip people already done, so you can stop and restart safely.
    done = set()
    if os.path.exists(out_file):
        done = {json.loads(l)["pid"] for l in open(out_file, encoding="utf-8")}
    todo = [p for p in people if p["pid"] not in done]
    print(f"{len(done)} already done, {len(todo)} to go")

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    with open(out_file, "a", encoding="utf-8") as out:
        for i, p in enumerate(todo, 1):
            msgs = [{"role": "user", "content": PROMPT.format(profile=p["profile"])}]
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True,
                                          return_tensors="pt").to(model.device)
            n_in = enc["input_ids"].shape[1]
            t = time.time()
            if args.temperature > 0:                     # same seed + person -> same sample, so reruns match
                torch.manual_seed(args.seed * 100003 + zlib.crc32(p["pid"].encode()) % 100000)
                sampling = dict(do_sample=True, temperature=args.temperature, top_p=1.0)
            else:
                sampling = dict(do_sample=False)              # greedy = same answer every time
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=400, pad_token_id=tok.eos_token_id, **sampling)
            reply = tok.decode(gen[0, n_in:], skip_special_tokens=True).strip()
            ans, err = parse(reply)
            row = {"pid": p["pid"], "true_label": p["label"], "answer": ans, "error": err,
               "temperature": args.temperature, "seed": args.seed if args.temperature > 0 else None, "raw": reply}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            score = ans["risk_score"] if ans else "-"
            print(f"[{i}/{len(todo)}] {p['pid']}  score={score}  {err or 'ok'}  ({time.time() - t:.1f}s)")
            if args.test:
                print(reply, "\n")

    print(f"Saved to {out_file}")


if __name__ == "__main__":
    main()