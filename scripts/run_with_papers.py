"""Step 6: ask Mistral about each person WITH the paper library (the grounded run).

Build the library first (python scripts/build_index.py), then run from ~/Toxoplasma_Vickel:
    python -u scripts/run_with_papers.py --test     # 3 made-up people, check the answer format
    python -u scripts/run_with_papers.py            # all 186 real people

Output: results/with_papers_test.jsonl  or  results/with_papers_186.jsonl
Each line also stores which 5 passages Mistral was given, so reasons can be checked later.
Score it the same way:  python scripts/score.py results/with_papers_186.jsonl
"""
import argparse, json, os, re, time, zlib
import numpy as np
import pandas as pd
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_no_papers import MODEL, IN_FILE, MADE_UP, parse   # same model, data, test people and checker
from build_index import EMBED_MODEL

TOP_K = 5
MAX_PER_PAPER = 2      # so the 5 passages come from at least 3 different papers
CANDIDATES = 10        # passages per answer that the reranker re-reads
USE_RERANKER = True
RERANK_MODEL = "BAAI/bge-reranker-base"   # open reranker, runs locally
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # what bge models expect

PROMPT = """You are helping a health worker screen people for Toxoplasma gondii infection risk.
Below are numbered passages from toxoplasmosis research papers, followed by one person's questionnaire answers.
Estimate how likely it is that this person has been infected.

Rules:
- Base your reasons ONLY on the passages below, not on your own memory.
- Every risk factor must give the number (1 to 5) of the passage that supports it.
- If no passage supports a factor, leave that factor out completely. Never write null or text instead of a number.
- "direction" must be exactly "increases" or "decreases".

Passages:
{passages}

Person:
{profile}

Answer ONLY with a JSON object in exactly this format, and nothing else:
{{
  "risk_score": <whole number from 0 to 100>,
  "risk_factors": [
    {{"factor": "<short name>", "direction": "<increases or decreases>", "passage": <passage number>}}
  ],
  "explanation": "<at most 120 words, in plain English>"
}}
List at most 5 risk factors, the most important first.
Each risk factor must describe this person's own answer, for example "never touches soil" or "eats raw beef often". Use "increases" if this person's answer raises their risk and "decreases" if it lowers it. Do not say anything that contradicts the person's answers."""


class Library:
    def __init__(self):
        self.chunks = [json.loads(l) for l in open("index/chunks.jsonl", encoding="utf-8")]
        self.emb = np.load("index/embeddings.npy")
        self.model = SentenceTransformer(EMBED_MODEL)
        # A reranker reads each (answer, passage) pair together and judges real relevance,
        # so keyword-heavy tables that merely mention "soil, water, cats" rank lower.
        self.reranker = CrossEncoder(RERANK_MODEL) if USE_RERANKER else None

    def search(self, profile, k=TOP_K):
        # 1. Split the profile into short answers (one per sentence / clause).
        parts = [p.strip() for p in re.split(r"(?<=[.;])\s+|\n", profile) if len(p.strip()) > 20]
        q = self.model.encode([QUERY_PREFIX + p for p in parts], normalize_embeddings=True)
        sims = self.emb @ q.T                                  # passages x answers

        # 2. For every answer, its best candidate passages, rescored by the reranker.
        per_part = []                                          # (answer index, [(score, passage index)])
        for j in range(len(parts)):
            cand = np.argsort(-sims[:, j])[:CANDIDATES]
            if self.reranker is not None:
                scores = self.reranker.predict([(parts[j], self.chunks[i]["text"]) for i in cand])
            else:
                scores = sims[cand, j]
            ranked = sorted(zip(scores.tolist(), cand.tolist()), reverse=True)
            per_part.append(ranked)

        # 3. Answers whose best passage fits best go first; each answer gets its own passage,
        #    so the 5 passages cover 5 different answers (at most 2 from one paper).
        order = sorted(range(len(parts)), key=lambda j: -per_part[j][0][0])
        picked, used, per_paper = [], set(), {}
        for j in order:
            for score, i in per_part[j]:
                paper = self.chunks[i]["paper"]
                if i in used or per_paper.get(paper, 0) >= MAX_PER_PAPER:
                    continue
                picked.append(self.chunks[i]); used.add(i)
                per_paper[paper] = per_paper.get(paper, 0) + 1
                break
            if len(picked) == k:
                break
        return picked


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
    out_file = f"results/with_papers_test{tag}.jsonl" if args.test else f"results/with_papers_{args.name}{tag}.jsonl"
    os.makedirs("results", exist_ok=True)

    done = set()
    if os.path.exists(out_file):
        done = {json.loads(l)["pid"] for l in open(out_file, encoding="utf-8")}
    todo = [p for p in people if p["pid"] not in done]
    print(f"{len(done)} already done, {len(todo)} to go")

    lib = Library()
    print(f"Library: {len(lib.chunks)} passages")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    with open(out_file, "a", encoding="utf-8") as out:
        for i, p in enumerate(todo, 1):
            hits = lib.search(p["profile"])
            passages = "\n\n".join(f"[{n}] ({h['paper']}) {h['text']}" for n, h in enumerate(hits, 1))
            msgs = [{"role": "user", "content": PROMPT.format(passages=passages, profile=p["profile"])}]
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
                gen = model.generate(**enc, max_new_tokens=500, pad_token_id=tok.eos_token_id, **sampling)
            reply = tok.decode(gen[0, n_in:], skip_special_tokens=True).strip()
            ans, err = parse(reply)
            row = {"pid": p["pid"], "true_label": p["label"], "answer": ans, "error": err,
               "temperature": args.temperature, "seed": args.seed if args.temperature > 0 else None,
                   "passages": [h["id"] for h in hits], "raw": reply}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            score = ans["risk_score"] if ans else "-"
            print(f"[{i}/{len(todo)}] {p['pid']}  score={score}  {err or 'ok'}  "
                  f"({n_in} prompt tokens, {time.time() - t:.1f}s)")
            if args.test:
                print("Passages given:", ", ".join(h["id"] for h in hits))
                print(reply, "\n")

    print(f"Saved to {out_file}")


if __name__ == "__main__":
    main()