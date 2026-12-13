"""Chat with Mistral grounded in the 34-paper toxoplasma library (RAG), in the terminal.

Run from ~/Toxoplasma_Vickel with the venv active (uses the same index/ as run_with_papers.py):
    python scripts/chat_rag.py
For every question it finds the most relevant passages in the papers, gives them to Mistral,
and prints the answer with [1], [2]... citations and the list of sources underneath.

Commands: /papers off  (answer without papers, to compare)   /papers on
          /show        (print the full text of the last passages)
          /reset       (clear the conversation)              /exit
Don't paste real patient records in here; use made-up profiles.
"""
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

from run_with_papers import Library, MODEL, QUERY_PREFIX   # same model, papers, embedder and reranker

TOP_K = 4            # passages per question
CANDIDATES = 15      # passages the reranker re-reads
MAX_PER_PAPER = 2
MAX_TURNS = 6        # past exchanges kept as memory

RAG_PROMPT = """You are an assistant for health workers, answering questions about Toxoplasma gondii infection.
Use the numbered passages from research papers below. Cite them like [1] or [2] after the sentence they support.
If the passages do not answer the question, say "The papers in my library don't cover this" and then give
a short general answer, clearly marked as not from the papers. Never invent a citation.
Do not diagnose anyone: say that only a blood test confirms infection when it is relevant.

Passages:
{passages}

Question: {question}"""

PLAIN_PROMPT = """You are an assistant for health workers, answering questions about Toxoplasma gondii infection.
Do not diagnose anyone: say that only a blood test confirms infection when it is relevant.

Question: {question}"""


def search(lib, query):
    q = lib.model.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
    cand = np.argsort(-(lib.emb @ q))[:CANDIDATES]
    if lib.reranker is not None:
        scores = lib.reranker.predict([(query, lib.chunks[i]["text"]) for i in cand])
    else:
        scores = lib.emb[cand] @ q
    picked, per_paper = [], {}
    for s, i in sorted(zip(np.asarray(scores).tolist(), cand.tolist()), reverse=True):
        paper = lib.chunks[i]["paper"]
        if per_paper.get(paper, 0) >= MAX_PER_PAPER:
            continue
        picked.append(lib.chunks[i]); per_paper[paper] = per_paper.get(paper, 0) + 1
        if len(picked) == TOP_K:
            break
    return picked


def main():
    print("Loading papers and model (about a minute)...")
    lib = Library()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    history, use_papers, last = [], True, []
    print(f"Ready: {len(lib.chunks)} passages from the paper library. /papers off, /show, /reset, /exit\n")

    while True:
        try:
            msg = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg:
            continue
        if msg == "/exit":
            break
        if msg == "/reset":
            history = []; print("(conversation cleared)\n"); continue
        if msg in ("/papers off", "/papers on"):
            use_papers = msg.endswith("on"); print(f"(papers {'on' if use_papers else 'off'})\n"); continue
        if msg == "/show":
            for n, c in enumerate(last, 1):
                print(f"\n[{n}] {c['paper']}\n{c['text']}")
            print(); continue

        if use_papers:
            # A short follow-up ("why?") is searched together with the previous question.
            prev = [h["content"] for h in history if h["role"] == "user"]
            query = (prev[-1] + " " + msg) if prev and len(msg.split()) < 6 else msg
            last = search(lib, query)
            passages = "\n\n".join(f"[{n}] ({c['paper']}) {c['text']}" for n, c in enumerate(last, 1))
            content = RAG_PROMPT.format(passages=passages, question=msg)
        else:
            last = []
            content = PLAIN_PROMPT.format(question=msg)

        # History keeps the plain questions; only the current turn carries the passages.
        msgs = history[-2 * MAX_TURNS:] + [{"role": "user", "content": content}]
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True,
                                      return_tensors="pt").to(model.device)
        print("Mistral: ", end="", flush=True)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=600, do_sample=True, temperature=0.3, top_p=0.9,
                                 pad_token_id=tok.eos_token_id, streamer=streamer)
        reply = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        if last:
            print("\nSources:")
            for n, c in enumerate(last, 1):
                print(f"  [{n}] {c['paper']}")
        print()
        history += [{"role": "user", "content": msg}, {"role": "assistant", "content": reply}]
    print("Bye.")


if __name__ == "__main__":
    main()
