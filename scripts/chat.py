"""Chat with Mistral in the terminal (runs fully on the server).

Run from ~/Toxoplasma_Vickel with the venv active:
    python scripts/chat.py
Type a message and press Enter. Commands: /reset clears the conversation, /exit quits (or Ctrl+C).
Don't paste real patient records in here; use made-up profiles.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
MAX_TURNS = 10                                  # keep only the last 10 exchanges so it stays fast

print("Loading model (about a minute)...")
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
model.eval()
streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)
history = []
print("Ready. /reset to clear, /exit to quit.\n")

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
        history = []
        print("(conversation cleared)\n")
        continue
    history.append({"role": "user", "content": msg})
    enc = tok.apply_chat_template(history[-2 * MAX_TURNS + 1:], add_generation_prompt=True,
                                  return_dict=True, return_tensors="pt").to(model.device)
    print("Mistral: ", end="", flush=True)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=600, do_sample=True, temperature=0.7, top_p=0.9,
                             pad_token_id=tok.eos_token_id, streamer=streamer)
    reply = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    history.append({"role": "assistant", "content": reply})
    print()
print("Bye.")
