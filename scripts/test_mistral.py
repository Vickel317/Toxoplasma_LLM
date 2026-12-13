import torch
from transformers import pipeline
pipe = pipeline("text-generation",
    model="mistralai/Mistral-7B-Instruct-v0.3",
    torch_dtype=torch.bfloat16, device_map="cuda")
out = pipe([{"role":"user","content":"What is toxoplasmosis?"}], max_new_tokens=150)
print(out[0]["generated_text"][-1]["content"])
