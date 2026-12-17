import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "Qwen/Qwen3-30B-A3B"          # or "allenai/OLMoE-1B-7B-0924"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(
    name,
    dtype=torch.bfloat16,
    device_map="auto",
    max_memory={i: "21GiB" for i in range(4)},   # leave room for activations
).eval()
