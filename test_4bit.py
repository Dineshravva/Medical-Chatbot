import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

model_name = "Qwen/Qwen2.5-1.5B-Instruct"

config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

print("Loading model in 4-bit mode...")

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=config,
    device_map="auto",
    use_kernels=False
)

print("4-bit model loaded successfully!")
print("GPU:", torch.cuda.get_device_name(0))
print("Model device:", model.device)