
import torch
import transformers
import peft
import datasets
import evaluate
import bitsandbytes as bnb

print("PyTorch:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU Memory:", round(
        torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
    ), "GB")

print("Transformers:", transformers.__version__)
print("PEFT:", peft.__version__)
print("Datasets:", datasets.__version__)
print("Evaluate:", evaluate.__version__)
print("BitsAndBytes:", bnb.__version__)

print("\nEnvironment check completed!")
