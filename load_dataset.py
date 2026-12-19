
from datasets import load_dataset
from transformers import AutoTokenizer

model_name = "Qwen/Qwen2.5-1.5B-Instruct"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Loading datasets...")

dataset = load_dataset(
    "json",
    data_files={
        "train": "data/processed/chat/train.jsonl",
        "validation": "data/processed/chat/validation.jsonl",
        "test": "data/processed/chat/test.jsonl"
    }
)

print("\nDataset loaded successfully!")

for split in dataset:
    print(split, ":", len(dataset[split]), "records")

print("\nSample conversation:")
print(dataset["train"][0]["text"][:500])
