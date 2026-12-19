
import json
from transformers import AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

file_path = "data/processed/chat/train.jsonl"

lengths = []

with open(file_path, "r", encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)
        tokens = tokenizer(
            record["text"],
            add_special_tokens=False
        )["input_ids"]
        lengths.append(len(tokens))

total = len(lengths)

for limit in [1024, 2048, 4096]:
    count = sum(length > limit for length in lengths)
    print(f"Exceeding {limit} tokens: {count}")
    print(f"Percentage: {count / total * 100:.2f}%")
    print()

print("Total training records:", total)
