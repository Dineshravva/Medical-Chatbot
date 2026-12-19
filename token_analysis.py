
import json
import numpy as np
from transformers import AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

files = [
    "data/processed/chat/train.jsonl",
    "data/processed/chat/validation.jsonl",
    "data/processed/chat/test.jsonl"
]

lengths = []

for file_path in files:
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            tokens = tokenizer(
                record["text"],
                add_special_tokens=False
            )["input_ids"]
            lengths.append(len(tokens))

lengths = np.array(lengths)

print("Total records:", len(lengths))
print("Minimum tokens:", lengths.min())
print("Maximum tokens:", lengths.max())
print("Average tokens:", round(lengths.mean(), 2))
print("Median tokens:", np.median(lengths))
print("90th percentile:", np.percentile(lengths, 90))
print("95th percentile:", np.percentile(lengths, 95))
print("99th percentile:", np.percentile(lengths, 99))
