
import json

file_path = "data/processed/chat/train.jsonl"

with open(file_path, "r", encoding="utf-8") as f:
    first_record = json.loads(f.readline())

print("Keys:", first_record.keys())
print("\nFormatted conversation:\n")
print(first_record["text"])

print("\nVerification completed!")
