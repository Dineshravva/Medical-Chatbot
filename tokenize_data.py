
from datasets import load_dataset
from transformers import AutoTokenizer

model_name = "Qwen/Qwen2.5-1.5B-Instruct"
max_length = 1024

tokenizer = AutoTokenizer.from_pretrained(model_name)

dataset = load_dataset(
    "json",
    data_files={
        "train": "data/processed/chat/train.jsonl",
        "validation": "data/processed/chat/validation.jsonl",
        "test": "data/processed/chat/test.jsonl"
    }
)

# Remove examples that exceed the sequence limit
def is_valid(example):
    tokens = tokenizer(
        example["text"],
        add_special_tokens=False
    )["input_ids"]
    return len(tokens) <= max_length

print("Filtering long examples...")

filtered_dataset = dataset.filter(is_valid)

for split in dataset:
    removed = len(dataset[split]) - len(filtered_dataset[split])
    print(f"{split}: removed {removed}, remaining {len(filtered_dataset[split])}")

assistant_start = tokenizer.encode(
    "<|im_start|>assistant\n",
    add_special_tokens=False
)

def tokenize_function(example):
    encoded = tokenizer(
        example["text"],
        truncation=False,
        padding=False
    )

    input_ids = encoded["input_ids"]
    labels = input_ids.copy()

    start = None

    for i in range(len(input_ids) - len(assistant_start) + 1):
        if input_ids[i:i + len(assistant_start)] == assistant_start:
            start = i + len(assistant_start)
            break

    if start is None:
        raise ValueError("Assistant message not found!")

    labels[:start] = [-100] * start
    encoded["labels"] = labels

    return encoded

print("\nTokenizing filtered datasets...")

tokenized_dataset = filtered_dataset.map(
    tokenize_function,
    remove_columns=["text"]
)

tokenized_dataset.save_to_disk("data/processed/tokenized")

print("\nTokenization completed and saved!")

for split in tokenized_dataset:
    print(split, ":", len(tokenized_dataset[split]), "records")
