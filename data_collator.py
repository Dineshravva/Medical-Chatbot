
import torch
from datasets import load_from_disk
from transformers import AutoTokenizer

model_name = "Qwen/Qwen2.5-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

dataset = load_from_disk("data/processed/tokenized")

def collate_batch(features):
    max_len = max(len(item["input_ids"]) for item in features)

    input_ids = []
    attention_masks = []
    labels = []

    for item in features:
        padding = max_len - len(item["input_ids"])

        input_ids.append(
            item["input_ids"] + [tokenizer.pad_token_id] * padding
        )
        attention_masks.append(
            item["attention_mask"] + [0] * padding
        )
        labels.append(
            item["labels"] + [-100] * padding
        )

    return {
        "input_ids": torch.tensor(input_ids),
        "attention_mask": torch.tensor(attention_masks),
        "labels": torch.tensor(labels)
    }

if __name__ == "__main__":
    batch = collate_batch([
        dataset["train"][0],
        dataset["train"][1]
    ])

    print("Batch preparation successful!")
    print("Input shape:", batch["input_ids"].shape)
    print("Attention mask shape:", batch["attention_mask"].shape)
    print("Labels shape:", batch["labels"].shape)
    print("Ignored labels:", (batch["labels"] == -100).sum().item())