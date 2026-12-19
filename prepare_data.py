
import pandas as pd
import json
from pathlib import Path
from transformers import AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

DATA_DIR = Path("data/processed")
OUTPUT_DIR = DATA_DIR / "chat"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load Qwen tokenizer
print("Loading Qwen tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def convert_csv_to_jsonl(input_file, output_file):
    df = pd.read_csv(input_file)

    with open(output_file, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():

            messages = [
    {
        "role": "system",
        "content": (
            "You are a medical information assistant. "
            "Provide clear and informative answers to medical questions. "
            "Do not claim to diagnose or replace a healthcare professional. "
            "Encourage users to consult qualified healthcare professionals "
            "for personal medical concerns."
        )
    },
    {"role": "user", "content": str(row["question"])},
    {"role": "assistant", "content": str(row["answer"])}
]

            formatted_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )

            json.dump({"text": formatted_text}, f, ensure_ascii=False)
            f.write("\n")

    print(f"Created: {output_file}")
    print(f"Records: {len(df)}")


# Convert all three datasets
convert_csv_to_jsonl(
    DATA_DIR / "train.csv",
    OUTPUT_DIR / "train.jsonl"
)

convert_csv_to_jsonl(
    DATA_DIR / "validation.csv",
    OUTPUT_DIR / "validation.jsonl"
)

convert_csv_to_jsonl(
    DATA_DIR / "test.csv",
    OUTPUT_DIR / "test.jsonl"
)

print("\nChat data preparation completed!")
