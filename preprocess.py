
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/raw/MedQuAD")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

records = []
empty_answers = 0
invalid_files = 0

# Read all XML files
for file in DATA_DIR.rglob("*.xml"):
    try:
        root = ET.parse(file).getroot()

        for qa in root.findall(".//QAPair"):
            question = qa.findtext("Question", default="").strip()
            answer = qa.findtext("Answer", default="").strip()

            if not question or not answer:
                empty_answers += 1
                continue

            records.append({
                "question": question,
                "answer": answer,
                "source_file": file.name
            })

    except ET.ParseError:
        invalid_files += 1

# Convert to DataFrame
df = pd.DataFrame(records)

# Remove duplicate question-answer pairs
before = len(df)
df = df.drop_duplicates(subset=["question", "answer"])
duplicates = before - len(df)

# Save cleaned dataset
output_file = OUTPUT_DIR / "medquad_cleaned.csv"
df.to_csv(output_file, index=False, encoding="utf-8")

print("Preprocessing completed!")
print("Valid records:", len(df))
print("Empty records skipped:", empty_answers)
print("Duplicates removed:", duplicates)
print("Invalid XML files:", invalid_files)
print("Saved to:", output_file)
