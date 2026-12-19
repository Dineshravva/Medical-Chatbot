import pandas as pd
import re

df = pd.read_csv("data/processed/medquad_cleaned.csv")

pattern = r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)"

for index, row in df.iterrows():
    text = str(row["answer"])

    matches = re.findall(pattern, text)

    if matches:
        print(f"\nRow: {index}")
        print("Question:", row["question"])
        print("Matches:", matches)