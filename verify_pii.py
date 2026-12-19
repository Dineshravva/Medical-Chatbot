
import pandas as pd
import re

df = pd.read_csv("data/processed/medquad_anonymized.csv")

email_pattern = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"

phone_pattern = r"(?<!\w)(?:\+?1[-.\s]?)?(?:800|888|877|866|855|844|833)[-.\s)]*\d{3}[-.\s]*\d{4}(?!\w)"

for column in ["question", "answer"]:
    emails = df[column].str.findall(email_pattern).explode().dropna()
    phones = df[column].str.findall(phone_pattern).explode().dropna()

    print(f"\n{column.upper()}")
    print("Remaining emails:", len(emails))
    print("Remaining toll-free numbers:", len(phones))

print("\nDataset shape:", df.shape)
