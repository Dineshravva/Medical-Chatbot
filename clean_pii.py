
import pandas as pd
import re

df = pd.read_csv("data/processed/medquad_cleaned.csv")

email_pattern = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"

# Common US toll-free phone numbers
phone_pattern = r"(?<!\w)(?:\+?1[-.\s]?)?(?:800|888|877|866|855|844|833)[-.\s)]*\d{3}[-.\s]*\d{4}(?!\w)"

for column in ["question", "answer"]:
    df[column] = df[column].astype(str)
    df[column] = df[column].str.replace(email_pattern, "[CONTACT REMOVED]", regex=True)
    df[column] = df[column].str.replace(phone_pattern, "[CONTACT REMOVED]", regex=True)

df.to_csv("data/processed/medquad_anonymized.csv", index=False)

print("Cleaning completed!")
print("Total records:", len(df))
print("Saved: data/processed/medquad_anonymized.csv")
