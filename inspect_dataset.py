
import pandas as pd

df = pd.read_csv("data/processed/medquad_cleaned.csv")

print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Questions and Answers:")
for i, row in df.head(5).iterrows():
    print(f"\nQuestion: {row['question']}")
    print(f"Answer: {row['answer'][:300]}")

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Questions:")
print(df["question"].duplicated().sum())
