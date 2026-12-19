
import pandas as pd

df = pd.read_csv("data/processed/medquad_anonymized.csv")

print("Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df[["question", "answer"]].isnull().sum())

# Calculate text lengths
df["question_length"] = df["question"].str.len()
df["answer_length"] = df["answer"].str.len()

print("\nQuestion Length Statistics:")
print(df["question_length"].describe())

print("\nAnswer Length Statistics:")
print(df["answer_length"].describe())

print("\nVery Short Answers (less than 20 characters):")
print((df["answer_length"] < 20).sum())

print("\nSample Short Answers:")
print(df.loc[df["answer_length"] < 20, "answer"].head(10))
print("\n--- Short Answer Record ---")
print(df.loc[df["answer_length"] < 20, ["question", "answer"]].to_string(index=False))

print("\n--- Longest Answer Record ---")
longest = df.loc[df["answer_length"].idxmax()]
print("Question:", longest["question"])
print("Answer length:", longest["answer_length"])
print("Answer preview:", longest["answer"][:1000])