
import pandas as pd

df = pd.read_csv("data/processed/medquad_anonymized.csv")

before = len(df)

# Remove records with meaningless "Topics" answers
df = df[df["answer"].str.strip().str.lower() != "topics"]

after = len(df)

df.to_csv(
    "data/processed/medquad_anonymized.csv",
    index=False
)

print("Quality cleaning completed!")
print("Records before:", before)
print("Records removed:", before - after)
print("Records remaining:", after)
