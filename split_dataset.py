
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Load cleaned dataset
df = pd.read_csv("data/processed/medquad_anonymized.csv")

# Group records having the same question
groups = df["question"]

# First split: 80% training, 20% temporary
split1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, temp_idx = next(
    split1.split(df, groups=groups)
)

train_df = df.iloc[train_idx]
temp_df = df.iloc[temp_idx]

# Second split: 10% validation, 10% testing
split2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=42
)

val_idx, test_idx = next(
    split2.split(temp_df, groups=temp_df["question"])
)

val_df = temp_df.iloc[val_idx]
test_df = temp_df.iloc[test_idx]

# Save datasets
output_dir = "data/processed/"

train_df.to_csv(output_dir + "train.csv", index=False)
val_df.to_csv(output_dir + "validation.csv", index=False)
test_df.to_csv(output_dir + "test.csv", index=False)

# Display results
print("Dataset splitting completed!")
print("Training records:", len(train_df))
print("Validation records:", len(val_df))
print("Testing records:", len(test_df))
print("Total records:", len(df))

# Verify no question overlap
print("\nQuestion overlap:")
print("Train-Val:", len(set(train_df.question) & set(val_df.question)))
print("Train-Test:", len(set(train_df.question) & set(test_df.question)))
print("Val-Test:", len(set(val_df.question) & set(test_df.question)))
