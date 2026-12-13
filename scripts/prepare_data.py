"""Step 1: prepare the toxoplasma dataset for the LLM.

Put this file in ~/Toxoplasma_Vickel/scripts/ and the CSV in ~/Toxoplasma_Vickel/data/,
then run:  python scripts/prepare_data.py
"""
import pandas as pd

IN_FILE = "data/Toxo sheets - cleanedData.csv"
OUT_FILE = "data/clean_186.csv"

df = pd.read_csv(IN_FILE)
print("Loaded:", df.shape)

# 1. Give every person an ID so we can track them without names.
df.insert(0, "pid", [f"P{i:03d}" for i in range(1, len(df) + 1)])

# 2. Drop the one borderline row (serostatus = 2) -> 186 people, like the predecessor paper.
df = df[df["serostatus"] != 2].copy()

# 3. Drop free-text columns (hard to use, and job text could identify someone).
df = df.drop(columns=["job", "healthcare_access"])

# 4. Flag values that look like typos, so you can check them in the raw file.
checks = {
    "freq_tooth_loss_extraction": 10,
    "freq_mouth_ulcer_3_months": 10,
    "num_cats": 10,
}
for col, limit in checks.items():
    odd = df.loc[df[col] > limit, ["pid", col]]
    if len(odd):
        print(f"\nCheck {col} (> {limit}):")
        print(odd.to_string(index=False))

# 5. Keep titer in the file for reference, but it must NEVER be shown to the AI.
print("\nClass counts:")
print(df["serostatus"].value_counts().rename({1: "positive", 0: "negative"}))

df.to_csv(OUT_FILE, index=False)
print(f"\nSaved {len(df)} rows to {OUT_FILE}")
