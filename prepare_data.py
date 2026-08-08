import pandas as pd
import numpy as np

INPUT_FILE = "iris.csv"
OUTPUT_FILE = "iris_with_location.csv"

# Load original dataset
df = pd.read_csv(INPUT_FILE)

# Use a fixed seed so the assignment is reproducible
np.random.seed(42)

# Randomly assign each sample to location 0 or 1
df["location"] = np.random.randint(0, 2, size=len(df))

# Save the modified dataset
df.to_csv(OUTPUT_FILE, index=False)

print("Dataset created successfully.")
print(f"Saved to: {OUTPUT_FILE}")
print("\nLocation distribution:")
print(df["location"].value_counts().sort_index())

print("\nDataset columns:")
print(df.columns.tolist())
