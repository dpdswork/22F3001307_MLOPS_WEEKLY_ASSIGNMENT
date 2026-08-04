import os
import random

import numpy as np
import pandas as pd

# -------------------------
# Configuration
# -------------------------

RANDOM_SEED = 42
INPUT_FILE = "iris.csv"
OUTPUT_DIR = "poisoned_data"

FEATURE_COLUMNS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]

LABEL_COLUMN = "species"

POISON_LEVELS = [5, 10, 50]

# -------------------------

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

df = pd.read_csv(INPUT_FILE)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Calculate realistic feature ranges from clean data
feature_ranges = {}

for col in FEATURE_COLUMNS:
    feature_ranges[col] = (
        df[col].min(),
        df[col].max(),
    )

labels = df[LABEL_COLUMN].unique()


def poison_dataset(dataframe, poison_percent):
    poisoned = dataframe.copy()

    n_samples = len(poisoned)
    n_poison = int((poison_percent / 100) * n_samples)

    poisoned_indices = np.random.choice(
        poisoned.index,
        size=n_poison,
        replace=False,
    )

    for idx in poisoned_indices:

        # Replace all feature values with random values
        for feature in FEATURE_COLUMNS:
            low, high = feature_ranges[feature]
            poisoned.loc[idx, feature] = np.random.uniform(low, high)

        # Assign random label
        poisoned.loc[idx, LABEL_COLUMN] = np.random.choice(labels)

    return poisoned


for level in POISON_LEVELS:

    poisoned_df = poison_dataset(df, level)

    output_path = os.path.join(
        OUTPUT_DIR,
        f"iris_{level}.csv",
    )

    poisoned_df.to_csv(output_path, index=False)

    print(
        f"Created {output_path} "
        f"({level}% poisoned)"
    )

print("Done.")
