import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Load original IRIS dataset
df = pd.read_csv("iris.csv")

# Assign unique IDs starting from 1001
df.insert(0, "iris_id", range(1001, 1001 + len(df)))

# Base timestamps
base_event_time = datetime(2025, 9, 17, 10, 40, 17)
created_time = datetime(2025, 10, 2, 10, 40, 17)

# Create timestamps
df.insert(0, "event_timestamp", [
    base_event_time + timedelta(minutes=i)
    for i in range(len(df))
])

df["created_timestamp"] = created_time

# Arrange columns to match Feast sample
df = df[
    [
        "event_timestamp",
        "iris_id",
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
        "species",
        "created_timestamp",
    ]
]

# Save Feast-ready dataset
df.to_csv("iris_feast.csv", index=False)

print(df.head())
print(f"\nCreated iris_feast.csv with {len(df)} records.")
