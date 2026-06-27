import pandas as pd

# Read CSV
df = pd.read_csv(
    "iris_feast.csv",
    parse_dates=["event_timestamp", "created_timestamp"],
)

# Save as Parquet
df.to_parquet(
    "iris_feast.parquet",
    index=False,
)

print("Created iris_feast.parquet")
