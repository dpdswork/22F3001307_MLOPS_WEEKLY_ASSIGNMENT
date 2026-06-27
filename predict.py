import joblib
import pandas as pd

from feast import FeatureStore


# -----------------------------
# Load trained model
# -----------------------------
model = joblib.load("models/iris_model.pkl")


# -----------------------------
# Connect to Feast
# -----------------------------
store = FeatureStore(
    repo_path="feature_repo/feature_repo"
)


# -----------------------------
# Sample IDs for inference
# -----------------------------
sample_ids = [1001, 1002, 1003]


# -----------------------------
# Retrieve features from Feast
# -----------------------------
online_features = store.get_online_features(
    features=[
        "iris_features:sepal_length",
        "iris_features:sepal_width",
        "iris_features:petal_length",
        "iris_features:petal_width",
    ],
    entity_rows=[
        {"iris_id": sid}
        for sid in sample_ids
    ],
).to_df()

print("\nFeatures retrieved from Feast:\n")
print(online_features)


# -----------------------------
# Predict using Feast features
# -----------------------------
X_online = online_features[
    [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]
]

predictions_online = model.predict(X_online)

print("\nPredictions using Feast Online Store:\n")

for sid, pred in zip(sample_ids, predictions_online):
    print(f"Iris ID {sid}: {pred}")


# -----------------------------
# Compare with raw dataset
# -----------------------------
raw_df = pd.read_parquet("iris_feast.parquet")

raw_df = raw_df[
    raw_df["iris_id"].isin(sample_ids)
]

X_raw = raw_df[
    [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]
]

predictions_raw = model.predict(X_raw)

print("\nPredictions using raw dataset:\n")

for sid, pred in zip(sample_ids, predictions_raw):
    print(f"Iris ID {sid}: {pred}")


# -----------------------------
# Verify consistency
# -----------------------------
print("\nConsistency Check\n")

for sid, p1, p2 in zip(
    sample_ids,
    predictions_online,
    predictions_raw,
):
    print(
        f"{sid}: "
        f"Online={p1} | "
        f"Raw={p2} | "
        f"Match={p1==p2}"
    )
