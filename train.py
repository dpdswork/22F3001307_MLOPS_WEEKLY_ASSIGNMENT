import os
import joblib
import pandas as pd

from feast import FeatureStore

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


# -----------------------------
# Connect to Feast repository
# -----------------------------
store = FeatureStore(
    repo_path="feature_repo/feature_repo"
)

# -----------------------------
# Entity dataframe
# -----------------------------
entity_df = pd.read_parquet("iris_feast.parquet")[
    ["iris_id", "event_timestamp"]
]

# -----------------------------
# Retrieve historical features
# -----------------------------
training_df = store.get_historical_features(
    entity_df=entity_df,
    features=[
        "iris_features:sepal_length",
        "iris_features:sepal_width",
        "iris_features:petal_length",
        "iris_features:petal_width",
    ],
).to_df()

# -----------------------------
# Add labels
# -----------------------------
labels = pd.read_parquet("iris_feast.parquet")[
    ["iris_id", "species"]
]

training_df = training_df.merge(
    labels,
    on="iris_id",
)

# -----------------------------
# Prepare training data
# -----------------------------
X = training_df[
    [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]
]

y = training_df["species"]

# -----------------------------
# Train/Test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# -----------------------------
# Train model
# -----------------------------
model = RandomForestClassifier(
    random_state=42,
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions,
)

print(f"Accuracy : {accuracy:.4f}")

# -----------------------------
# Save model
# -----------------------------
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/iris_model.pkl",
)

print("Model saved.")
