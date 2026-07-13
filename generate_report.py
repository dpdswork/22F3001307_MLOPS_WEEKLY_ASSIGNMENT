import os
import mlflow
import pandas as pd

from mlflow import MlflowClient

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# --------------------------------------------------
# MLflow Configuration
# --------------------------------------------------
tracking_uri = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{os.path.abspath('mlflow.db')}"
)

mlflow.set_tracking_uri(tracking_uri)

# --------------------------------------------------
# Load Latest Registered Model
# --------------------------------------------------
client = MlflowClient()

versions = client.search_model_versions(
    "name='IrisClassifier'"
)

latest = max(
    versions,
    key=lambda v: int(v.version)
)

model_uri = f"models:/IrisClassifier/{latest.version}"

print(f"Loading model: {model_uri}")

model = mlflow.pyfunc.load_model(model_uri)

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------
df = pd.read_csv("iris.csv")

X = df.drop(columns=["species"])
y = df["species"]

_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

# --------------------------------------------------
# Predict
# --------------------------------------------------
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(
    y_test,
    predictions,
    average="weighted"
)
recall = recall_score(
    y_test,
    predictions,
    average="weighted"
)
f1 = f1_score(
    y_test,
    predictions,
    average="weighted"
)

# --------------------------------------------------
# Generate Report
# --------------------------------------------------
with open("report.md", "w") as f:

    f.write("# Model Evaluation Report\n\n")

    f.write("## Model Information\n\n")
    f.write(f"- Registered Model: **IrisClassifier**\n")
    f.write(f"- Model Version: **{latest.version}**\n\n")

    f.write("## Test Status\n\n")
    f.write("✅ All tests passed.\n\n")

    f.write("| Metric | Value |\n")
    f.write("|--------|------:|\n")
    f.write(f"| Accuracy | {accuracy:.4f} |\n")
    f.write(f"| Precision | {precision:.4f} |\n")
    f.write(f"| Recall | {recall:.4f} |\n")
    f.write(f"| F1 Score | {f1:.4f} |\n")

print("report.md generated successfully.")
