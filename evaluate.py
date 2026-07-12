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
TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{os.path.abspath('mlflow.db')}"
)

mlflow.set_tracking_uri(TRACKING_URI)

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------
DATA_FILE = "iris.csv"

df = pd.read_csv(DATA_FILE)

X = df.drop(columns=["species"])
y = df["species"]

# Same split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

# --------------------------------------------------
# Get Latest Registered Model
# --------------------------------------------------
client = MlflowClient()

latest_version = client.get_latest_versions("IrisClassifier")[0]

model_uri = f"models:/IrisClassifier/{latest_version.version}"

print(f"Loading Model: {model_uri}")

# --------------------------------------------------
# Load Model
# --------------------------------------------------
model = mlflow.pyfunc.load_model(model_uri)

# --------------------------------------------------
# Predict
# --------------------------------------------------
predictions = model.predict(X_test)

# --------------------------------------------------
# Evaluate
# --------------------------------------------------
accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test,
    predictions,
    average="weighted",
)

recall = recall_score(
    y_test,
    predictions,
    average="weighted",
)

f1 = f1_score(
    y_test,
    predictions,
    average="weighted",
)

print("\nEvaluation Results")
print("-" * 40)
print(f"Model Version : {latest_version.version}")
print(f"Accuracy      : {accuracy:.4f}")
print(f"Precision     : {precision:.4f}")
print(f"Recall        : {recall:.4f}")
print(f"F1 Score      : {f1:.4f}")
