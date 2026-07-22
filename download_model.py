import os
import shutil
import mlflow
from mlflow.tracking import MlflowClient
from mlflow.artifacts import download_artifacts

# Connect to MLflow
tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
mlflow.set_tracking_uri(tracking_uri)

client = MlflowClient()

# Get latest registered version
latest = client.get_latest_versions("IrisClassifier")[0]

print(f"Model Version : {latest.version}")
print(f"Model Source  : {latest.source}")

# Remove old model directory if it exists
if os.path.exists("model"):
    shutil.rmtree("model")

# Download model artifacts directly from the registered model source
download_artifacts(
    artifact_uri=latest.source,
    dst_path="."
)

# The downloaded folder name will be "best_model"
os.rename("best_model", "model")

print("Model downloaded successfully.")
