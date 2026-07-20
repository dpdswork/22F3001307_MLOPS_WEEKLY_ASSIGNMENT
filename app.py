import os

import mlflow
import pandas as pd
from fastapi import FastAPI
from mlflow.tracking import MlflowClient
from pydantic import BaseModel

# --------------------------------------------------
# MLflow Configuration
# --------------------------------------------------
TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{os.path.abspath('mlflow.db')}"
)

mlflow.set_tracking_uri(TRACKING_URI)

client = MlflowClient()

latest_version = client.get_latest_versions("IrisClassifier")[0]

model_uri = f"models:/IrisClassifier/{latest_version.version}"

print(f"Loading model: {model_uri}")

model = mlflow.pyfunc.load_model(model_uri)

# --------------------------------------------------
# FastAPI
# --------------------------------------------------
app = FastAPI(
    title="IRIS Prediction API",
    version="1.0"
)


class IrisRequest(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.get("/")
def home():
    return {
        "message": "IRIS Prediction API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/predict")
def predict(request: IrisRequest):

    df = pd.DataFrame([{
        "sepal_length": request.sepal_length,
        "sepal_width": request.sepal_width,
        "petal_length": request.petal_length,
        "petal_width": request.petal_width,
    }])

    prediction = model.predict(df)

    return {
        "prediction": prediction.tolist()[0]
    }
