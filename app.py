from fastapi import FastAPI
from pydantic import BaseModel
import mlflow.pyfunc
import pandas as pd

# --------------------------------------------------
# Load bundled MLflow model
# --------------------------------------------------

MODEL_PATH = "/app/model"

print(f"Loading model from {MODEL_PATH}")

model = mlflow.pyfunc.load_model(MODEL_PATH)

# --------------------------------------------------
# FastAPI
# --------------------------------------------------

app = FastAPI(
    title="Iris Classification API",
    version="1.0"
)


class IrisRequest(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.get("/")
def home():
    return {"message": "Iris API is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(data: IrisRequest):

    df = pd.DataFrame([{
        "sepal_length": data.sepal_length,
        "sepal_width": data.sepal_width,
        "petal_length": data.petal_length,
        "petal_width": data.petal_width
    }])

    prediction = model.predict(df)

    return {
        "prediction": prediction.tolist()
    }
