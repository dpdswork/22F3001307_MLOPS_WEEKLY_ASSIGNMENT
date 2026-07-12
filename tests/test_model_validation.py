import os
import mlflow
import pytest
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
# Load latest registered model from MLflow Registry
# --------------------------------------------------
@pytest.fixture(scope="module")
def model():

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        f"sqlite:///{os.path.abspath('mlflow.db')}"
    )

    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient()

    versions = client.search_model_versions(
        "name='IrisClassifier'"
    )

    latest = max(
        versions,
        key=lambda v: int(v.version)
    )

    model_uri = f"models:/IrisClassifier/{latest.version}"

    print(f"\nLoading model: {model_uri}")

    return mlflow.pyfunc.load_model(model_uri)


# --------------------------------------------------
# Load evaluation dataset
# --------------------------------------------------
@pytest.fixture(scope="module")
def evaluation_data():

    df = pd.read_csv("iris.csv")

    X = df.drop(columns=["species"])
    y = df["species"]

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    return X_test, y_test


# --------------------------------------------------
# Accuracy
# --------------------------------------------------
def test_model_accuracy(model, evaluation_data):

    X_test, y_test = evaluation_data

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    assert accuracy >= 0.90


# --------------------------------------------------
# Precision
# --------------------------------------------------
def test_model_precision(model, evaluation_data):

    X_test, y_test = evaluation_data

    predictions = model.predict(X_test)

    precision = precision_score(
        y_test,
        predictions,
        average="weighted"
    )

    assert precision >= 0.90


# --------------------------------------------------
# Recall
# --------------------------------------------------
def test_model_recall(model, evaluation_data):

    X_test, y_test = evaluation_data

    predictions = model.predict(X_test)

    recall = recall_score(
        y_test,
        predictions,
        average="weighted"
    )

    assert recall >= 0.90


# --------------------------------------------------
# F1 Score
# --------------------------------------------------
def test_model_f1(model, evaluation_data):

    X_test, y_test = evaluation_data

    predictions = model.predict(X_test)

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted"
    )

    assert f1 >= 0.90
