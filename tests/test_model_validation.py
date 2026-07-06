import joblib
import pytest
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score


@pytest.fixture(scope="module")
def model():
    assert Path("model.pkl").exists()
    return joblib.load("model.pkl")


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

def evaluate_model(model, X_test, y_test):
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
    )

    predictions = model.predict(X_test)

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test,
            predictions,
            average="weighted"
        ),
        "recall": recall_score(
            y_test,
            predictions,
            average="weighted"
        ),
        "f1": f1_score(
            y_test,
            predictions,
            average="weighted"
        ),
    }

def test_model_accuracy(model, evaluation_data):

    X_test, y_test = evaluation_data

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    assert accuracy >= 0.90


def test_model_precision(model, evaluation_data):

    X_test, y_test = evaluation_data

    predictions = model.predict(X_test)

    precision = precision_score(
        y_test,
        predictions,
        average="weighted"
    )

    assert precision >= 0.90


def test_model_recall(model, evaluation_data):

    X_test, y_test = evaluation_data

    predictions = model.predict(X_test)

    recall = recall_score(
        y_test,
        predictions,
        average="weighted"
    )

    assert recall >= 0.90


def test_model_f1(model, evaluation_data):

    X_test, y_test = evaluation_data

    predictions = model.predict(X_test)

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted"
    )

    assert f1 >= 0.90
