import os

import mlflow
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split


# ----------------------------
# MLflow
# ----------------------------

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("IRIS Poisoning Experiment")


# ----------------------------
# Dataset paths
# ----------------------------

datasets = {
    "0": "iris.csv",
    "5": "poisoned_data/iris_5.csv",
    "10": "poisoned_data/iris_10.csv",
    "50": "poisoned_data/iris_50.csv",
}


for poisoning_level, dataset_path in datasets.items():

    print(f"\nTraining with {poisoning_level}% poisoned data")

    df = pd.read_csv(dataset_path)

    X = df.drop(columns=["species"])
    y = df["species"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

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

    with mlflow.start_run(
        run_name=f"{poisoning_level}_percent_poison"
    ):

        mlflow.log_param(
            "poisoning_level",
            poisoning_level
        )

        mlflow.log_metric(
            "accuracy",
            accuracy,
        )

        mlflow.log_metric(
            "precision",
            precision,
        )

        mlflow.log_metric(
            "recall",
            recall,
        )

        mlflow.log_metric(
            "f1_score",
            f1,
        )

        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
        )

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

print("\nCompleted.")
