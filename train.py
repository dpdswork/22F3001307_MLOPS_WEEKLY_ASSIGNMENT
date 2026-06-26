import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def main():

    # Load dataset
    df = pd.read_csv("iris.csv")

    X = df.drop("species", axis=1)
    y = df["species"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Train model
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Evaluate
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"Accuracy : {accuracy:.4f}")

    # Save model
    os.makedirs("../models", exist_ok=True)

    joblib.dump(model, "../models/iris_model.pkl")

    print("Model saved successfully.")


if __name__ == "__main__":
    main()
