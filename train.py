import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------
DATA_FILE = "iris.csv"

df = pd.read_csv(DATA_FILE)

X = df.drop(columns=["species"])
y = df["species"]

# --------------------------------------------------
# Train/Test Split
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

# --------------------------------------------------
# Hyperparameter Search Space
# --------------------------------------------------
n_estimators_list = [10, 50, 100]
max_depth_list = [2, 5, None]

best_model = None
best_f1 = -1

print("=" * 60)
print("Starting Hyperparameter Tuning")
print("=" * 60)

# --------------------------------------------------
# Hyperparameter Tuning Loop
# --------------------------------------------------
for n_estimators in n_estimators_list:
    for max_depth in max_depth_list:

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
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

        print("\n" + "-" * 50)
        print(f"Experiment")
        print(f"n_estimators : {n_estimators}")
        print(f"max_depth    : {max_depth}")
        print(f"Accuracy     : {accuracy:.4f}")
        print(f"Precision    : {precision:.4f}")
        print(f"Recall       : {recall:.4f}")
        print(f"F1 Score     : {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_model = model

# --------------------------------------------------
# Save Best Model
# --------------------------------------------------
joblib.dump(best_model, "model.pkl")

print("\n" + "=" * 60)
print("Hyperparameter tuning complete.")
print(f"Best F1 Score : {best_f1:.4f}")
print("Best model saved as 'model.pkl'")
print("=" * 60)
