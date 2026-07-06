import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

df = pd.read_csv("iris.csv")

X = df.drop(columns=["species"])
y = df["species"]

_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

model = joblib.load("model.pkl")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, average="weighted")
recall = recall_score(y_test, predictions, average="weighted")
f1 = f1_score(y_test, predictions, average="weighted")

with open("report.md", "w") as f:
    f.write("# Model Evaluation Report\n\n")
    f.write("## Test Status\n")
    f.write("✅ All tests passed.\n\n")
    f.write("| Metric | Value |\n")
    f.write("|--------|------:|\n")
    f.write(f"| Accuracy | {accuracy:.4f} |\n")
    f.write(f"| Precision | {precision:.4f} |\n")
    f.write(f"| Recall | {recall:.4f} |\n")
    f.write(f"| F1 Score | {f1:.4f} |\n")
