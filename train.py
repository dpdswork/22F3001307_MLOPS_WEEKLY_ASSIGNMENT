import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)


DATA_FILE = "iris_with_location.csv"

FEATURES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]

TARGET = "species"
SENSITIVE_ATTRIBUTE = "location"


# Load dataset
df = pd.read_csv(DATA_FILE)

print("Dataset shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

# --------------------------------------------------
# IMPORTANT:
# location is NOT included in FEATURES.
# It is retained only for fairness analysis.
# --------------------------------------------------

X = df[FEATURES]
y = df[TARGET]
location = df[SENSITIVE_ATTRIBUTE]

# Train/test split
X_train, X_test, y_train, y_test, location_train, location_test = (
    train_test_split(
        X,
        y,
        location,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
)

# Decision Tree classifier
model = DecisionTreeClassifier(
    random_state=42,
    max_depth=4,
)

# Train using ONLY the four original Iris features
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0,
)
recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0,
)
f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0,
)

print("\nModel Performance")
print("-----------------")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nSensitive attribute distribution in test set:")
print(location_test.value_counts().sort_index())

print("\nFeatures used for training:")
print(FEATURES)

print("\nSensitive attribute excluded from training:")
print(SENSITIVE_ATTRIBUTE)
