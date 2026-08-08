import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
)

from fairlearn.metrics import MetricFrame


DATA_FILE = "iris_with_location.csv"

FEATURES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]

TARGET = "species"
SENSITIVE_ATTRIBUTE = "location"


# --------------------------------------------------
# Load dataset
# --------------------------------------------------

df = pd.read_csv(DATA_FILE)

X = df[FEATURES]
y = df[TARGET]
location = df[SENSITIVE_ATTRIBUTE]


# --------------------------------------------------
# Train/test split
#
# location is carried along for fairness analysis,
# but is NOT included in X.
# --------------------------------------------------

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


# --------------------------------------------------
# Train Decision Tree
# --------------------------------------------------

model = DecisionTreeClassifier(
    random_state=42,
    max_depth=4,
)

model.fit(X_train, y_train)


# --------------------------------------------------
# Generate predictions
# --------------------------------------------------

y_pred = model.predict(X_test)


# --------------------------------------------------
# Define fairness metrics
# --------------------------------------------------

metrics = {
    "accuracy": accuracy_score,
    "precision": lambda y_true, y_pred: precision_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    ),
    "recall": lambda y_true, y_pred: recall_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    ),
}


# --------------------------------------------------
# Fairlearn MetricFrame
# --------------------------------------------------

metric_frame = MetricFrame(
    metrics=metrics,
    y_true=y_test,
    y_pred=y_pred,
    sensitive_features=location_test,
)


# --------------------------------------------------
# Display results
# --------------------------------------------------

print("\n========================================")
print("FAIRNESS AUDIT USING FAIRLEARN")
print("========================================")

print("\nOverall metrics:")
print(metric_frame.overall)

print("\nMetrics by location:")
print(metric_frame.by_group)

print("\nMetric differences between groups:")
print(metric_frame.difference())

print("\nMetric ratios between groups:")
print(metric_frame.ratio())


# --------------------------------------------------
# Explicit comparison
# --------------------------------------------------

print("\n========================================")
print("GROUP COMPARISON")
print("========================================")

for metric in metrics:
    group_0 = metric_frame.by_group.loc[0, metric]
    group_1 = metric_frame.by_group.loc[1, metric]

    difference = abs(group_0 - group_1)

    print(f"\n{metric.capitalize()}:")
    print(f"  Location 0: {group_0:.4f}")
    print(f"  Location 1: {group_1:.4f}")
    print(f"  Absolute gap: {difference:.4f}")
