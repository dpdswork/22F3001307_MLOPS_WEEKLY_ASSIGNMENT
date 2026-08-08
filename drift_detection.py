import os

import pandas as pd

from sklearn.model_selection import train_test_split

from evidently import Report
from evidently.presets import DataDriftPreset


DATA_FILE = "iris_with_location.csv"
REPORT_FILE = "drift_report.html"

FEATURES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]


# --------------------------------------------------
# Load original dataset
# --------------------------------------------------

df = pd.read_csv(DATA_FILE)

X = df[FEATURES]


# --------------------------------------------------
# Recreate the same training split used previously
# --------------------------------------------------

X_train, X_test = train_test_split(
    X,
    test_size=0.2,
    random_state=42,
)


# --------------------------------------------------
# Simulate production data
#
# Shift ONLY petal_length.
# --------------------------------------------------

production_data = X_train.copy()

PETAL_LENGTH_SHIFT = 1.5

production_data["petal_length"] = (
    production_data["petal_length"] + PETAL_LENGTH_SHIFT
)


# --------------------------------------------------
# Evidently Data Drift Report
#
# X_train = reference/training data
# production_data = current/production data
# --------------------------------------------------

report = Report(
    [
        DataDriftPreset(
            columns=FEATURES,
            drift_share=0.5,
        )
    ]
)

evaluation = report.run(
    production_data,
    X_train,
)


# --------------------------------------------------
# Save interactive HTML report
# --------------------------------------------------

evaluation.save_html(REPORT_FILE)

print("\n==============================================")
print("EVIDENTLY DATA DRIFT ANALYSIS")
print("==============================================")

print(f"\nReference data: original training data")
print(f"Current data:   simulated production data")
print(f"Petal length shift: +{PETAL_LENGTH_SHIFT}")

print(f"\nReport saved to:")
print(os.path.abspath(REPORT_FILE))

print("\nOpen the HTML report in a browser to inspect:")
print("- Dataset-level drift")
print("- Drift by individual feature")
print("- Feature distributions")
print("- Drift scores and statistical results")
