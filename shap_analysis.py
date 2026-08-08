import os

import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


DATA_FILE = "iris_with_location.csv"
OUTPUT_DIR = "shap_plots"

FEATURES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]

TARGET = "species"


# --------------------------------------------------
# Load dataset
# --------------------------------------------------

df = pd.read_csv(DATA_FILE)

X = df[FEATURES]
y = df[TARGET]


# --------------------------------------------------
# Train/test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)


# --------------------------------------------------
# Train Decision Tree
#
# location is intentionally NOT included.
# --------------------------------------------------

model = DecisionTreeClassifier(
    random_state=42,
    max_depth=4,
)

model.fit(X_train, y_train)


# --------------------------------------------------
# Create SHAP full-dataset explanation
#
# The explainer explains predictions for ALL
# observations in the dataset, not just X_test.
# --------------------------------------------------

explainer = shap.Explainer(model, X)

shap_values = explainer(X)


# --------------------------------------------------
# Create output directory
# --------------------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# Display class information
# --------------------------------------------------

print("\nModel classes:")
print(model.classes_)

print("\nSHAP explanation shape:")
print(shap_values.shape)


# --------------------------------------------------
# Generate summary plot for each class
# --------------------------------------------------

for class_index, class_name in enumerate(model.classes_):

    print(f"\nGenerating SHAP summary plot for {class_name}...")

    plt.figure()

    shap.summary_plot(
        shap_values[:, :, class_index],
        X,
        show=False,
    )

    plt.title(f"SHAP Summary Plot - {class_name}")

    output_file = os.path.join(
        OUTPUT_DIR,
        f"shap_summary_{class_name}.png",
    )

    plt.tight_layout()
    plt.savefig(output_file, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_file}")


print("\nAll SHAP summary plots generated successfully.")
