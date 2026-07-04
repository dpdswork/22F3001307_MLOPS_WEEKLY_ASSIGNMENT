# train.py
import os
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

# 1. Load the dataset (Expects 'iris.csv' in the same folder)
DATA_FILE = "iris.csv"

# if not os.path.exists(DATA_FILE):
#     print(f"'{DATA_FILE}' not found! Creating a default one from sklearn...")
#     iris = load_iris()
#     df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
#     df['target'] = iris.target
#     df.to_csv(DATA_FILE, index=False)

# Read the local data
df = pd.read_csv(DATA_FILE)
X = df.drop(columns=['species'])
y = df['species']

# 2. Split and Train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# 3. Save the model artifact
ARTIFACT_NAME = "model.pkl"
joblib.dump(model, ARTIFACT_NAME)
print(f"Training complete! Model saved as '{ARTIFACT_NAME}'")
print(f"Dataset rows used: {len(df)}")
