# MLOps Weekly Assignment – Week 3 (AI-generated)

## Overview

This assignment demonstrates the integration of **Feast Feature Store** into an existing IRIS machine learning pipeline. The objective was to replace direct access to the dataset with feature retrieval through Feast while maintaining consistency between training and inference.

The implementation uses:

* **Feast 0.64.0**
* **Python 3.12**
* **Google Compute Engine VM**
* **SQLite** as the local online and registry backend
* **IRIS dataset**

---

# Rough project Structure

```text
22F3001307_MLOPS_WEEKLY_ASSIGNMENT/
│
├── feature_repo/
│   ├── feature_repo/
│   │   ├── data/
│   │   ├── feature_definitions.py
│   │   ├── feature_store.yaml
│   │   └── __init__.py
│   │
│   └── README.md
│
├── iris.csv
├── iris_feast.csv
├── prepare_feast_data.py
├── train.py
├── predict.py
├── requirements.txt
└── models/
```

---

# Tasks Completed

## 1. Feast Repository Setup

A Feast feature repository was initialized and configured using the local provider.

The repository contains:

* Feature definitions
* Feature store configuration
* Local registry
* SQLite online store

The feature repository follows the standard Feast directory structure.

---

## 2. Preparation of Feast Dataset

The original IRIS dataset was transformed into a Feast-compatible dataset.

Additional columns were created:

* `iris_id`
* `event_timestamp`
* `created_timestamp`

### Dataset Schema

| Column            | Description                                                 |
| ----------------- | ----------------------------------------------------------- |
| iris_id           | Unique identifier for each iris sample                      |
| event_timestamp   | Timestamp representing when the feature values became valid |
| created_timestamp | Timestamp representing when the record was created          |
| sepal_length      | Sepal length                                                |
| sepal_width       | Sepal width                                                 |
| petal_length      | Petal length                                                |
| petal_width       | Petal width                                                 |
| species           | Iris class label                                            |

The transformed dataset was saved as:

```text
iris_feast.csv
```

---

## 3. Entity Definition

A Feast entity was created to uniquely identify each iris sample.

```python
iris = Entity(
    name="iris",
    join_keys=["iris_id"],
)
```

The entity acts as the primary key for retrieving feature values.

---

## 4. Data Source

A FileSource was configured to point to the Feast-compatible dataset.

The data source specifies:

* CSV file location
* Event timestamp column
* Created timestamp column

---

## 5. Feature View

A Feature View named **iris_features** was created.

The Feature View contains the numerical IRIS features:

* sepal_length
* sepal_width
* petal_length
* petal_width

The label (`species`) was intentionally excluded from the Feature View since it is used as the prediction target rather than an input feature.

---

## 6. Feature Registration

Feature definitions were registered with Feast using:

```bash
feast apply
```

This created:

* Entity
* Feature View
* Registry metadata
* SQLite online store tables

---

## 7. Feature Materialization

Feature values were materialized into the online store using:

```bash
feast materialize-incremental <current_timestamp>
```

This populated the SQLite online store with the latest feature values.

Materialization was verified by successfully retrieving online features.

---

## 8. Online Feature Retrieval

Feature retrieval was tested using:

```python
store.get_online_features(...)
```

Features for a given `iris_id` were successfully fetched from the SQLite online store.

Example output:

```python
{
    "iris_id": [1001],
    "sepal_length": [5.1],
    "sepal_width": [3.5],
    "petal_length": [1.4],
    "petal_width": [0.2]
}
```

This confirmed that online serving through Feast was functioning correctly.

---

## 9. Offline Feature Retrieval

Historical features were retrieved using:

```python
store.get_historical_features(...)
```

Instead of reading directly from `iris.csv`, the training pipeline now obtains feature values from the Feast offline store.

This ensures:

* Consistent feature definitions
* Point-in-time correctness
* Elimination of training-serving skew

---

## 10. Model Training

The training pipeline was modified to retrieve features from Feast rather than directly reading the dataset.

Training steps included:

1. Retrieve historical features from Feast.
2. Separate features and labels.
3. Train a Random Forest classifier.
4. Save the trained model.

The trained model is stored in the `models/` directory.

---

## 11. Real-Time Inference

A prediction pipeline was created to simulate online inference.

Steps:

1. Accept an `iris_id`.
2. Retrieve feature values from Feast's online store.
3. Load the trained model.
4. Predict the Iris species.

Predictions obtained using Feast were verified to be consistent with predictions obtained directly from the dataset.

---

# Benefits of Using Feast

Integrating Feast into the machine learning pipeline provides several advantages:

* Single source of truth for feature definitions
* Consistent features during training and inference
* Prevention of training-serving skew
* Reusable feature engineering across projects
* Simplified feature management
* Support for both online and offline feature retrieval
* Improved maintainability of ML pipelines

---

# How to Run

### Install dependencies

```bash
pip install -r requirements.txt
```

### Register features

```bash
cd feature_repo/feature_repo

feast apply
```

### Materialize features

```bash
feast materialize-incremental $(date -u +"%Y-%m-%dT%H:%M:%S")
```

### Train model

```bash
python train.py
```

### Perform prediction

```bash
python predict.py
```

---

# Conclusion

This assignment successfully integrates Feast Feature Store into an existing IRIS machine learning pipeline. Feature engineering is centralized within Feast, ensuring consistent feature computation during both training and inference. Historical feature retrieval, online serving, and model prediction were successfully demonstrated using the local Feast infrastructure.
