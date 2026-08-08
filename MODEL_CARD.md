# Model Card: IRIS Classifier

## 1. Model Overview

The IRIS classifier is a Decision Tree classification model trained to classify
Iris flowers into one of three species:

- Iris setosa
- Iris versicolor
- Iris virginica

The model uses four numerical flower measurements as predictive features:

- sepal_length
- sepal_width
- petal_length
- petal_width

A `location` attribute was added to the dataset as a sensitive group identifier
for fairness analysis. The location attribute takes values 0 or 1 and was
randomly assigned to each sample.

**Important:** `location` was not used as a model training feature. It is used
only for fairness auditing.

---

## 2. Intended Use

The model is intended for educational and demonstration purposes.

It demonstrates:

- Multiclass classification using a Decision Tree.
- Fairness auditing using Fairlearn.
- Model explainability using SHAP.
- Data drift detection using Evidently.
- Basic practices for responsible ML model development and monitoring.

The model is not intended for real-world medical, commercial, or other
high-stakes decision-making.

---

## 3. Training Data

The model was trained using the IRIS dataset.

The original dataset contains measurements of Iris flowers:

- sepal length
- sepal width
- petal length
- petal width

The target variable is the Iris species.

For this assignment, a `location` column was added by randomly assigning each
sample to either group 0 or group 1.

The location attribute was deliberately excluded from model training because
it is a sensitive attribute used for fairness analysis rather than prediction.

The data was split into training and test sets using a fixed random seed of 42,
with stratification by the target class.

---

## 4. Model Architecture

The classifier is a Decision Tree implemented using scikit-learn.

Model configuration:

- Algorithm: Decision Tree Classifier
- Maximum depth: 4
- Random state: 42
- Number of predictive features: 4
- Sensitive attribute: location
- Number of output classes: 3

The model was trained only on the four original Iris features.

---

## 5. Overall Performance

Performance was evaluated on the held-out test dataset.

| Metric | Overall |
|---|---:|
| Accuracy | 0.9333 |
| Precision | 0.9333 |
| Recall | 0.9333 |
| F1 Score | 0.9333 |

Precision, recall, and F1 score were calculated using weighted averaging because
the Iris classification problem contains three classes.

---

## 6. Performance by Location Group

Fairness was evaluated using Fairlearn's `MetricFrame`, with `location` as the
sensitive attribute.

| Location Group | Accuracy | Precision | Recall |
|---|---:|---:|---:|
| 0 | 0.928571 | 0.942857 | 0.928571 |
| 1 | 0.937500 | 0.953125 | 0.937500 |

The differences between the two groups were also examined.

| Metric | Absolute Difference |
|---|---:|
| Accuracy | 0.008929 |
| Precision | 0.010268 |
| Recall | 0.008929 |

Because the location attribute was randomly assigned and was not used as a
training feature, the two groups are expected to have broadly similar
performance.

The fairness audit did not show a substantial performance disparity between
the two randomly assigned location groups.

---

## 7. Explainability

SHAP was used to explain the Decision Tree predictions.

SHAP summary plots were generated for all three Iris classes:

- Setosa
- Versicolor
- Virginica

For the Virginica class, petal length and petal width were the most influential
features in the generated SHAP summary plot.

Higher values of these petal measurements generally pushed the model toward
predicting Virginica, while lower values generally pushed predictions away
from Virginica.

SHAP values explain the model's behavior and should not be interpreted as
evidence of causal relationships.

---

## 8. Data Drift Monitoring

Evidently was used to compare the original training data with simulated
production data.

Production data was created by shifting the `petal_length` feature by +1.5,
while leaving the other three features unchanged.

The Evidently report detected drift in:

- `petal_length`

No drift was detected in:

- `sepal_length`
- `sepal_width`
- `petal_width`

The drift analysis demonstrates that changes in production feature
distributions should be monitored because a deployed model may encounter data
that differs from the distribution on which it was trained.

Detection of data drift does not by itself prove that model performance has
degraded. Model performance should be evaluated separately.

---

## 9. Fairness Considerations

The `location` attribute was introduced specifically as a sensitive attribute
for fairness auditing.

It was not used as a predictive feature.

Fairlearn's `MetricFrame` was used to compare accuracy, precision, and recall
between location groups 0 and 1.

Since location was randomly assigned, the experiment is expected to produce
similar performance across the two groups.

However, this experiment has an important limitation: random assignment of
location does not represent the complexity of real-world sensitive attributes.
In real applications, sensitive attributes may be correlated with other
features, historical processes, or social factors.

Therefore, similar performance in this experiment should not be interpreted
as proof that the model would be fair in a real-world deployment.

---

## 10. Known Limitations

1. **Small dataset:** The IRIS dataset is small and may not represent the
   variability encountered in real-world data.

2. **Educational dataset:** The model is intended for learning and
   demonstration rather than production use.

3. **Random sensitive attribute:** The `location` attribute was randomly
   assigned and therefore does not represent a real-world protected or
   sensitive characteristic.

4. **Limited fairness analysis:** Only accuracy, precision, and recall were
   evaluated by location group. Other fairness measures may be required for
   real applications.

5. **Distribution shift:** The drift experiment artificially shifts
   `petal_length` and therefore does not represent all forms of production
   drift.

6. **Model explainability:** SHAP explains model behavior but does not establish
   causal relationships between features and predictions.

7. **No production validation:** The model has not been evaluated in a
   real-world deployment environment.

---

## 11. Monitoring Recommendations

If this model were deployed, the following should be monitored:

- Feature distributions for data drift.
- Model prediction distributions.
- Model accuracy and other performance metrics when ground-truth labels
  become available.
- Performance across relevant demographic or sensitive groups.
- Changes in the relationship between features and target outcomes.
- Significant changes in the data distribution that could affect model
  reliability.

If substantial drift or fairness disparities are detected, the model should be
investigated before continuing to rely on its predictions.

---

## 12. Summary

The IRIS Decision Tree classifier demonstrates a basic responsible ML workflow:

1. Train a classifier without using the sensitive `location` attribute.
2. Audit performance across location groups using Fairlearn.
3. Explain model predictions using SHAP.
4. Monitor feature distributions for data drift using Evidently.
5. Document intended use, limitations, fairness considerations, and monitoring
   requirements.

The model performs well on the IRIS dataset, and the fairness audit is expected
to show similar performance across the randomly assigned location groups.
However, these results should not be generalized to real-world deployment
without additional validation and monitoring.
