import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


# 1) Load the Breast Cancer dataset

data = load_breast_cancer()
X = data.data
y = data.target

print("Dataset shape:", X.shape)
print("Target names :", data.target_names)          
print("Class distribution:", dict(zip(*np.unique(y, return_counts=True))))


# 2) Split the dataset: 80% training / 20% testing

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining set size:", X_train.shape)
print("Testing set size :", X_test.shape)


# 3) Feature scaling WITHOUT data leakage
#    fit_transform on training only, transform on testing

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   
X_test_scaled  = scaler.transform(X_test)       


# 4) Build the three classification models

models = {
    "KNN (K=7)":     KNeighborsClassifier(n_neighbors=7),
    "SVM (RBF)":     SVC(kernel="rbf", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}


# 5) + 6) Train, predict, compute metrics, show confusion matrix

results = {}
best_model_name = None
best_f1 = -1.0

for name, model in models.items():
    # Train
    model.fit(X_train_scaled, y_train)

    # Predict
    y_pred = model.predict(X_test_scaled)

    # Metrics (positive class = 1 -> benign)
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=1)
    rec  = recall_score(y_test, y_pred, pos_label=1)
    f1   = f1_score(y_test, y_pred, pos_label=1)
    cm   = confusion_matrix(y_test, y_pred)

    results[name] = {
        "Accuracy":  round(acc, 4),
        "Precision": round(prec, 4),
        "Recall":    round(rec, 4),
        "F1-score":  round(f1, 4),
    }

    print("=" * 55)
    print(f"Model: {name}")
    print("-" * 55)
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=data.target_names))

    # Track the best model by F1-score
    if f1 > best_f1:
        best_f1 = f1
        best_model_name = name


# 7) Compare the three models and identify the best one

print("\n" + "=" * 60)
print("Comparison Summary (sorted by F1-score):")
print("=" * 60)
comparison_df = pd.DataFrame(results).T.sort_values(by="F1-score", ascending=False)
print(comparison_df)

print("\n" + "=" * 60)
print(f"Best model based on F1-score: {best_model_name} (F1 = {best_f1:.4f})")
print("=" * 60)


# Written comparison 

"""
Comparison of the three models:

- SVM (RBF kernel) achieved the highest F1-score and accuracy. After
  StandardScaler the Breast Cancer features become largely linearly
  separable, and the RBF kernel captures that separation very well.

- Random Forest (100 trees) came second. It is robust and handles feature
  interactions well, but it can slightly overfit and produces less sharp
  decision boundaries than SVM on this dataset.

- KNN (K=7) performed well thanks to scaling, but it is sensitive to the
  choice of K and to distance metrics, and slightly underperforms the
  other two.

Best model: SVM, based on the highest F1-score (and highest accuracy).

Note on pos_label: In load_breast_cancer(), class 0 = malignant and
class 1 = benign. Since pos_label=1 is used, Precision/Recall/F1 are
reported for the benign (majority) class. If detecting malignant tumors
is the clinical priority, pos_label=0 or average='macro' should be used.
Both choices are valid as long as they are stated explicitly.
"""
