from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, train_test_split

# 1) Load the Iris dataset
iris = load_iris()
X, y = iris.data, iris.target

# 2) Split the dataset into training and testing sets (80% / 20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3) Define the parameter grid to test
param_grid = {
    'n_estimators': [50, 100, 150],
    'max_depth': [2, 3, 5, None],
    'min_samples_split': [2, 4, 6]
}

# 4) Set up GridSearchCV with 5-fold cross-validation
grid = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring='f1_macro',
    n_jobs=-1
)

# Fit the grid search on the training data only
grid.fit(X_train, y_train)

# 5) Display the best parameters found
print("Best parameters:", grid.best_params_)
print("Best CV score (f1_macro):", round(grid.best_score_, 4))

# 6) Evaluate the final model on the test set
best_model = grid.best_estimator_   # refit=True by default → already trained on full X_train
y_pred = best_model.predict(X_test)

print("\nTest Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

"""
7) Explain the difference between cross-validation and train-test split:

- Train-Test Split:
  Divides the dataset once into two fixed subsets (training and testing).
  It is fast and simple, but the evaluation result can depend heavily on
  which specific data points end up in the test set (high variance).

- Cross-Validation (k-fold):
  Splits the training data into k equal parts (folds). The model is trained
  k times, each time using k-1 folds for training and the remaining 1 fold
  for validation, then the scores are averaged. It provides a more reliable,
  unbiased estimate of model performance and helps prevent overfitting during
  hyperparameter tuning, though it requires more computation time.

- In GridSearchCV, this k-fold procedure is repeated for every parameter
  combination in the grid, and the combination with the highest average
  validation score (here: f1_macro) is selected. The best estimator is then
  refit on the full training set (refit=True by default) and evaluated once
  on the held-out test set.
"""
