from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# 1. Load the Iris dataset
iris = load_iris()

# 2. Display the first five records
print("First 5 records of features (X):")
print(iris.data[:5])
print("\nFirst 5 target labels (y):")
print(iris.target[:5])

# 3. Separate the input features (X) and target labels (y)
X = iris.data
y = iris.target

# (Split data into train and test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Train a K-Nearest Neighbors (KNN) classification model
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

# 5. Calculate and display the model accuracy
y_pred = knn.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)