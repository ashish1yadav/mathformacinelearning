import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# -------------------------
# 1. Sample 2D Data (2 classes)
# -------------------------
# Each point: [feature1, feature2]
X = np.array([
    [1, 2],
    [2, 3],
    [3, 1],
    [6, 5],
    [7, 7],
    [8, 6],
    [7, 3],
    [8, 4]
])

# Labels: 0 or 1
y = np.array([0, 0, 0, 1, 1, 1, 1, 1])

# -------------------------
# 2. Train–Test Split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# -------------------------
# 3. Create & Train KNN Model
# -------------------------
k = 3   # number of neighbors
knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(X_train, y_train)

# -------------------------
# 4. Evaluate
# -------------------------
y_pred = knn.predict(X_test)
print("Test points:\n", X_test)
print("Actual labels :", y_test)
print("Predicted     :", y_pred)
print("Accuracy      :", accuracy_score(y_test, y_pred))

# -------------------------
# 5. Visualize Decision Boundary
# -------------------------

# Create a mesh/grid over the feature space
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 200),
    np.linspace(y_min, y_max, 200)
)

# Predict class for each point in the grid
grid_points = np.c_[xx.ravel(), yy.ravel()]
Z = knn.predict(grid_points)
Z = Z.reshape(xx.shape)

# Plot decision regions
plt.contourf(xx, yy, Z, alpha=0.3)

# Plot training points
plt.scatter(X_train[:, 0], X_train[:, 1], marker='o', label="Train")
plt.scatter(X_test[:, 0], X_test[:, 1], marker='s', label="Test")

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title(f"KNN Classification (k = {k})")
plt.legend()
plt.show()
