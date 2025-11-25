import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# -------------------------
# 1. Sample Data (Toy Example)
# -------------------------
# X has 2 features (for easy visualization)
# Example: [age, hours_studied]
X = np.array([
    [18, 2],
    [20, 1],
    [22, 3],
    [19, 5],
    [25, 7],
    [30, 6],
    [35, 8],
    [40, 7]
])

# y = 0 -> "Fail", 1 -> "Pass"
y = np.array([0, 0, 0, 1, 1, 1, 1, 1])

# -------------------------
# 2. Train–Test Split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# -------------------------
# 3. Create & Train Decision Tree
# -------------------------
clf = DecisionTreeClassifier(
    criterion="gini",   # or "entropy"
    max_depth=3,        # limit depth to avoid overfitting
    random_state=42
)
clf.fit(X_train, y_train)

# -------------------------
# 4. Evaluate
# -------------------------
y_pred = clf.predict(X_test)
print("Predictions:", y_pred)
print("Actual     :", y_test)
print("Accuracy   :", accuracy_score(y_test, y_pred))

# -------------------------
# 5. Visualize Decision Tree
# -------------------------
plt.figure(figsize=(10, 6))
plot_tree(
    clf,
    feature_names=["Age", "Hours_Studied"],
    class_names=["Fail", "Pass"],
    filled=True,
    rounded=True
)
plt.title("Decision Tree for Classification")
plt.show()
