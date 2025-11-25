import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# -------------------------
# Sample Binary Data
# -------------------------
# X: single feature
X = np.array([1, 2, 3, 4, 5, 6, 7, 8]).reshape(-1, 1)
# y: class labels (0 or 1)
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

# -------------------------
# Train Linear Regression
# -------------------------
lin_reg = LinearRegression()
lin_reg.fit(X, y)

print("Slope (coef):", lin_reg.coef_[0])
print("Intercept:", lin_reg.intercept_)

# Predictions (continuous outputs)
y_cont = lin_reg.predict(X)

# Convert to class labels using threshold 0.5
y_pred_class = (y_cont >= 0.5).astype(int)
print("Predicted classes:", y_pred_class)

# -------------------------
# Plot
# -------------------------
plt.scatter(X, y, label="True Labels (0/1)")
plt.plot(X, y_cont, label="Linear Regression Output")

# Draw threshold
plt.axhline(0.5, linestyle="--", label="Threshold = 0.5")

plt.ylim(-0.2, 1.2)
plt.xlabel("X")
plt.ylabel("y / prediction")
plt.title("Using Linear Regression for Classification (Naive)")
plt.legend()
plt.show()
