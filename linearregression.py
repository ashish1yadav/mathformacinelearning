import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# -------------------------
# Sample Data
# -------------------------
X = np.array([1, 2, 3, 4, 5]).reshape(-1,1)   # feature must be 2D
y = np.array([3, 4, 2, 5, 6])

# -------------------------
# Train Linear Regression
# -------------------------
model = LinearRegression()
model.fit(X, y)

print("Slope / Coefficient:", model.coef_[0])
print("Intercept:", model.intercept_)

# Predict for a point (optional)
print("Prediction for X = 6:", model.predict([[6]])[0])

# -------------------------
# Plot Regression Line
# -------------------------
plt.scatter(X, y, color='blue', label="Data Points")
plt.plot(X, model.predict(X), color='red', label="Regression Line")

plt.title("Linear Regression Example")
plt.xlabel("X")
plt.ylabel("y")
plt.legend()
plt.show()
