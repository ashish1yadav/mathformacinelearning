import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

# -------------------------
# Same Binary Data
# -------------------------
X = np.array([1, 2, 3, 4, 5, 6, 7, 8]).reshape(-1, 1)
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

# -------------------------
# Train Logistic Regression
# -------------------------
log_reg = LogisticRegression()
log_reg.fit(X, y)

print("Coefficient:", log_reg.coef_[0][0])
print("Intercept:", log_reg.intercept_[0])

# Make a smooth curve for probabilities
X_plot = np.linspace(1, 8, 200).reshape(-1, 1)
y_prob = log_reg.predict_proba(X_plot)[:, 1]  # P(class=1)

# -------------------------
# Plot
# -------------------------
# True points
plt.scatter(X[y==0], y[y==0], label="Class 0", marker="o")
plt.scatter(X[y==1], y[y==1], label="Class 1", marker="s")

# Probability curve
plt.plot(X_plot, y_prob, label="P(Class=1) (Logistic Curve)")

# Threshold line
plt.axhline(0.5, linestyle="--", label="Decision Threshold = 0.5")

plt.ylim(-0.1, 1.1)
plt.xlabel("X")
plt.ylabel("Probability / Class")
plt.title("Logistic Regression for Classification")
plt.legend()
plt.show()
