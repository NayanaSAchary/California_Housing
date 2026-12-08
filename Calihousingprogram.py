import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Load Dataset
df = pd.read_csv("housing.csv")

# Remove missing values
df.dropna(inplace=True)

# Create Feature: Average Rooms per Household
df["avg_rooms"] = df["total_rooms"] / df["households"]
X = df["avg_rooms"].values
y = df["median_house_value"].values

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Feature Scaling (Only for Gradient Descent)
mean = X_train.mean()
std = X_train.std()
X_train_norm = (X_train - mean) / std
X_test_norm = (X_test - mean) / std

# ========== Gradient Descent ==========
b0 = 0
b1 = 0
learning_rate = 0.01
iterations = 1000
n = len(X_train_norm)

# Find the Initial MSE Value
# Prediction
y_pred = b0 + b1 * X_train_norm
# Mean Squared Error
mse = np.mean((y_train - y_pred) ** 2)
print("Initial MSE:", mse)

# Cost History
# Each iteration stores one MSE value
cost_history = []
for i in range(iterations):
    # Prediction
    y_pred = b0 + b1 * X_train_norm
    
    # Mean Squared Error
    mse = np.mean((y_train - y_pred) ** 2)
    
    # Save MSE
    cost_history.append(mse)
    
    # Gradients
    db0 = (-2/n) * np.sum(y_train - y_pred)
    db1 = (-2/n) * np.sum(X_train_norm * (y_train - y_pred))
    
    # Update parameters
    b0 = b0 - learning_rate * db0
    b1 = b1 - learning_rate * db1

print("\n========== Gradient Descent ==========")
print("Intercept (b0): ", b0)
print("Slope (b1):", b1)

# Prediction on Test Data
y_pred_gd = b0 + b1 * X_test_norm

print("\nGradient Descent Performance")
print("MSE:", mean_squared_error(y_test, y_pred_gd))
print("R2 Score:", r2_score(y_test, y_pred_gd))

# Plot Regression Line
plt.figure(figsize=(8,6))
plt.scatter(
    X_test_norm,
    y_test,
    color="blue",
    alpha=0.5,
    label="Actual Data"
)
plt.plot(
    X_test_norm,
    y_pred_gd,
    color="red",
    linewidth=2,
    label="Gradient Descent Line"
)
plt.xlabel("Normalized Average Rooms")
plt.ylabel("Median House Value")
plt.title("Gradient Descent Regression")
plt.legend()
plt.show()

# Plot Cost Convergence
plt.figure(figsize=(8,5))
plt.plot(
    range(iterations),
    cost_history,
    color="green"
)
plt.title("Cost Function Convergence")
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.grid(True)
plt.show()


# ========== Least Squares Method ==========
model = LinearRegression()
model.fit(
    X_train.reshape(-1, 1),
    y_train
)
y_pred = model.predict(
    X_test.reshape(-1, 1)
)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n========== Least Squares ==========")
print("MSE:", mse)
print("R2 Score:", r2)

m = model.coef_[0]
c = model.intercept_

print("Slope (m):", m)
print("Intercept (c):", c)

# Plot Least Squares Regression Line
plt.figure(figsize=(8,6))
plt.scatter(
    X_test,
    y_test,
    color="blue",
    alpha=0.5,
    label="Actual Data"
)
x_line = np.sort(X_test)
y_line = m * x_line + c

plt.plot(
    x_line,
    y_line,
    color="red",
    linewidth=2,
    label="Regression Line"
)
plt.xlabel("Average Rooms per Household")
plt.ylabel("Median House Value")
plt.title("Least Squares Regression")
plt.legend()
plt.show()