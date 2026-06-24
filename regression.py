### Make sure you have pandas installed along with these libraries
### pip install numpy pandas scikit-learn matplotlib 

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Load a real-world dataset (California Housing)
housing = fetch_california_housing(as_frame=True)
df = housing.frame

# For simplicity, we'll use 3 specific features to predict house value
features = ["MedInc", "HouseAge", "AveRooms"]  # Median Income, House Age, Avg Rooms
X = df[features]
y = df["MedHouseVal"]  # Target: Median House Value (in $100,000s)

# 2. Split the data into Training set (80%) and Testing set (20%)
# This ensures we test the model on data it hasn't seen before
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Initialize and train the Multiple Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Make predictions using the testing set
y_pred = model.predict(X_test)

# 5. Evaluate the model's performance
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("=== Model Performance ===")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): ${rmse * 100000:.2f}")
print(f"R-squared (R2) Score: {r2:.4f} (Explains {r2*100:.1f}% of variance)\n")

print("=== Model Weights (Coefficients) ===")
for feature, coef in zip(features, model.coef_):
    print(f"{feature}: {coef:.4f}")
print(f"Intercept: {model.intercept_:.4f}\n")

# 6. Visualize: Residual Plot
# A good model should have residuals randomly scattered around the 0 line
residuals = y_test - y_pred

plt.figure(figsize=(8, 5))
plt.scatter(y_pred, residuals, alpha=0.1, color="purple")
plt.axhline(y=0, color="red", linestyle="--")
plt.xlabel("Predicted House Values")
plt.ylabel("Residuals (Actual - Predicted)")
plt.title("Residual Plot (Checking Model Errors)")
plt.show()