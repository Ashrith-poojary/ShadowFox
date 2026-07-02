# ===============================
# Boston House Price Prediction
# ===============================


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# ===============================
# Load Dataset
# ===============================

df = pd.read_csv("BostonHousing.csv")

print("Dataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

# ===============================
# Dataset Information
# ===============================

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# ===============================
# Data Cleaning
# ===============================

# Fill Missing Values
df.fillna(df.mean(numeric_only=True), inplace=True)

# Remove Duplicates
df.drop_duplicates(inplace=True)

print("\nDataset Shape After Cleaning:")
print(df.shape)

# ===============================
# Exploratory Data Analysis
# ===============================

# House Price Distribution

plt.figure(figsize=(8,5))
sns.histplot(df["MEDV"], kde=True)
plt.title("House Price Distribution")
plt.show()

# Correlation Heatmap

plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()

# Scatter Plot

plt.figure(figsize=(8,5))
sns.scatterplot(x=df["RM"], y=df["MEDV"])
plt.title("Rooms vs House Price")
plt.show()

# ===============================
# Feature Selection
# ===============================

X = df.drop("MEDV", axis=1)
y = df["MEDV"]

# ===============================
# Train Test Split
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# ===============================
# Feature Scaling
# ===============================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ===============================
# Linear Regression Model
# ===============================

lr_model = LinearRegression()

lr_model.fit(X_train_scaled, y_train)

lr_predictions = lr_model.predict(X_test_scaled)

# ===============================
# Linear Regression Evaluation
# ===============================

lr_mae = mean_absolute_error(y_test, lr_predictions)
lr_mse = mean_squared_error(y_test, lr_predictions)
lr_rmse = np.sqrt(lr_mse)
lr_r2 = r2_score(y_test, lr_predictions)

print("\n===== Linear Regression =====")
print("MAE :", lr_mae)
print("MSE :", lr_mse)
print("RMSE:", lr_rmse)
print("R² Score:", lr_r2)

# ===============================
# Random Forest Model
# ===============================

rf_model = RandomForestRegressor(
    n_estimators=300,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

# ===============================
# Random Forest Evaluation
# ===============================

rf_mae = mean_absolute_error(y_test, rf_predictions)
rf_mse = mean_squared_error(y_test, rf_predictions)
rf_rmse = np.sqrt(rf_mse)
rf_r2 = r2_score(y_test, rf_predictions)

print("\n===== Random Forest =====")
print("MAE :", rf_mae)
print("MSE :", rf_mse)
print("RMSE:", rf_rmse)
print("R² Score:", rf_r2)

# ===============================
# Model Comparison
# ===============================

comparison = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "MAE": [lr_mae, rf_mae],
    "RMSE": [lr_rmse, rf_rmse],
    "R2 Score": [lr_r2, rf_r2]
})

print("\nModel Comparison")
print(comparison)

# ===============================
# Feature Importance
# ===============================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance")
print(importance)

plt.figure(figsize=(10,6))
sns.barplot(
    x="Importance",
    y="Feature",
    data=importance
)
plt.title("Feature Importance")
plt.show()

# ===============================
# Actual vs Predicted
# ===============================

plt.figure(figsize=(8,6))
plt.scatter(y_test, rf_predictions)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()

# ===============================
# Predict New House Price
# ===============================

sample_house = X.iloc[[0]]

predicted_price = rf_model.predict(sample_house)

print("\nPredicted House Price:")
print(predicted_price[0])

# ===============================
# Save Model
# ===============================

import joblib

joblib.dump(rf_model, "boston_house_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel Saved Successfully!")