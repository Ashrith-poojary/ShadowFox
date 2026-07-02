import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

os.makedirs("reports", exist_ok=True)

df = pd.read_csv("car_data.csv")

print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())

# Car Age Feature
df["Car_Age"] = 2025 - df["Year"]

# Selling Price Distribution
plt.figure(figsize=(8,5))
sns.histplot(df["Selling_Price"], kde=True)
plt.title("Selling Price Distribution")
plt.savefig("reports/selling_price_distribution.png")
plt.show()

# Fuel Type Distribution
plt.figure(figsize=(6,4))
sns.countplot(x="Fuel_Type", data=df)
plt.title("Fuel Type Distribution")
plt.savefig("reports/fuel_type_distribution.png")
plt.show()

# Transmission Distribution
plt.figure(figsize=(6,4))
sns.countplot(x="Transmission", data=df)
plt.title("Transmission Distribution")
plt.savefig("reports/transmission_distribution.png")
plt.show()

# Correlation Heatmap
numeric_df = df.select_dtypes(include=["number"])

plt.figure(figsize=(10,8))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("reports/correlation_heatmap.png")
plt.show()

print("EDA Completed Successfully")