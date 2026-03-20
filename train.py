import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import pickle

# Load dataset
df = pd.read_csv("archive/CAR DETAILS FROM CAR DEKHO.csv")

print("✅ Dataset Loaded")

# Clean column names
df.columns = df.columns.str.strip()

# Drop missing
df = df.dropna()

# Encode categorical data
df["fuel"] = df["fuel"].map({
    "Petrol":0,
    "Diesel":1,
    "CNG":2,
    "LPG":3
})

df["seller_type"] = df["seller_type"].map({
    "Dealer":0,
    "Individual":1,
    "Trustmark Dealer":2
})

df["transmission"] = df["transmission"].map({
    "Manual":0,
    "Automatic":1
})

df["owner"] = df["owner"].map({
    "First Owner": 0,
    "Second Owner": 1,
    "Third Owner": 2,
    "Fourth & Above Owner": 3
})

# Feature Engineering
df["car_age"] = 2024 - df["year"]

# Drop unwanted columns
df = df.drop(["name", "year"], axis=1)

# Target
y = df["selling_price"]

# Features
X = df.drop("selling_price", axis=1)

print("Features used:", X.columns)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = RandomForestRegressor(n_estimators=100)

# Train
model.fit(X_train, y_train)

# Score
score = model.score(X_test, y_test)
print("🔥 R2 Score:", score)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("✅ Model Saved Successfully")