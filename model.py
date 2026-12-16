
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load simulated FX data
df = pd.read_csv("data/eurusd_simulated.csv")

# Define input variables and prediction target
X = df[
    [
        "order_size_usd_m",
        "volatility",
        "spread_pips",
        "session"
    ]
]

y = df["price_impact_pips"]

# Identify categorical variables
categorical_features = ["volatility", "session"]

# Convert categories into numerical variables
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categories",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)

# Build regression pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regression", LinearRegression())
    ]
)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Train regression model
model.fit(X_train, y_train)

# Generate predictions
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

# Save trained model
joblib.dump(model, "fx_impact_model.pkl")

# Display results
print("FX REGRESSION MODEL TRAINED")
print("---------------------------")
print(f"Training observations: {len(X_train)}")
print(f"Testing observations: {len(X_test)}")
print(f"Mean Absolute Error: {mae:.4f} pips")
print(f"R-squared: {r2:.4f}")
print("\nModel saved as fx_impact_model.pkl")
