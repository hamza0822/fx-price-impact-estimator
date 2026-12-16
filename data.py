
import numpy as np
import pandas as pd
from pathlib import Path

# Make results reproducible
np.random.seed(42)

# Number of simulated FX transactions
N = 2000

# Generate transaction characteristics
order_size = np.random.uniform(1, 100, N)

volatility = np.random.choice(
    ["Low", "Medium", "High"],
    N,
    p=[0.30, 0.45, 0.25]
)

spread = np.random.uniform(0.1, 1.5, N)

session = np.random.choice(
    ["London", "New York", "Asia"],
    N,
    p=[0.40, 0.40, 0.20]
)

# Convert volatility into numerical multipliers
volatility_multiplier = pd.Series(volatility).map({
    "Low": 0.7,
    "Medium": 1.0,
    "High": 1.6
}).to_numpy()

# Session adjustments
session_adjustment = pd.Series(session).map({
    "London": 0.00,
    "New York": 0.05,
    "Asia": 0.15
}).to_numpy()

# Estimate adverse price impact in pips
noise = np.random.normal(0, 0.035, N)

price_impact = (
    0.08
    + 0.12 * np.sqrt(order_size) * volatility_multiplier
    + 0.10 * spread
    + session_adjustment
    + noise
)

price_impact = np.maximum(price_impact, 0.01)

# Build the dataset
df = pd.DataFrame({
    "order_size_usd_m": order_size,
    "volatility": volatility,
    "spread_pips": spread,
    "session": session,
    "price_impact_pips": price_impact
})

# Save dataset
output_path = Path("data") / "eurusd_simulated.csv"
output_path.parent.mkdir(exist_ok=True)

df.to_csv(output_path, index=False)

print("Dataset generated successfully!")
print(f"Number of transactions: {len(df)}")
print(f"Saved to: {output_path}")
print("\nFirst five observations:")
print(df.head())
