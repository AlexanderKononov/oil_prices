
import pandas as pd
import numpy as np
import os

# ------------------------
# 1. Load Data
# ------------------------
brent = pd.read_csv("data/raw/brent_yf.csv")
indpro = pd.read_csv("data/raw/indpro.csv")
indpro.columns = ["Date", "Industrial_Production"]

# Merge datasets
df = pd.merge(brent, indpro, on="Date", how="inner")
df = df[["Date", "Close", "Industrial_Production"]]
df.columns = ["Date", "Brent_Price", "Industrial_Production"]

# ------------------------
# 2. Create Features
# ------------------------

# Log price
df["log_price"] = np.log(df["Brent_Price"])

# Price changes
df["pct_change_1m"] = df["Brent_Price"].pct_change(1)
df["pct_change_12m"] = df["Brent_Price"].pct_change(12)

# Lags of log_price
for lag in [1, 3, 6, 12]:
    df[f"log_price_lag{lag}"] = df["log_price"].shift(lag)

# Lagged exogenous (Industrial Production)
for lag in [1, 3]:
    df[f"indpro_lag{lag}"] = df["Industrial_Production"].shift(lag)

# Rolling stats for oil
for window in [3, 6]:
    df[f"roll_mean_{window}m"] = df["log_price"].rolling(window=window).mean()
    df[f"roll_std_{window}m"] = df["log_price"].rolling(window=window).std()

# Calendar features: month dummies
#df["Date"] = pd.to_datetime(df["Date"])
#df["month"] = df["Date"].dt.month
#month_dummies = pd.get_dummies(df["month"], prefix="month", drop_first=True)
#df = pd.concat([df, month_dummies], axis=1)
# Calendar feature: month as a single numeric column
df["Date"] = pd.to_datetime(df["Date"])
df["month_num"] = df["Date"].dt.month 

# Interaction feature: industrial production * (1 - oil return)
df["prod_change"] = df["Industrial_Production"].pct_change()
df["interaction"] = df["Industrial_Production"] * (1 - df["prod_change"])

# ------------------------
# 3. Clean Data
# ------------------------
# Drop initial NA values from lags/rolling
df = df.dropna()

# ------------------------
# 4. Save Processed Dataset
# ------------------------
os.makedirs("data/processed", exist_ok=True)
df.to_csv("data/processed/model_data.csv")

print("✅ Feature dataset saved to data/processed/model_data.csv")
print(df.head())