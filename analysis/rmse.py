import pandas as pd
import numpy as np

# Load CSV
df = pd.read_csv("SB_VALIDATION.csv")

# Compute squared error
df["Squared_Error"] = (df["FP"] - df["IN"])**2

# RMSE
rmse = np.sqrt(df["Squared_Error"].mean())

# Percentage RMSE (normalized by FP mean)
percent_rmse = (rmse / df["FP"].mean()) * 100

print("RMSE:", rmse)
print("%RMSE:", percent_rmse)