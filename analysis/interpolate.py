import pandas as pd
import numpy as np
from scipy.interpolate import PchipInterpolator  # shape-preserving

# ------------------------
# User Parameters
# ------------------------
input_csv = "pressure_data_Right_with_VGRF.csv"       # your input file
output_csv = "pressure_data_Right_with_VGRF_1000Hz.csv"  # output file
original_freq = 43   # Hz (set your actual original recording frequency)
target_freq = 1000   # Hz target frequency
# ------------------------

# Load original data
df = pd.read_csv(input_csv)

# Create original time column based on known frequency
n_samples = len(df)
time_original = np.arange(n_samples) / original_freq
df['Time'] = time_original

# Create new time vector for target frequency
duration = time_original[-1]
time_new = np.arange(0, duration, 1 / target_freq)
if time_new[-1] < duration:
    time_new = np.append(time_new, duration)

# Prepare output DataFrame
df_interpolated = pd.DataFrame({'Time': time_new})

# Interpolate each data column with PCHIP (no overshoot)
for col in df.columns:
    if col != 'Time':
        interp = PchipInterpolator(df['Time'], df[col])
        df_interpolated[col] = interp(time_new)

# Save to CSV
df_interpolated.to_csv(output_csv, index=False)

print(f"Upsampled data saved to '{output_csv}' ({target_freq} Hz) using PCHIP interpolation")
print(df_interpolated.head())