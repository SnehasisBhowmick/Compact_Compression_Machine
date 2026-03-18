import pandas as pd
from scipy.signal import decimate

input_csv = "C:/Users/sneha/Downloads/grf/grf/snehasis_grf/MyData_0005_2026_03_05_174209.csv"
output_csv = "SB_FP_grf_50Hz.csv"

target_freq = 50
original_freq = 1000
downsample_factor = original_freq // target_freq

df = pd.read_csv(input_csv, skiprows=4)

df_downsampled = pd.DataFrame()
df_downsampled['Time (s)'] = df['Time (s)'].iloc[::downsample_factor].values

for col in df.columns:
    if col != 'Time (s)':
        df_downsampled[col] = decimate(df[col].values, downsample_factor, ftype='fir', zero_phase=True)

# Save downsampled data
df_downsampled.to_csv(output_csv, index=False)

print(f"Downsampled from {original_freq} Hz to {target_freq} Hz and saved to '{output_csv}'")