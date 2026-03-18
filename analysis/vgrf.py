import pandas as pd

# ---------- RIGHT FOOT ----------
df = pd.read_csv("pressure_data_Right_20260317_182153.csv")

fsr_columns = [col for col in df.columns if 'Right_FSR' in col]

# Compute VGRF
df['VGRF'] = df[fsr_columns].sum(axis=1)

# Moving average
df['VGRF_MA'] = df['VGRF'].rolling(window=5, min_periods=1).mean()

df.to_csv("pressure_data_Right_EX_with_VGRF.csv", index=False)

print("Right VGRF and moving average added.")


'''import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

file_name = "pressure_data_Right_Arijit_with_VGRF.csv"

# row ranges from excel
ranges = [
    (6522,6598)
]

df = pd.read_csv(file_name)

cycles = []

target_length = 100   # normalized gait cycle length

for start, end in ranges:
    segment = df.iloc[start:end]['VGRF_MA'].values
    
    # normalize cycle length
    normalized = np.interp(
        np.linspace(0, len(segment)-1, target_length),
        np.arange(len(segment)),
        segment
    )
    
    cycles.append(normalized)

cycles = np.array(cycles)

# compute average curve
avg_grf = cycles.mean(axis=0)

# gait percentage axis
gait_percent = np.linspace(0,100,target_length)

# ---------------- Plot ----------------
plt.figure(figsize=(8,5))

# individual cycles
#for i, c in enumerate(cycles):
    #plt.plot(gait_percent, c, alpha=0.4, label=f'Cycle {i+1}')

# average curve
plt.plot(gait_percent, avg_grf, color='black', linewidth=3, label='Average GRF')

plt.xlabel("Gait Cycle (%)")
plt.ylabel("VGRF")
plt.title("Average GRF from Selected Cycles")
plt.legend()
plt.grid(True)

plt.show()

avg_df = pd.DataFrame({
    "Gait_Percent": gait_percent,
    "Average_VGRF": avg_grf
})

avg_df.to_csv("average_grf_curve.csv", index=False)

print("Average GRF curve saved to average_grf_curve.csv")'''