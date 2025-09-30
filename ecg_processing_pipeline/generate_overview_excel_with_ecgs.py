#%%
import numpy as np
import os
import torch
import matplotlib.pyplot as plt
from airPLS import airPLS
import pandas as pd
from datetime import datetime, timedelta
from sklearn.model_selection import KFold
from utils import process_ecg, filter_ecg_signal
import neurokit2 as nk
from scipy.signal import resample
import sys
import pandas as pd
import numpy as np
from scipy import stats
#%%
frequency = 250
results = []
patients_without_labels = []
patients_with_labels = []

''' this is the script for the preprocessing of the ECG data and extraction of label of the excel file'''
# Directory to save the tensor and label .pt files

script_dir = os.path.dirname(os.path.abspath(__file__))  # directory of the script

# Define full paths to the Excel files
excel_file = os.path.normpath(os.path.join(script_dir, '..', 'excels', 'overview_excel.xlsx'))
excel_file_volumes = os.path.normpath(os.path.join(script_dir, '..', 'excels', 'mvo_scar_summary.xlsx'))

# Read Excel files
df = pd.read_excel(excel_file)
# Read Excel file containing the MVO and infarct volumes
df_volumes = pd.read_excel(excel_file_volumes)
# Rename 'Patient_ID' to 'Laufnummer' in df_volumes
df_volumes.rename(columns={'Patient_ID': 'Laufnummer'}, inplace=True)
# Ensure 'Laufnummer' has the same type in both DataFrames
df['Laufnummer'] = df['Laufnummer']
df_volumes['Laufnummer'] = df_volumes['Laufnummer']

### merge the two files
df = pd.merge(df, df_volumes, on='Laufnummer', how='left')  # or 'left', 'outer', etc.


print(df.head())  # Check the first few rows
# %%
# Define folder paths
frequency = 250
if frequency == 250:
    path = '../ecg_data/data_paper_250/'
else: 
    path = '../ecg_data/data_paper_500/'
# We load the ecg ids that we have
ecg_ids = os.listdir(os.path.join(path, 'ecg_within120h_imh_mvo'))

#%%
from collections import Counter

patients = [int(s.split('_')[0]) for s in ecg_ids]
counted = Counter(patients)

most_common_num, freq = counted.most_common(1)[0]

print(f"Most common number: {most_common_num}, occurs {freq} times")
#%%
# %%
import pandas as pd
from collections import defaultdict

# Temporary dict to store times per patient
times_dict = defaultdict(lambda: {"pre": None, "post": []})

for ecg in ecg_ids:
    num = int(ecg.split("_")[0])
    time = float(ecg.split("_")[1][:-3])
    if num not in df["Laufnummer"].values:
        continue

    if time <= 0:
        times_dict[num]["pre"] = time
    else:
        times_dict[num]["post"].append(time)

# Detect max number of post-PCI times
freq = max((len(v["post"]) for v in times_dict.values()), default=0)

# Add columns
df["pre-PCI-ecg_wann"] = pd.NA
for x in range(1, freq + 1):
    df[f"post-PCI-ecg_wann_{x}"] = pd.NA

# Fill columns
for num, vals in times_dict.items():
    mask = df["Laufnummer"] == num

    if vals["pre"] is not None:
        df.loc[mask, "pre-PCI-ecg_wann"] = vals["pre"]

    sorted_post = sorted(vals["post"])
    for i, t in enumerate(sorted_post, start=1):
        df.loc[mask, f"post-PCI-ecg_wann_{i}"] = t

# --- NEW: Track deleted patients ---
before_patients = set(df["Laufnummer"])

# Remove patients with no pre-PCI AND no post-PCI ECGs
post_cols = [c for c in df.columns if c.startswith("post-PCI-ecg_wann_")]
df = df.dropna(subset=["pre-PCI-ecg_wann"] + post_cols, how="all")

after_patients = set(df["Laufnummer"])
deleted_patients = sorted(before_patients - after_patients)

print(f"Deleted patients ({len(deleted_patients)}): {deleted_patients}")


# %%
df.rename(columns={
    'LATE_MVO_BL,_nein:0,_ja:1,_nicht_sicher:3,2_:_nicht_durchgeführt,4:_noch_auszuwerten': 'MVO'
}, inplace=True)

# %%
df.to_excel(os.path.normpath(os.path.join(script_dir, '..', 'excels', 'overview_excel_with_times.xlsx')))



# %%
## create subsets to restrict on MVO and IMH positive cases 




df_mvo = df[df['MVO'] == 1]
df_imh = df[df['IMH_BL'] == 1]
df_none = df[(df['IMH_BL'] == 0) & (df['MVO'] == 0)]
# %%
len(df['Laufnummer'].values)
len(df_mvo['Laufnummer'].values)
len(df_imh['Laufnummer'].values)
len(df_none['Laufnummer'].values)

# %%
len_df = len(df['post-PCI-ecg_wann_1'])
len_mvo = len(df_mvo['Laufnummer'])
len_imh = len(df_imh['Laufnummer'])
len_none = len(df_none['Laufnummer'])

len_df, len_mvo, len_imh, len_none  # Jupyter will display this as output
# %%


# Example: load Excel file
# df = pd.read_excel("your_file.xlsx")

# Example: column you want stats for

column_name = 'post-PCI-ecg_wann_1'

# Function to calculate mean, std, median, and 95% confidence interval
def descriptive_stats(series):
    series = series.dropna()  # remove NaNs
    mean = series.mean()
    median = series.median()
    std = series.std(ddof=1)  # sample std
    n = len(series)
    sem = std / np.sqrt(n) if n > 1 else np.nan  # avoid zero division
    ci = stats.t.interval(0.95, df=n-1, loc=mean, scale=sem) if n > 1 else (np.nan, np.nan)
    return mean, std, ci, median

# Main dataframe
mean_val, std_val, ci_val, median_val = descriptive_stats(df[column_name])
print(f"Main: Mean={mean_val:.2f}, Std={std_val:.2f}, Median={median_val:.2f}, 95% CI={ci_val}")

# MVO
mean_mvo, std_mvo, ci_mvo, median_mvo = descriptive_stats(df_mvo[column_name])
print(f"MVO: Mean={mean_mvo:.2f}, Std={std_mvo:.2f}, Median={median_mvo:.2f}, 95% CI={ci_mvo}")

# IMH
mean_imh, std_imh, ci_imh, median_imh = descriptive_stats(df_imh[column_name])
print(f"IMH: Mean={mean_imh:.2f}, Std={std_imh:.2f}, Median={median_imh:.2f}, 95% CI={ci_imh}")

# NONE
mean_none, std_none, ci_none, median_none = descriptive_stats(df_none[column_name])
print(f"NONE: Mean={mean_none:.2f}, Std={std_none:.2f}, Median={median_none:.2f}, 95% CI={ci_none}")

# %%
#%%

from matplotlib.ticker import MultipleLocator, AutoMinorLocator
from scipy.stats import gaussian_kde

# Colors
PASTEL_PETROL = "#5FA8A3"
DARK_PETROL = "#3B7D7A"

# ROC-style formatting
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.linewidth": 1.8,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "axes.grid": True,
    "grid.linestyle": ":",
    "grid.alpha": 0.5,
    "axes.edgecolor": "black"
})

# Include both pre- and post-PCI columns
# Convert all ECG times to numeric hours relative to PCI
ecg_time_cols = ["pre-PCI-ecg_wann"] + [c for c in df.columns if c.startswith("post-PCI-ecg_wann_")]

all_times = pd.concat([df[c] for c in ecg_time_cols]).dropna()

# Ensure numeric values
all_times = pd.to_numeric(all_times, errors='coerce')

# Filter for desired range
LOW, HIGH = -16, 120
filtered_times = all_times[(all_times >= LOW) & (all_times <= HIGH)]


# Bin by day
BIN_WIDTH = 8
bins = np.arange(LOW, HIGH + BIN_WIDTH, BIN_WIDTH)

# Create figure
fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)

# Histogram with thinner bars and slight gap
counts, edges = np.histogram(filtered_times, bins=bins)
bar_width = BIN_WIDTH * 0.7
ax.bar(edges[:-1] + BIN_WIDTH*0.1, counts,
       width=bar_width,
       color=PASTEL_PETROL,
       edgecolor=PASTEL_PETROL,
       alpha=0.7)

# Overlay KDE density
kde = gaussian_kde(filtered_times)
x_grid = np.linspace(LOW, HIGH, 500)
ax.plot(x_grid, kde(x_grid)*len(filtered_times)*BIN_WIDTH,  # scale to match histogram
        color=DARK_PETROL, linewidth=2)

# Axis formatting
ax.set_xlim(LOW, HIGH)
ax.xaxis.set_major_locator(MultipleLocator(24))  # every day
ax.xaxis.set_minor_locator(MultipleLocator(6))   # every 6h
ax.yaxis.set_minor_locator(AutoMinorLocator())

# Labels
ax.set_xlabel(r"Time relative to PCI (hours)", fontsize=14, labelpad=6)
ax.set_ylabel(r"Number of ECGs", fontsize=14, labelpad=6)

# Remove top/right spines
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

plt.tight_layout(pad=0.8)
plt.savefig('ecg_timing.png', dpi = 2000)


# %%
import pandas as pd
import torch
import sys
os.makedirs(os.path.join(path, "troponin"), exist_ok=True)

# Open a text file for writing
sys.stdout = open('output.txt', 'w')

# Strip spaces from column names
df.columns = df.columns.str.strip()

tnt_value_cols = ['TnT_peak', 'TnT_admission', 'TnT_6h', 'TnT_12h', 'TnT_24h', 'TnT_72h']
tnt_time_cols  = ['TnT_peak_time', 'TnT_admission_time', 'TnT_6h_time', 'TnT_12h_time', 'TnT_24h_time', 'TnT_72h_time']

# Ensure Revasc_time is datetime
df['Revasc_time'] = pd.to_datetime(df['Revasc_time'], dayfirst=True, errors='coerce')

for idx, row in df.iterrows():
    laufnummer = str(row['Laufnummer'])
    revasc_time = row['Revasc_time']
    
    if pd.isna(revasc_time):
        continue
    
    for tnt_val_col, tnt_time_col in zip(tnt_value_cols, tnt_time_cols):
        tnt_val = row[tnt_val_col]
        tnt_time = row[tnt_time_col]
        print(laufnummer, tnt_time_col)
        print(tnt_time)
        # Skip missing values
        if pd.isna(tnt_val) or pd.isna(tnt_time):
            continue
        
        # Convert tnt_time to datetime if it's a string
        if isinstance(tnt_time, str):
            # Fix format like '23.04.2024 12.31' → '23.04.2024 12:31'
            if ' ' in tnt_time and '.' in tnt_time.split(' ')[1]:
                date_part, time_part = tnt_time.split(' ', 1)
                time_part = time_part.replace('.', ':', 1)
                tnt_time = f"{date_part} {time_part}"
        tnt_time = pd.to_datetime(tnt_time, dayfirst=True, errors='coerce')
        
        # Skip if conversion failed (still NaT or float)
        if pd.isna(tnt_time):
            print('fail for ', tnt_time)
            continue
        
        # Compute difference in hours
        hours_diff = (tnt_time - revasc_time).total_seconds() / 3600
        print(laufnummer, hours_diff, tnt_val_col, tnt_val)
        # Save as .pt file
        filename = os.path.join(path, f"troponin/{laufnummer}_{hours_diff:.2f}.pt")
        torch.save(torch.tensor(tnt_val), filename)

# %% extract numbers for table in paper
print('Number of IMH patients ', df['IMH_BL'].value_counts())
print('Number of MVO patients ', df['MVO'].value_counts())


# %%
