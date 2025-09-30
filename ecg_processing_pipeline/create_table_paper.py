#%%
import pandas as pd
import numpy as np
#%%
file_path = '../excels/overview_excel_with_times.xlsx'
df = pd.read_excel(file_path)

# Display the first few rows
print(df.head())
# %%


df_mvo = df[df['MVO'] == 1 or df[df['MVO']==3]]
df_imh = df[df['IMH_BL'] == 1]
df_none = df[(df['IMH_BL'] == 0) & (df['MVO'] == 0)]
df_none2 =  df[(df['IMH_BL'] == 1) & (df['MVO'] == 0)]
# %%
len(df['Laufnummer'].values)
len(df_mvo['Laufnummer'].values)
len(df_imh['Laufnummer'].values)
len(df_none['Laufnummer'].values)

#%%
import torch
mvo = 1
imh = 1
if mvo == 1.0 and imh == 1.0:
    I = torch.tensor([1,1,0])  
elif mvo == 1.0 and imh == 0.0:
    I = torch.tensor([1,0,0])   
elif mvo == 0.0 and imh == 1.0:

        I = torch.tensor([0,0,1])  

else:
    I = torch.tensor([0,0,1])  
# %%
import pandas as pd
import os
os.makedirs('./csv', exist_ok = True)
# Select numeric columns
numeric_cols = df_imh.select_dtypes(include='number').columns

# Compute mean
mean_values = df_imh[numeric_cols].mean()

# Save to a new DataFrame
df_means = mean_values.reset_index()
df_means.columns = ['Column', 'Mean']

# Display nicely
print(df_means)

# Optional: save as CSV
df_means.to_csv('./csv/imh_means.csv', index=False)

    
# %%
numeric_cols = df_mvo.select_dtypes(include='number').columns

# Compute mean
mean_values = df_mvo[numeric_cols].mean()

# Save to a new DataFrame
df_means = mean_values.reset_index()
df_means.columns = ['Column', 'Mean']

# Display nicely
print(df_means)

# Optional: save as CSV
df_means.to_csv('./csv/mvo_means.csv', index=False)
#%%
numeric_cols = df.select_dtypes(include='number').columns

# Compute mean
mean_values = df[numeric_cols].mean()

# Save to a new DataFrame
df_means = mean_values.reset_index()
df_means.columns = ['Column', 'Mean']

# Display nicely
print(df_means)

# Optional: save as CSV
df_means.to_csv('./csv/all_means.csv', index=False)
#%%
df_union_none = pd.concat([df_none, df_none2], ignore_index=True)

# Select numeric columns
numeric_cols = df_union_none.select_dtypes(include='number').columns

# Compute summary statistics
mean_values = df_union_none[numeric_cols].mean()
median_values = df_union_none[numeric_cols].median()
q95_values = df_union_none[numeric_cols].quantile(0.75)
q05_values = df_union_none[numeric_cols].quantile(0.25)

# Save to a new DataFrame
df_means = pd.DataFrame({
    'Column': numeric_cols,
    'Mean': mean_values.values,
    'Median': median_values.values,
    '5th_percentile': q05_values.values,
    '95th_percentile': q95_values.values
})
# Display nicely
print(df_means)

# Optional: save as CSV
df_means.to_csv('./csv/none_means.csv', index=False)
# %%
fold_path = f'../ecg_data/data_paper_250/training_data_250'
IDs = torch.load(f"{fold_path}/IDs_train.pt")
# %%
ids_before = [s for s in IDs if float(s.split('_')[1][:-3]) <0 ]
len(ids_before)
patients_before = [s.split('_')[0] for s in ids_before ]
len(np.unique(patients_before))
# %%
import numpy as np

# Example intervals in months
intervals = [(0, 12), (12, 36), (36, 120)]

for start, end in intervals:
    ids_interval = [s for s in IDs if start <= float(s.split('_')[1][:-3]) < end]
    num_ids = len(ids_interval)
    patients_interval = [s.split('_')[0] for s in ids_interval]
    num_unique_patients = len(np.unique(patients_interval))
    print(f"Interval {start}-{end} hours: {num_ids} IDs, {num_unique_patients} unique patients")

# %%
import pandas as pd
import numpy as np

# Define time intervals in hours (adjust as needed)
intervals = [("pre-PCI", -np.inf, 0), ("0-12h", 0, 12), ("12-36h", 12, 36), ("36-120h", 36, 120)]

# Function to compute ECG counts per interval for a given list of IDs
def compute_ecg_stats(IDs):
    stats = []
    for name, start, end in intervals:
        ids_interval = [s for s in IDs if start <= float(s.split('_')[1][:-3]) < end]
        num_ids = len(ids_interval)
        patients_interval = [s.split('_')[0] for s in ids_interval]
        num_unique_patients = len(np.unique(patients_interval))
        stats.append({
            "Interval": name,
            "Num_ECGs": num_ids,
            "Unique_Patients": num_unique_patients
        })
    return pd.DataFrame(stats)


# Make sure all IDs are strings
# Get the set of patient IDs in df_imh
patients_imh = set(s.split('_')[0] for s in df_imh['Laufnummer'].astype(str))

# Filter IDs from the master list
IDs_imh_filtered = [s for s in IDs if s.split('_')[0] in patients_imh]

# Now you can use this filtered list
df_imh_stats = compute_ecg_stats(IDs_imh_filtered)
print(df_imh_stats)

def filter_ids_by_patients(IDs, df_group):
    patients_group = set(s.split('_')[0] for s in df_group['Laufnummer'].astype(str))
    filtered_ids = [s for s in IDs if s.split('_')[0] in patients_group]
    return filtered_ids
# Filter IDs for each group
IDs_imh_filtered = filter_ids_by_patients(IDs, df_imh)
IDs_mvo_filtered = filter_ids_by_patients(IDs, df_mvo)
IDs_none_filtered = filter_ids_by_patients(IDs, df_union_none)

# Compute statistics
df_imh_stats = compute_ecg_stats(IDs_imh_filtered)
df_mvo_stats = compute_ecg_stats(IDs_mvo_filtered)
df_none_stats = compute_ecg_stats(IDs_none_filtered)

# Optionally: Combine all stats into one table
df_all_stats = pd.concat([
    df_imh_stats.assign(Group='IMH'),
    df_mvo_stats.assign(Group='MVO'),
    df_none_stats.assign(Group='None')
], ignore_index=True)

print(df_all_stats)
# Combine all groups


# Save as CSV
df_all_stats.to_csv('./csv/ecg_summary_by_group.csv', index=False)

# %%

# Define time intervals in hours
import pandas as pd
import numpy as np

# Define time intervals in hours
intervals = [
    ("pre-PCI", -np.inf, 0),
    ("0-12h", 0, 12),
    ("12-36h", 12, 36),
    ("36-120h", 36, 120)
]

# Function to compute ECG stats (counts + timings)
def compute_ecg_stats(IDs):
    stats = []
    for name, start, end in intervals:
        ids_interval = [s for s in IDs if start <= float(s.split('_')[1][:-3]) < end]
        times_interval = [float(s.split('_')[1][:-3]) for s in ids_interval]

        num_ids = len(ids_interval)
        patients_interval = [s.split('_')[0] for s in ids_interval]
        num_unique_patients = len(np.unique(patients_interval))

        if times_interval:
            mean_time = np.mean(times_interval)
            median_time = np.median(times_interval)
            q1 = np.percentile(times_interval, 25)
            q3 = np.percentile(times_interval, 75)
            iqr = q3 - q1
        else:
            mean_time = np.nan
            median_time = np.nan
            q1, q3, iqr = np.nan, np.nan, np.nan

        stats.append({
            "Interval": name,
            "Num_ECGs": num_ids,
            "Unique_Patients": num_unique_patients,
            "Mean_Time_h": mean_time,
            "Median_Time_h": median_time,
            "Q1_h": q1,
            "Q3_h": q3,
            "IQR_h": iqr
        })
    return pd.DataFrame(stats)

# Helper: filter IDs by patients in subgroup
def filter_ids_by_patients(IDs, df_group):
    patients_group = set(s.split('_')[0] for s in df_group['Laufnummer'].astype(str))
    filtered_ids = [s for s in IDs if s.split('_')[0] in patients_group]
    return filtered_ids

# IDs for subgroups
IDs_imh_filtered = filter_ids_by_patients(IDs, df_imh)
IDs_mvo_filtered = filter_ids_by_patients(IDs, df_mvo)
IDs_none_filtered = filter_ids_by_patients(IDs, df_union_none)

# IDs for full dataset (df)
IDs_all = filter_ids_by_patients(IDs, df)

# Compute stats
df_imh_stats = compute_ecg_stats(IDs_imh_filtered).assign(Group='IMH')
df_mvo_stats = compute_ecg_stats(IDs_mvo_filtered).assign(Group='MVO')
df_none_stats = compute_ecg_stats(IDs_none_filtered).assign(Group='None')
df_all_stats = compute_ecg_stats(IDs_all).assign(Group='All')

# Combine into one big table
df_stats_combined = pd.concat([
    df_imh_stats,
    df_mvo_stats,
    df_none_stats,
    df_all_stats
], ignore_index=True)

print(df_stats_combined)
df_stats_combined.to_csv("./csv/ECG_stats.csv", index=False)
print("Saved as ECG_stats.csv")
# %%
