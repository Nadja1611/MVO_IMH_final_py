#!/usr/bin/env python
# coding: utf-8
#%%
import os
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from collections import defaultdict, Counter
from sklearn.model_selection import KFold

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_curve, roc_auc_score
#%% Define path
path = './data_paper/'
#%% Load baseline data
ids_before_pci = torch.load('./data_paper/IDs_BEFORE_PCI.pt')
ids_before_pci = [pid.zfill(4) for pid in ids_before_pci]

ecgs_before = torch.load( './data_paper/ECGs_BEFORE_PCI.pt')
mvos_before = torch.load('./data_paper/MVO_IMHs_BEFORE_PCI.pt')

ecgs_sorted = sorted(ids_before_pci)


# Collect matching data
MVO, EKG, ID, MVO_size, IS_size = [], [], [], [], []
for x in ecgs_sorted:
    print(x)
    result = x.lstrip('0').split('_')[0]
    z = x.split('_')[0]
    print(result)


    if  'DS' not in x:
        try:
            MVO_size.append(torch.load(path + 'mvo_volume_percent/' + result +'.pt'))
            IS_size.append(torch.load(path + 'infarct_volume_percent/' + result +'.pt'))
        except:
            MVO_size.append(None)
            IS_size.append(None)
        ID.append(x)
        MVO.append(torch.load(path + 'imh_mvo_before_PCI/' + x ))
        EKG.append(torch.load(path + 'ecg_before_PCI_imh_mvo/' + x))
    else:
        print('does not work for ', result)

# Convert to tensors
EKG = torch.tensor(EKG).float()
MVO = torch.stack(MVO)
ID_before = ID
print(len(MVO))
print(len(IS_size))
print(IS_size)



#%% List available data
ecg_ids = sorted(os.listdir(os.path.join(path, 'ecg_within200h_imh_mvo')))
mri_list = os.listdir(os.path.join(path, 'infarct_volume_percent'))

# Unique patients
unique_patients = sorted(set(f.split('_')[0] for f in ecg_ids))
patient_ids = [f.split('_')[0] for f in ecg_ids]
patient_counts = Counter(patient_ids)
mean_ecgs = sum(patient_counts.values()) / len(patient_counts)

print(f"Number of unique patients: {len(unique_patients)}")
print(f"Mean number of ECGs per patient: {mean_ecgs:.2f}")

#%% Collect matching ECG/MVO data
ecg_ids = os.listdir(os.path.join(path, 'ecg_within200h_imh_mvo'))
ecgs_sorted = sorted(ecg_ids)
len(ecgs_sorted)
# Collect matching data
MVO, EKG, ID = [], [], []
for x in ecgs_sorted:
    print(x)
    result = x.lstrip('0').split('_')[0]
    print(result)


    if  'DS' not in x:
        ID.append(x)

        MVO.append(torch.load(path + 'imh_mvo_within200h/' + x))
        EKG.append(torch.load(path + 'ecg_within200h_imh_mvo/' + x))
    else:
        print('does not work for ', result)

# Convert to tensors
EKG = torch.tensor(EKG).float()
MVO = torch.stack(MVO)
print(len(MVO))




EKG = torch.cat((ecgs_before, EKG))
MVO = torch.cat((mvos_before, MVO))
ID = np.concatenate((ID_before, ID))



ecg_ids = np.concatenate((ecg_ids, ids_before_pci))


#%% Count exact ECG duplicates
count_duplicates = sum(
    1 for i in range(len(EKG)) for j in range(i + 1, len(EKG)) if torch.equal(EKG[i], EKG[j])
)
print("Exactly duplicate ECGs:", count_duplicates)

#%% Hash-based duplicate detection
seen = {}
duplicates = []

for idx, tensor in enumerate(EKG):
    
    tensor_hash = hash(tensor.cpu().numpy().tobytes())
    if tensor_hash in seen:
        print(idx)
        duplicates.append((seen[tensor_hash], idx))
    else:
        seen[tensor_hash] = idx

print("Duplicate tensors found at indices:", duplicates)
print("Total duplicates:", len(duplicates))


#%% Remove ECG duplicates but keep corresponding values
unique_EKG, unique_MVO, unique_ID, unique_MVO_size, unique_IS_size = [], [], [], [], []

for i, tensor in enumerate(EKG):
    found = False
    for j, t in enumerate(unique_EKG):
        if torch.equal(tensor, t):
            print(f"Duplicate found at index {i} (ID: {ID[i]}) — same as unique index {j} (ID: {unique_ID[j]})")
            found = True
            break
    if not found:
        unique_EKG.append(tensor)
        unique_MVO.append(MVO[i])
        unique_ID.append(ID[i])
        # unique_MVO_size.append(MVO_size[i])
        # unique_IS_size.append(IS_size[i])

print("Unique EKG count:", len(unique_EKG))
print("Unique MVO count:", len(unique_MVO))

import pandas as pd

# Lists to collect duplicate info
duplicate_index_list = []
duplicate_id_list = []
original_index_list = []
original_id_list = []

# Re-run the loop to collect duplicate info
unique_EKG, unique_ID = [], []

for i, tensor in enumerate(EKG):
    found = False
    for j, t in enumerate(unique_EKG):
        if torch.equal(tensor, t):
            duplicate_index_list.append(i)
            duplicate_id_list.append(ID[i])
            original_index_list.append(j)
            original_id_list.append(unique_ID[j])
            found = True
            break
    if not found:
        unique_EKG.append(tensor)
        unique_ID.append(ID[i])

# Create a DataFrame
df_duplicates = pd.DataFrame({
    "Duplicate Index": duplicate_index_list,
    "Duplicate ID": duplicate_id_list,
    "Original Index": original_index_list,
    "Original ID": original_id_list
})

# Save to Excel
df_duplicates.to_excel("duplicate_ECG_summary.xlsx", index=False)

print("Saved to 'duplicate_ECG_summary.xlsx'")

#%% Quick ECG plot check
plt.plot(EKG[10][0])
plt.close()
print(ID[11])

#%% Class pattern percentage
pattern_110 = torch.tensor([1, 1, 0])
pattern_100 = torch.tensor([1, 0, 0])

count_110 = sum(torch.equal(x, pattern_110) for x in unique_MVO)
count_100 = sum(torch.equal(x, pattern_100) for x in unique_MVO)

total = count_110 + count_100
if total > 0:
    pct = 100 * count_110 / total
    print(f"Percentage of (1,1,0) among (1,1,0) and (1,0,0): {pct:.2f}%")
else:
    print("No matching patterns found.")



# %%
import os
import re
import numpy as np
import pandas as pd
import torch
from dateutil.relativedelta import relativedelta

# --- Step 1: Extract unique patient IDs from ECG file IDs ---

all_ecgs_ids = ID  # Your list of ECG file IDs, e.g. ['000123_0.5.pt', '000124_1.0.pt', ...]

# Extract patient IDs by splitting and stripping leading zeros
patient_ids = [id.split('_')[0].lstrip('0') for id in all_ecgs_ids]
_, unique_indices = np.unique(patient_ids, return_index=True)
unique_patient_ids = np.array(patient_ids)[np.sort(unique_indices)]

print("Unique patient IDs:", unique_patient_ids)

patient_ids_with_time = [id.lstrip('0') for id in unique_ID]

# --- Step 2: Load and merge Excel files ---

excel_file = '../excels/mvo_clean_labels.xlsx'
excel_file_master = '../excels/Mastertabelle Stand 15.06.2025.xlsx'
output_file = '../excels/IMH_revasc_time_all.xlsx'

# Load data
df = pd.read_excel(excel_file)
df_master = pd.read_excel(excel_file_master)

# Convert Revasc_time to datetime, handle errors gracefully
df_master['Revasc_time'] = pd.to_datetime(df_master['Revasc_time'], format='%d.%m.%y %H:%M', errors='coerce')

# Get all columns from df_master that contain 'Troponin' in their name
troponin_cols = [col for col in df_master.columns if 'Troponin' in col]

# Define merge columns, combining fixed ones and troponin-related columns
merge_cols = ['Laufnummer', 'Name', 'Revasc_time', 'TIMI_pre', 'TIMI_risk_score',
              'CRP_admission', 'Family_History_KHK_Nein_0_Ja_1', 'Diabetes_Mellitus_vorInfarkt_Nein_0_Ja_1',
              'LVEF_MR_BL', 'Hypertonie_vorInfarkt_Nein_0_Ja_1', 'Geschlecht_Female_0_Male_1',
              'Infarktlokalisation_(0:_non-anterior,_1:_Anterior=LAD,_2:_unbekannt_=_keine_CAG_und_EKG_unklar,_3:_diffuse_KHK/oberfl._Wandveränderungen)',
              'Killip_admission', 'Aufnahme_Fibrinogen_BL', 'NT-proBNP_admission_minutes_post_PCI',
              'IMH_BL_Nein=0_Ja=1', 'CNN_MVO_BL_ml', 'late_MVO_in_%_LVMM',
              'D-Dimer_BL', 'Echo_BL_LVEDD_mm', 'late_MVO_in_%_LVMM_Circle',
              'CNN_Infarkt_BL_ml', 'CNN_Rel_Infarkt_BL_%'] + troponin_cols

# Drop duplicates in case 'Troponin_T_peak' or others are already included
merge_cols = list(set(merge_cols))

# Merge
df_merged = df.merge(df_master[merge_cols], on='Laufnummer', how='left')

# Drop rows without Laufnummer (if any)
df_merged = df_merged.dropna(subset=['Laufnummer'])

# Save merged data
df_merged.to_excel(output_file, index=False)
print(f"Merged data saved to {output_file}")

# Reload to ensure consistent types
df_merged = pd.read_excel(output_file)


# --- Step 3: Filter df_merged by patient IDs from ECG data ---

# Extract Laufnummer from ECG IDs (leading zeros stripped)
filtered_laufnummer = np.unique([id.split('_')[0].lstrip('0') for id in all_ecgs_ids])
filtered_laufnummer = filtered_laufnummer.astype(str)

# Ensure Laufnummer in df_merged is string and strip leading zeros for consistency
df_merged['Laufnummer'] = df_merged['Laufnummer'].astype(str).apply(lambda x: str(int(x)))

# Filter df_merged rows with Laufnummer in filtered list
df_filtered = df_merged[df_merged['Laufnummer'].isin(filtered_laufnummer)]

# Save filtered DataFrame
filtered_output = '../excels/IMH_revasc_time_filtered.xlsx'
df_filtered.to_excel(filtered_output, index=False)
print(f"Filtered DataFrame saved to {filtered_output}")
print(f"Filtered DataFrame contains {len(df_filtered)} rows.")


# --- Step 4: Find common Laufnummer entries between filtered and merged datasets ---

laufnummer_list = df_merged['Laufnummer'].tolist()
laufnummer_list = [str(int(x)) for x in laufnummer_list]

filtered_laufnummer = [str(int(x)) for x in filtered_laufnummer]

common_laufnummer = set(filtered_laufnummer).intersection(set(laufnummer_list))
print(f"Number of common Laufnummer entries: {len(common_laufnummer)}")

# Filter merged df by common Laufnummer entries
df_final = df_merged[df_merged['Laufnummer'].isin(common_laufnummer)]

final_output = '../excels/IMH_revasc_time_common.xlsx'
df_final.to_excel(final_output, index=False)
print(f"Final filtered DataFrame saved to {final_output}")




# %%
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest
from dateutil.relativedelta import relativedelta

# --- ASSUMPTION: df_final is already defined ---

# 1) (Re)compute age_exact if needed
def compute_age(row):
    b, r = row['Geburtsdatum'], row['Revasc_time']
    if pd.isna(b) or pd.isna(r) or (r < b):
        return np.nan
    rd = relativedelta(r, b)
    return rd.years + rd.months/12 + rd.days/365.25

df_final['age_exact'] = df_final.apply(compute_age, axis=1)

# 2) Prepare masks
mask_all     = df_final['age_exact'].notna()
mask_mvo     = df_final['LATE_MVO_BL,_nein:0,_ja:1,_nicht_sicher:3,2_:_nicht_durchgeführt,4:_noch_auszuwerten'] == 1
mask_no_imh  = mask_mvo & (df_final['IMH_BL_Nein=0_Ja=1'] == 0)
mask_imh     = mask_mvo & (df_final['IMH_BL_Nein=0_Ja=1'] == 1)
mask_no_mvo  = ~mask_mvo
mask_neither = mask_no_mvo & (df_final['IMH_BL_Nein=0_Ja=1'] == 0)

groups = [
    ("All Patients",        mask_all),
    ("MVO, No IMH",         mask_no_imh),
    ("MVO with IMH",        mask_imh),
    ("No MVO",              mask_no_mvo),
    ("Neither MVO nor IMH", mask_neither),
]

# 3) Extended summary statistics
rows = []

# Optional: readable labels for localisation values
localisation_labels = {
    0: 'non-anterior',
    1: 'anterior/LAD',
    2: 'unbekannt',
    3: 'diffuse KHK/oberfl. Wandveränderungen'
}
local_col = 'Infarktlokalisation_(0:_non-anterior,_1:_Anterior=LAD,_2:_unbekannt_=_keine_CAG_und_EKG_unklar,_3:_diffuse_KHK/oberfl._Wandveränderungen)'

def summarize_series(series):
    if len(series):
        return f"{series.mean():.1f} [{series.quantile(0.25):.1f}, {series.quantile(0.75):.1f}]"
    else:
        return ""

for label, mask in groups:
    subset = df_final.loc[mask]
    
    ages = subset['age_exact'].dropna()
    troponin = subset['Troponin_T_peak'].dropna()
    crp = subset['CRP_admission'].dropna()
    n_total = len(subset)
    
    # Raw counts and percentages for infarct localization
    loc_counts_raw = subset[local_col].value_counts().sort_index()
    loc_counts_perc = subset[local_col].value_counts(normalize=True).sort_index() * 100
    
    localization_str = "; ".join([
        f"{localisation_labels.get(int(k), k)}: {loc_counts_raw.get(k, 0)} ({loc_counts_perc.get(k, 0):.1f}%)"
        for k in sorted(set(loc_counts_raw.index) | set(loc_counts_perc.index))
    ]) if n_total else ""
    
    row = {
        'Group':        label,
        'N':            n_total,
        'Age [Q1, Q3]': summarize_series(ages),
        'Troponin [Q1, Q3]': summarize_series(troponin),
        'CRP [Q1, Q3]': summarize_series(crp),
        '% Male':       f'{(subset["Geschlecht_Female_0_Male_1"] == 1).sum()} ({(subset["Geschlecht_Female_0_Male_1"] == 1).mean() * 100:.1f}%)' if n_total else '',
        '% Hypertonie': f'{(subset["Hypertonie_vorInfarkt_Nein_0_Ja_1"] == 1).sum()} ({(subset["Hypertonie_vorInfarkt_Nein_0_Ja_1"] == 1).mean() * 100:.1f}%)' if n_total else '',
        '% Diabetes':   f'{(subset["Diabetes_Mellitus_vorInfarkt_Nein_0_Ja_1"] == 1).sum()} ({(subset["Diabetes_Mellitus_vorInfarkt_Nein_0_Ja_1"] == 1).mean() * 100:.1f}%)' if n_total else '',
        '% FamHist KHK': f'{(subset["Family_History_KHK_Nein_0_Ja_1"] == 1).sum()} ({(subset["Family_History_KHK_Nein_0_Ja_1"] == 1).mean() * 100:.1f}%)' if n_total else '',
        'Killip [Q1, Q3]': summarize_series(subset['Killip_admission'].dropna()),
        'Localisation (%)': localization_str
    }
    rows.append(row)

# 4) Create DataFrame and display
summary = pd.DataFrame(rows)
pd.set_option('display.max_columns', None)
print(summary.to_string(index=False))


# %%


# %%


folders = {
    'mvo_volume_percent': './data_paper/mvo_volume_percent',
    'mvo_volume': './data_paper/mvo_volume',
    'infarct_volume_percent': './data_paper/infarct_volume_percent',
    'infarct_volume': './data_paper/infarct_volume',
    # Add more folders as needed
}


for col_name, folder_path in folders.items():
    values = []
    print(folder_path)
    for laufnummer in df_final['Laufnummer']:
        print(os.listdir(folder_path))
        pt_path = os.path.join(folder_path, f"{laufnummer}.pt")
        if os.path.exists(pt_path):
            val = np.round(torch.load(pt_path),3)
            # Convert tensor to a float or int if it's a 0-dim tensor
            if isinstance(val, torch.Tensor) and val.numel() == 1:
                val = val.item()
        else:
            print(laufnummer, folder_path)
            val = None  # Missing value
        values.append(val)
    
    df_final[col_name] = values  # Add new column

# Save updated Excel
df_final.to_excel(output_file, index=False)
print(f"Updated Excel saved with additional columns from tensors: {output_file}")
# %% Now we add the timing of ecg after pci

import pandas as pd
import numpy as np
import re

# Example ECG filenames
ecg_files = ID

# Extract earliest ECG time per patient
earliest_ecg = {}
for file in ecg_files:
    match = re.match(r'(\d+)_([\d.]+)\.pt', file)
    if match:
        patient_id = match.group(1).lstrip('0')  # Match Laufnummer format
        time = float(match.group(2))
        if patient_id not in earliest_ecg or time < earliest_ecg[patient_id]:
            earliest_ecg[patient_id] = time

# Map to DataFrame
df_merged['ecg_time_after_event'] = df_merged['Laufnummer'].astype(str).map(earliest_ecg)

# Compute statistics
times = pd.Series(list(earliest_ecg.values()))
mean_time = times.median()
quantiles = times.quantile([0.25, 0.5, 0.75])

print(f"Mean earliest ECG time: {mean_time:.2f} hours")
print("Quantiles:")
print(quantiles)

# Save updated DataFrame
df_merged.to_excel(output_file, index=False)
print(f"Updated Excel saved: {output_file}")


# %%
import pandas as pd

# Load Excel file
df = df_final # assuming df_merged is already loaded

# Ensure relevant columns are present
required_cols = [
    'Laufnummer', 
    'CNN_Rel_Infarkt_BL_%', 
    'mvo_volume_percent', 
    'IMH_BL_Nein=0_Ja=1', 
    'LATE_MVO_BL,_nein:0,_ja:1,_nicht_sicher:3,2_:_nicht_durchgeführt,4:_noch_auszuwerten'
]
assert all(col in df.columns for col in required_cols), "Missing required columns"

# Clean data
df_clean = df.dropna(subset=required_cols)

# Group definitions
conditions = {
    "Group 1 (IMH=1 and MVO=1)": 
        (df_clean['IMH_BL_Nein=0_Ja=1'] == 1) & 
        (df_clean['LATE_MVO_BL,_nein:0,_ja:1,_nicht_sicher:3,2_:_nicht_durchgeführt,4:_noch_auszuwerten'] == 1),
    "Group 2 (IMH=0 and MVO=1)": 
        (df_clean['IMH_BL_Nein=0_Ja=1'] == 0) & 
        (df_clean['LATE_MVO_BL,_nein:0,_ja:1,_nicht_sicher:3,2_:_nicht_durchgeführt,4:_noch_auszuwerten'] == 1),
    "Group 3 (IMH=0 and MVO=0)": 
        (df_clean['IMH_BL_Nein=0_Ja=1'] == 0) & 
        (df_clean['LATE_MVO_BL,_nein:0,_ja:1,_nicht_sicher:3,2_:_nicht_durchgeführt,4:_noch_auszuwerten'] == 0),
    "All patients": df_clean.index == df_clean.index
}

# Collect statistics
stats = {}

for group_name, condition in conditions.items():
    group_data = df_clean.loc[condition]

    infarct = group_data['CNN_Rel_Infarkt_BL_%']
    mvo = group_data['mvo_volume_percent']

    stats[group_name] = {
        'N': len(group_data),
        'Infarct Mean': infarct.mean(),
        'Infarct 25%': infarct.quantile(0.25),
        'Infarct Median': infarct.median(),
        'Infarct 75%': infarct.quantile(0.75),
        'MVO Mean': mvo.mean(),
        'MVO 25%': mvo.quantile(0.25),
        'MVO Median': mvo.median(),
        'MVO 75%': mvo.quantile(0.75)
    }

# Display as DataFrame
stats_df = pd.DataFrame(stats).T.round(2)
print(stats_df)


# %%
import pandas as pd
import numpy as np
import re

# Example ECG filenames
ecg_files = ID  # list of ECG file names like "01234_120.5.pt"

# Step 1: Extract earliest ECG time and count per patient
earliest_ecg = {}
ecg_counts = {}

for file in ecg_files:
    match = re.match(r'(\d+)_([\d.]+)\.pt', file)
    if match:
        patient_id = match.group(1).lstrip('0')  # match Laufnummer format
        time = float(match.group(2))
        
        # Track earliest ECG
        if patient_id not in earliest_ecg or time < earliest_ecg[patient_id]:
            earliest_ecg[patient_id] = time

        # Count ECGs
        ecg_counts[patient_id] = ecg_counts.get(patient_id, 0) + 1

# Step 2: Map earliest ECG time and count to the DataFrame
df_merged['Laufnummer_str'] = df_merged['Laufnummer'].astype(str)
df_merged['ecg_time_after_event'] = df_merged['Laufnummer_str'].map(earliest_ecg)
df_merged['ecg_count'] = df_merged['Laufnummer_str'].map(ecg_counts)

# Step 3: Compute basic global stats
times = pd.Series(list(earliest_ecg.values()))
mean_time = times.median()
quantiles = times.quantile([0.25, 0.5, 0.75])

print(f"Median earliest ECG time: {mean_time:.2f} hours")
print("ECG time quantiles:")
print(quantiles)

# Step 4: Define group conditions
df = df_merged  # renamed for consistency
required_cols = [
    'Laufnummer', 
    'CNN_Rel_Infarkt_BL_%', 
    'IMH_BL_Nein=0_Ja=1', 
    'LATE_MVO_BL,_nein:0,_ja:1,_nicht_sicher:3,2_:_nicht_durchgeführt,4:_noch_auszuwerten',
    'ecg_count'
]
df_clean = df.dropna(subset=required_cols)

conditions = {
    "Group 1 (IMH=1 and MVO=1)": 
        (df_clean['IMH_BL_Nein=0_Ja=1'] == 1) & 
        (df_clean['LATE_MVO_BL,_nein:0,_ja:1,_nicht_sicher:3,2_:_nicht_durchgeführt,4:_noch_auszuwerten'] == 1),
    "Group 2 (IMH=0 and MVO=1)": 
        (df_clean['IMH_BL_Nein=0_Ja=1'] == 0) & 
        (df_clean['LATE_MVO_BL,_nein:0,_ja:1,_nicht_sicher:3,2_:_nicht_durchgeführt,4:_noch_auszuwerten'] == 1),
    "Group 3 (IMH=0 and MVO=0)": 
        (df_clean['IMH_BL_Nein=0_Ja=1'] == 0) & 
        (df_clean['LATE_MVO_BL,_nein:0,_ja:1,_nicht_sicher:3,2_:_nicht_durchgeführt,4:_noch_auszuwerten'] == 0),
    "All patients": df_clean.index == df_clean.index
}

# Step 5: Compute stats per group
stats = {}

for group_name, condition in conditions.items():
    group_data = df_clean.loc[condition]

    infarct = group_data['CNN_Rel_Infarkt_BL_%']
    ecg_count = group_data['ecg_count']

    stats[group_name] = {
        'N': len(group_data),
        'Infarct Mean': infarct.mean(),
        'Infarct 25%': infarct.quantile(0.25),
        'Infarct Median': infarct.median(),
        'Infarct 75%': infarct.quantile(0.75),
        'ECG Count Mean': ecg_count.mean(),
        'ECG Count 25%': ecg_count.quantile(0.25),
        'ECG Count Median': ecg_count.median(),
        'ECG Count 75%': ecg_count.quantile(0.75),
    }

# Step 6: Display or save
stats_df = pd.DataFrame(stats).T.round(2)
print(stats_df)

# %% analyze troponin table, and extracting troponin for different timepoints in a corresponding ecg window
import pandas as pd


# Ensure datetime conversion for Revasc_time
df_final['Revasc_time'] = pd.to_datetime(df_final['Revasc_time'], errors='coerce')

# Identify all Troponin_T_*_wann columns
troponin_cols = [col for col in df_final.columns if col.startswith('Troponin_T_') and col.endswith('_wann')]

# Dictionary to store mean time differences
mean_time_differences = {}

# Loop through each Troponin time column and compute mean time difference
for col in troponin_cols:
    print(col)
    # Convert to datetime
    df_final[col] = pd.to_datetime(df_final[col], errors='coerce')

    # Drop rows with NaT in either column
    valid_rows = df_final.dropna(subset=[col, 'Revasc_time'])
    #print(col)
    # Compute time delta in hours
    time_deltas = (valid_rows[col]-valid_rows['Revasc_time']).dt.total_seconds() / 3600
   # print(time_deltas)
    # Compute mean and store
    mean_hours = time_deltas.mean()
    mean_time_differences[col] = time_deltas

# Print results
#for col, mean_diff in mean_time_differences.items():
 #   print(f"Mean time difference between {col} and Revasc_time: {mean_diff:.2f} hours")

# %%
np.mean(mean_time_differences['Troponin_T_6h_wann'])
# %%

from datetime import timedelta

# Ensure datetime conversion for Revasc_time
df_final['Revasc_time'] = pd.to_datetime(df_final['Revasc_time'], errors='coerce')

# Identify all relevant Troponin_T_*_wann columns
troponin_time_cols = [col for col in df_final.columns if col.startswith('Troponin_T_') and col.endswith('_wann')]
troponin_value_cols = [
    col for col in df_final.columns
    if col.startswith('Troponin_T_') and
    not col.endswith('_wann') and
    'to_peak' not in col and
    not col.endswith('_minutes_after_symptom_onset')
]
# Create a filtered DataFrame with all rows where at least one Troponin time is <6h after Revasc_time
filtered_rows = []

for col in troponin_time_cols:
    # Ensure datetime conversion
    df_final[col] = pd.to_datetime(df_final[col], errors='coerce')

    # Compute time delta
    time_deltas = (df_final[col] - df_final['Revasc_time']).dt.total_seconds() / 3600  # in hours
    # Filter condition: delta is > 0 and < 6 hours
    mask = (time_deltas > 0) & (time_deltas < 6)

    # Optional: Add column name to track which column matched
    filtered_subset = df_final[mask].copy()
    filtered_subset['Matched_Troponin_time_col'] = col

    # Append to list
    filtered_rows.append(filtered_subset)

# Concatenate all filtered rows (could be overlapping if a patient has multiple valid columns)
df_troponin_under_6h = pd.concat(filtered_rows, ignore_index=True)

# Now `df_troponin_under_6h` contains all Troponin values < 6h post-Revasc_time

# %%
# Assuming your list is stored in unique_EKG

# %%


# %%
# we now prepare our training data such that we have a dictionary of labels, infarct size and troponin , corresponing ECGs and patient IDs
# First we choose the correct troponin value corresponding to the time closest of ECG time point, maximum values of troponin values of this and time before
ID = unique_ID
ECG = unique_EKG
labels = unique_MVO



# Filter columns that match the pattern 'Troponin_T_..._wann'
troponin_cols = [col for col in df_final.columns if re.match(r'Troponin_T_.*_wann', col)]

# Get the filtered DataFrame
df_troponin = df_final[troponin_cols]
df_revasc = df_final['Revasc_time']
values_revasc = df_revasc.values
values_troponin = df_troponin.values
# %%
num_nans = df_troponin.isna().sum().sum()



# %%
import pandas as pd
import numpy as np
# Store results here
result = []
time_value_pairs = []  # <-- move inside the loop!

for idx, row in df_final.iterrows():
    revasc_time = row['Revasc_time']
    mvo = row['LATE_MVO_BL,_nein:0,_ja:1,_nicht_sicher:3,2_:_nicht_durchgeführt,4:_noch_auszuwerten']
    print(revasc_time)
    imh = row['IMH_BL_Nein=0_Ja=1']
    id = row['Laufnummer']


    # Match each time col to corresponding value col
    for time_col in troponin_time_cols:
        base_name = time_col.replace('_wann', '')
        print(time_col)
        matching_value_cols = [col for col in troponin_value_cols if base_name in col]
        
        if matching_value_cols and 'post_PCI' not in matching_value_cols:
            print('ID', id)

            value_col = matching_value_cols[0]
            troponin_time = pd.to_datetime(row[time_col], errors='coerce')
            print(value_col)
            troponin_value = row[value_col]
            
            if pd.notnull(troponin_time) and pd.notnull(troponin_value):
                print('hey')
                delta_hours = (troponin_time - revasc_time).total_seconds() / 3600.0
                
                if -25< delta_hours < 0: #or value_col == 'Troponin_T_peak_minutes_after_symptom_onset':
                    print(troponin_time)
                    print('before')
                    print(troponin_value)
                    group = 'before'
                elif 0 <= delta_hours <= 24:
                    group = '0–24h'
                elif 24 < delta_hours <= 72:
                    group = '24-72h'
                elif 72 < delta_hours:
                    group = '>72h'    

                print('id, ', id)
                time_value_pairs.append((group, id, troponin_value, row['Troponin_T_peak'], delta_hours,mvo,imh))

    # Optional: group max values here if needed
max_per_patient = {}

# Iterate over time_value_pairs
for tup in time_value_pairs:
    timepoint = tup[0]
    patient_id = tup[1]
    raw_value = tup[2]
    mvo = tup[-2]
    imh = tup[-1]
    peak_trop = tup[3]

    # Clean and convert value to float
    try:
        if isinstance(raw_value, str):
            cleaned_value = float(raw_value.replace(" ", "").replace(",", "."))
        else:
            cleaned_value = float(raw_value)
    except (ValueError, TypeError):
        continue  # Skip invalid conversions

    # Update max troponin per patient if necessary
    if (
        patient_id not in max_per_patient
        or cleaned_value > max_per_patient[patient_id]['Troponin_max']
    ):
        max_per_patient[patient_id] = {
            'Troponin_max': cleaned_value,
            'MVO': mvo,
            'IMH': imh,
            'peak': peak_trop
        }



print(max_per_patient)
#%%

# %%

troponin_before = {}

for tup in time_value_pairs:
    timepoint = tup[0]
    patient_id = tup[1]
    raw_value = tup[2]
    mvo = tup[-2]
    imh = tup[-1]
    delta = tup[-3]

    if timepoint.lower() == 'before':
        # Clean and convert value to float
        try:
            if isinstance(raw_value, str):
                cleaned_value = float(raw_value.replace(" ", "").replace(",", "."))
            else:
                cleaned_value = float(raw_value)
        except ValueError:
            continue  # Skip invalid conversions

        troponin_before[patient_id] = {
            'Troponin_before': cleaned_value,
            'MVO': mvo,
            'IMH': imh,

            'time_delta':delta
        }

print(len(troponin_before))



# %%
# Filter condition: first element is 'before' and 5th element is negative

# Output result
print("Filtered tuples:")
for item in troponin_before:
    print(item)



# %% how many overlaps are between pre PCI ecg s and pre pci troponin
patient_ids_trop_before = [item for item in troponin_before]
pat_list_ecgs_before = [f.split('_')[0].lstrip('0') for f in ids_before_pci]
set_trop_before = set(patient_ids_trop_before)
set_ecgs_before = set(pat_list_ecgs_before)


# Find the intersection
overlap = set_trop_before.intersection(set_ecgs_before)

# Number of overlapping elements
num_overlap = len(overlap)

print(f"Number of overlapping patient IDs: {num_overlap}")

# %%
ECGs_before_with_tropoin = ecgs_before
pat_list_ecgs_before = [f.split('_')[0].lstrip('0') for f in ids_before_pci]
ID_ecg_with_troponin_before = []
ECG_with_troponin_before = []
MVO_with_troponin_before = []
Troponin_before = []
IDs_before_with_troponin = pat_list_ecgs_before
MVOs_before_with_troponin = mvos_before
IDs_before_with_times = []

for i in range(len(pat_list_ecgs_before)):
    pat_id = str(pat_list_ecgs_before[i])  # convert to string to match keys in dict
    if pat_id in overlap:
        ID_ecg_with_troponin_before.append(pat_list_ecgs_before[i])
        ECG_with_troponin_before.append(ECGs_before_with_tropoin[i])
        MVO_with_troponin_before.append(MVOs_before_with_troponin[i])
        IDs_before_with_times.append(ids_before_pci[i])

        if pat_id in troponin_before and 'Troponin_before' in troponin_before[pat_id]:
            Troponin_before.append(troponin_before[pat_id]['Troponin_before'])
        else:
            Troponin_before.append(np.nan)


# First, convert everything to NumPy arrays (handling NaNs properly)
# Troponin_before may contain NaNs, so we use float32
troponin_tensor_before = torch.tensor(np.array(Troponin_before, dtype=np.float32))

# ECGs are likely arrays or signal vectors; assuming each is already a NumPy array of the same shape
# If not, let me know — we may need to pad or truncate
ecg_tensor_before = torch.stack([torch.tensor(ecg, dtype=torch.float32) for ecg in ECG_with_troponin_before])

# MVOs are assumed to be binary (0 or 1)
mvo_tensor_before = torch.stack(MVO_with_troponin_before)
# IDs as strings cannot be converted to tensors directly; you can keep them as a list
id_tensor_before = ID_ecg_with_troponin_before  # remains a list of strings

data_dict = {
    "troponin": troponin_tensor_before,          # shape [N]
    "ecg": ecg_tensor_before,                    # shape [N, ...]
    "mvo": mvo_tensor_before,                    # shape [N, 1] or [N]
    "id": id_tensor_before,
    "id_time": IDs_before_with_times                                              # list of patient ID strings
}

# Save to file
torch.save(data_dict, "./Troponin_ECG/ecg_troponin_data_before_pci.pt")


#%%
# Reshape X
X = troponin_tensor_before


# Get the unique values in X and their indices in the original array
X = X.reshape(-1,1)
# Index y using the indices of the unique values in X
y = mvo_tensor_before[:, 1]
#y = y[unique_indices]
y = y.reshape(-1,1)
# Fit logistic regression
model = LogisticRegression()
model.fit((X), y)

# Predict probabilities for the positive class (class 1)
y_probs = model.predict_proba(X)[:, 0]

# Compute AUC
auc = roc_auc_score((y), (y_probs))
print(f"AUC: {auc:.4f}")
from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt

fpr, tpr, _ = roc_curve(y, y_probs)
plt.plot(fpr, tpr, label=f"AUC = {auc:.2f}")
plt.plot([0, 1], [0, 1], 'k--')  # Random guess line
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)
plt.show()
import matplotlib.pyplot as plt
import seaborn as sns

X_flat = X.flatten()
y_flat = y.flatten()

plt.figure(figsize=(8, 4))
sns.stripplot(x=y_flat, y=X_flat, jitter=True, alpha=0.7)
plt.xlabel("MVO class (0 or 1)")
plt.ylabel("Troponin value")
plt.title("Troponin values by MVO class")
plt.grid(True)
plt.show()

plt.figure(figsize=(6, 4))
sns.boxplot(x=y_flat, y=X_flat)
plt.xlabel("MVO class (0 or 1)")
plt.ylabel("Troponin value")
plt.title("Troponin value distribution by MVO class")
plt.grid(True)
plt.show()


plt.figure(figsize=(6, 5))
plt.scatter(X, y, alpha=0.5)
plt.xlabel("Troponin")
plt.ylabel("MVO")
plt.title("Scatter plot: Troponin vs MVO")
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 4))
sns.histplot(X_flat[y_flat==0], label='Class 0', kde=True, color='blue')
sns.histplot(X_flat[y_flat==1], label='Class 1', kde=True, color='red')
plt.xlabel("Troponin")
plt.title("Troponin distribution by class")
plt.legend()
plt.show()



# %%


# %%


# %%


# %%
import pandas as pd
import os

# Path to master file
excel_file_master = '../excels/Mastertabelle Stand 15.06.2025.xlsx'

# Load the Excel file
df = pd.read_excel(excel_file_master)

# Select 'Laufnummer' and all columns containing 'Troponin' (case-insensitive)
troponin_columns = [col for col in df.columns if 'troponin' in col.lower()]
columns_to_extract = ['Laufnummer'] + troponin_columns + ['Revasc_time'] + ['LATE_MVO_BL,_nein:0,_ja:1,_nicht_sicher:3,2_:_nicht_durchgeführt,4:_noch_auszuwerten'] + ['IMH_BL_Nein=0_Ja=1']

# Extract relevant columns
df_troponin = df[columns_to_extract]

# Define output path in the same folder
output_path = os.path.join(os.path.dirname(excel_file_master), 'Troponin.xlsx')

# Save to Excel
df_troponin.to_excel(output_path, index=False)

print(f"Troponin data saved to: {output_path}")


# %%

# Column names
target_col = "LATE_MVO_BL,_nein:0,_ja:1,_nicht_sicher:3,2_:_nicht_durchgeführt,4:_noch_auszuwerten"
predictor_col = "Troponin_T_peak"

# Filter only binary cases (0 and 1)
df = df[df[target_col].isin([0, 1])]

# Drop missing values in predictor or target
df = df.dropna(subset=[predictor_col, target_col])

# Convert target to integer explicitly
df[target_col] = df[target_col].astype(int)

# Define features and target
X = df[[predictor_col]]  # Make sure X is 2D
y = df[target_col]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)

# Fit logistic regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Logistic regression curve
x_vals = np.linspace(X[predictor_col].min(), X[predictor_col].max(), 300).reshape(-1, 1)
y_probs_curve = model.predict_proba(x_vals)[:, 1]

plt.figure(figsize=(8, 5))
plt.scatter(X, y, alpha=0.4, label="Data")
plt.plot(x_vals, y_probs_curve, color='red', label="Logistic Curve")
plt.xlabel("Troponin_T_peak")
plt.ylabel("Probability of LATE_MVO_BL = 1")
plt.title("Logistic Regression Curve")
plt.legend()
plt.grid(True)
plt.show()

# ROC Curve
y_probs = model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_probs)
auc = roc_auc_score(y_test, y_probs)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc:.3f})', color='blue')
plt.plot([0, 1], [0, 1], 'k--', label='Random Chance')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()
# %%

# Column names
target_col = "LATE_MVO_BL,_nein:0,_ja:1,_nicht_sicher:3,2_:_nicht_durchgeführt,4:_noch_auszuwerten"
predictor_col = "Troponin_T_admission"

# Filter only binary cases (0 and 1)
df = df[df[target_col].isin([0, 1])]

# Drop missing values in predictor or target
df = df.dropna(subset=[predictor_col, target_col])

# Convert target to integer explicitly
df[target_col] = df[target_col].astype(int)

# Define features and target
X = df[[predictor_col]]  # Make sure X is 2D
y = df[target_col]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)

# Fit logistic regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Logistic regression curve
x_vals = np.linspace(X[predictor_col].min(), X[predictor_col].max(), 300).reshape(-1, 1)
y_probs_curve = model.predict_proba(x_vals)[:, 1]

plt.figure(figsize=(8, 5))
plt.scatter(X, y, alpha=0.4, label="Data")
plt.plot(x_vals, y_probs_curve, color='red', label="Logistic Curve")
plt.xlabel("Troponin_T_admission")
plt.ylabel("Probability of LATE_MVO_BL = 1")
plt.title("Logistic Regression Curve")
plt.legend()
plt.grid(True)
plt.show()

# ROC Curve
y_probs = model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_probs)
auc = roc_auc_score(y_test, y_probs)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc:.3f})', color='blue')
plt.plot([0, 1], [0, 1], 'k--', label='Random Chance')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()
# %%
# Define all Troponin measurement columns and their post-PCI time columns
df = df_troponin
timepoints = {
    "Troponin_T_admission": 0,  # assumed to be before PCI
    "Troponin_T_6h": 6 * 60,
    "Troponin_T_12h": 12 * 60,
    "Troponin_T_24h": 24 * 60,
    "Troponin_T_48h": 48 * 60,
    "Troponin_T_72h": 72 * 60,
    "Troponin_T_96h": 96 * 60,
}

# Convert to dataframe for iteration
tp_df = pd.DataFrame.from_dict(timepoints, orient='index', columns=['minutes'])
df["Troponin_T_admission_wann"] = pd.to_datetime(df["Troponin_T_admission_wann"], format="%d.%m.%Y  %H:%M:%S", errors="coerce")
df["Revasc_time"] = pd.to_datetime(df["Revasc_time"], format="%d.%m.%Y  %H:%M:%S", errors="coerce")
df["Troponin_T_peak_wann"] = pd.to_datetime(df["Troponin_T_peak_wann"], format="%d.%m.%Y  %H:%M:%S", errors="coerce")

# Final result list
summary_rows = []
for idx, row in df.iterrows():
    summary = {'Laufnummer': row['Laufnummer']}

    # Extract peak value and time
    peak_value = row.get("Troponin_T_peak", np.nan)
    peak_time = row.get("Troponin_T_peak_wann", np.nan)
    print(peak_time)
    # Admission Troponin only if before PCI
    admission_time = row.get("Troponin_T_admission_wann")
    pci_time = row.get("Revasc_time")
    if pd.notna(admission_time) and pd.notna(pci_time) and admission_time <= pci_time:
        print(f'for {row['Laufnummer']} we have trop before!!!!!')
        summary['Troponin_before_PCI'] = row.get("Troponin_T_admission", np.nan)
    else:
        summary['Troponin_before_PCI'] = np.nan

    # Calculate time since PCI for peak
    peak_time_minutes_post_PCI = (
        (peak_time - pci_time).total_seconds() / 60.0
        if pd.notna(peak_time) and pd.notna(pci_time)
        else np.nan
    )

    # Define intervals
    intervals = {
        'Troponin_0_to_6h': (0, 6 * 60),
        'Troponin_6h_to_24h': (6 * 60, 24 * 60),
        'Troponin_24h_to_72h': (24 * 60, 72 * 60),
        'Troponin_after_72h': (72 * 60, np.inf),
    }

    for label, (start, end) in intervals.items():
        selected = np.nan

        #if pd.notna(peak_time_minutes_post_PCI) and start <= peak_time_minutes_post_PCI < end:
       #     selected = peak_value
       # else:
        candidates = []
        for tp_name, tp_time in timepoints.items():
            tp_value = row.get(tp_name, np.nan)
            tp_post_pci = row.get(tp_name + "_minutes_post_PCI", np.nan)
            if pd.notna(tp_post_pci) and start <= tp_post_pci < end:
                candidates.append(tp_value)
                print(candidates)

            if candidates:
                candidates_numeric = pd.to_numeric(candidates, errors='coerce')
                selected = np.nanmax(candidates_numeric) if not np.all(np.isnan(candidates_numeric)) else np.nan
        summary[label] = selected

    summary_rows.append(summary)

# Create DataFrame and save
summary_df = pd.DataFrame(summary_rows)
summary_df.to_excel("../excels/troponin_summary_by_time_interval.xlsx", index=False)
# %%
# Load the summary Excel file
df_summary = pd.read_excel("../excels/troponin_summary_by_time_interval.xlsx")

# Extract patient IDs with a valid Troponin_before_PCI value
patient_ids_trop_before = df_summary.loc[
    df_summary["Troponin_before_PCI"].notna(), "Laufnummer"
].astype(str).tolist()

# Optional: print or inspect
print(patient_ids_trop_before)
pat_list_ecgs_before = [f.split('_')[0].lstrip('0') for f in ids_before_pci]
set_trop_before = set(patient_ids_trop_before)
set_ecgs_before = set(pat_list_ecgs_before)


# Find the intersection
overlap = set_trop_before.intersection(set_ecgs_before)

# Number of overlapping elements
num_overlap = len(overlap)

print(f"Number of overlapping patient IDs: {num_overlap}")
# %%
ECGs_before_with_tropoin = ecgs_before
pat_list_ecgs_before = [f.split('_')[0].lstrip('0') for f in ids_before_pci]
df_summary = pd.read_excel("../excels/troponin_summary_by_time_interval.xlsx")
df_summary["Laufnummer_stripped"] = df_summary["Laufnummer"].astype(str).str.lstrip("0")

# Create a dict for fast lookup: {Laufnummer: Troponin_before_PCI}
trop_lookup = dict(zip(df_summary["Laufnummer_stripped"], df_summary["Troponin_before_PCI"]))

# Prepare lists
ID_ecg_with_troponin_before = []
ECG_with_troponin_before = []
MVO_with_troponin_before = []
Troponin_before = []
IDs_before_with_times = []

# Strip leading zeros from IDs
pat_list_ecgs_before = [f.split('_')[0].lstrip('0') for f in ids_before_pci]

# Loop through and match with troponin from Excel
for i in range(len(pat_list_ecgs_before)):
    pat_id = pat_list_ecgs_before[i]
    pat_id_time = ids_before_pci[i]
    if pat_id in overlap:
        ID_ecg_with_troponin_before.append(pat_id)
        ECG_with_troponin_before.append(ECGs_before_with_tropoin[i])
        MVO_with_troponin_before.append(MVOs_before_with_troponin[i])

        # Get troponin value from Excel-derived dict
        trop_value = trop_lookup.get(pat_id, np.nan)
        Troponin_before.append(trop_value)
        IDs_before_with_times.append(pat_id_time)

# First, convert everything to NumPy arrays (handling NaNs properly)
# Troponin_before may contain NaNs, so we use float32
troponin_tensor_before = torch.tensor(np.array(Troponin_before, dtype=np.float32))

# ECGs are likely arrays or signal vectors; assuming each is already a NumPy array of the same shape
# If not, let me know — we may need to pad or truncate
ecg_tensor_before = torch.stack([torch.tensor(ecg, dtype=torch.float32) for ecg in ECG_with_troponin_before])

# MVOs are assumed to be binary (0 or 1)
mvo_tensor_before = torch.stack(MVO_with_troponin_before)
# IDs as strings cannot be converted to tensors directly; you can keep them as a list
id_tensor_before = ID_ecg_with_troponin_before  # remains a list of strings

data_dict = {
    "troponin": troponin_tensor_before,          # shape [N]
    "ecg": ecg_tensor_before,                    # shape [N, ...]
    "mvo": mvo_tensor_before,                    # shape [N, 1] or [N]
    "id": id_tensor_before,
    "id_time": IDs_before_with_times                      # list of patient ID strings
}

# Save to file
torch.save(data_dict, "./Troponin_ECG/ecg_troponin_data_before_pci.pt")

# %%

# Convert target to integer explicitly

# Define features and target
X =troponin_tensor_before.reshape(-1,1)
y =torch.tensor(mvo_tensor_before)[:,0]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)

# Fit logistic regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Logistic regression curve
x_vals = np.linspace(X.min(), X.max(), 300).reshape(-1, 1)
y_probs_curve = model.predict_proba(x_vals)[:, 1]

plt.figure(figsize=(8, 5))
plt.scatter(X, y, alpha=0.4, label="Data")
plt.plot(x_vals, y_probs_curve, color='red', label="Logistic Curve")
plt.xlabel("Troponin_T_peak")
plt.ylabel("Probability of LATE_MVO_BL = 1")
plt.title("Logistic Regression Curve")
plt.legend()
plt.grid(True)
plt.show()

# ROC Curve
y_probs = model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_probs)
auc = roc_auc_score(y_test, y_probs)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc:.3f})', color='blue')
plt.plot([0, 1], [0, 1], 'k--', label='Random Chance')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()
# %%

# Base data
IDs_0to6h = np.copy(unique_ID)
MVOs_0to6h = np.copy(unique_MVO)
ECGs_0to6h = np.copy(unique_EKG)

# Step 1: Filter indices based on the number after '_'
selected_indices = []
for i, id_str in enumerate(IDs_0to6h):
    try:
        number = float(id_str.split('_')[1].replace('.pt', ''))
        if 0 <= number <= 6:
            selected_indices.append(i)
    except (IndexError, ValueError):
        continue  # skip malformed entries

# Step 2: Apply filtered indices to your data
IDs_0to6h = [IDs_0to6h[i] for i in selected_indices]
ECGs_0to6h = [ECGs_0to6h[i] for i in selected_indices]
MVOs_0to6h = [MVOs_0to6h[i] for i in selected_indices]




df_summary = pd.read_excel("../excels/troponin_summary_by_time_interval.xlsx")

# Extract patient IDs with a valid Troponin_before_PCI value
patient_ids_trop_0to6h = df_summary.loc[
    df_summary["Troponin_0_to_6h"].notna(), "Laufnummer"
].astype(str).tolist()

# Optional: print or inspect
print(patient_ids_trop_0to6h)
set_trop_before = set(patient_ids_trop_0to6h)

pat_list_ecgs_0to6h = [f.split('_')[0].lstrip('0') for f in IDs_0to6h]

# Find the intersection
overlap = set_trop_before.intersection(pat_list_ecgs_0to6h)

# Number of overlapping elements
num_overlap = len(overlap)

print(f"Number of overlapping patient IDs: {num_overlap}")



# Load troponin summary
df_summary = pd.read_excel("../excels/troponin_summary_by_time_interval.xlsx")
df_summary["Laufnummer_stripped"] = df_summary["Laufnummer"].astype(str).str.lstrip("0")

# Use Troponin from 0–6h interval
trop_lookup = dict(zip(df_summary["Laufnummer_stripped"], df_summary["Troponin_0_to_6h"]))

# Prepare lists
ID_ecg_with_troponin_0to6h = []
ID_ecg_with_troponin_0to6h_time = []
ECG_with_troponin_0to6h = []
MVO_with_troponin_0to6h = []
Troponin_0to6h = []

# Match
for i in range(len(pat_list_ecgs_0to6h)):
    pat_id = pat_list_ecgs_0to6h[i]

    if pat_id in overlap:
        ID_ecg_with_troponin_0to6h.append(pat_id)
        ECG_with_troponin_0to6h.append(ECGs_0to6h[i])
        MVO_with_troponin_0to6h.append(MVOs_0to6h[i])  # still valid if same ordering
        ID_ecg_with_troponin_0to6h_time.append(IDs_0to6h[i])
        # Lookup Troponin 0–6h value
        trop_value = trop_lookup.get(pat_id, np.nan)
        Troponin_0to6h.append(trop_value)

# Convert to tensors
troponin_tensor_0to6h = torch.tensor(np.array(Troponin_0to6h, dtype=np.float32))
ecg_tensor_0to6h = torch.stack([torch.tensor(ecg, dtype=torch.float32) for ecg in ECG_with_troponin_0to6h])
mvo_tensor_0to6h =(torch.tensor(MVO_with_troponin_0to6h) ) # assuming these are already tensors
id_tensor_0to6h = ID_ecg_with_troponin_0to6h  # keep as list

# Save
data_dict_0to6h = {
    "troponin": troponin_tensor_0to6h,
    "ecg": ecg_tensor_0to6h,
    "mvo": mvo_tensor_0to6h,
    "id": id_tensor_0to6h,
    "id_time": ID_ecg_with_troponin_0to6h_time
}
torch.save(data_dict_0to6h, "./Troponin_ECG/ecg_troponin_data_0to6h_post_pci.pt")

#%%
# Define features and target
X =troponin_tensor_0to6h.reshape(-1,1)
y =mvo_tensor_0to6h[:,0]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)

# Fit logistic regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Logistic regression curve
x_vals = np.linspace(X.min(), X.max(), 300).reshape(-1, 1)
y_probs_curve = model.predict_proba(x_vals)[:, 1]

plt.figure(figsize=(8, 5))
plt.scatter(X, y, alpha=0.4, label="Data")
plt.plot(x_vals, y_probs_curve, color='red', label="Logistic Curve")
plt.xlabel("Troponin_T_peak")
plt.ylabel("Probability of LATE_MVO_BL = 1")
plt.title("Logistic Regression Curve")
plt.legend()
plt.grid(True)
plt.show()

# ROC Curve
y_probs = model.predict_proba(X_test)[:, 0]
fpr, tpr, _ = roc_curve(y_test, y_probs)
auc = roc_auc_score(y_test, y_probs)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc:.3f})', color='blue')
plt.plot([0, 1], [0, 1], 'k--', label='Random Chance')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()
# %%
# Base data
IDs_6to24h = np.copy(unique_ID)
MVOs_6to24h = np.copy(unique_MVO)
ECGs_6to24h = np.copy(unique_EKG)

# Step 1: Filter indices based on the number after '_'
selected_indices = []
for i, id_str in enumerate(IDs_6to24h):
    try:
        number = float(id_str.split('_')[1].replace('.pt', ''))
        if 6 < number <= 24:
            selected_indices.append(i)
    except (IndexError, ValueError):
        continue  # skip malformed entries

# Step 2: Apply filtered indices to your data
IDs_6to24h = [IDs_6to24h[i] for i in selected_indices]
ECGs_6to24h = [ECGs_6to24h[i] for i in selected_indices]
MVOs_6to24h = [MVOs_6to24h[i] for i in selected_indices]

# Load summary Excel
df_summary = pd.read_excel("../excels/troponin_summary_by_time_interval.xlsx")

# Extract patient IDs with a valid Troponin_6h_to_24h value
patient_ids_trop_6to24h = df_summary.loc[
    df_summary["Troponin_6h_to_24h"].notna(), "Laufnummer"
].astype(str).tolist()

# Optional: print or inspect
print(patient_ids_trop_6to24h)
set_trop_before = set(patient_ids_trop_6to24h)

pat_list_ecgs_6to24h = [f.split('_')[0].lstrip('0') for f in IDs_6to24h]

# Find the intersection
overlap = set_trop_before.intersection(pat_list_ecgs_6to24h)

# Number of overlapping elements
num_overlap = len(overlap)
print(f"Number of overlapping patient IDs: {num_overlap}")

# Prepare lookup
df_summary["Laufnummer_stripped"] = df_summary["Laufnummer"].astype(str).str.lstrip("0")
trop_lookup = dict(zip(df_summary["Laufnummer_stripped"], df_summary["Troponin_6h_to_24h"]))

# Prepare lists
ID_ecg_with_troponin_6to24h = []
ECG_with_troponin_6to24h = []
MVO_with_troponin_6to24h = []
Troponin_6to24h = []
ID_ecg_with_troponin_6to24h_time = []

# Match
for i in range(len(pat_list_ecgs_6to24h)):
    pat_id = pat_list_ecgs_6to24h[i]

    if pat_id in overlap:
        ID_ecg_with_troponin_6to24h.append(pat_id)
        ECG_with_troponin_6to24h.append(ECGs_6to24h[i])
        MVO_with_troponin_6to24h.append(MVOs_6to24h[i])
        trop_value = trop_lookup.get(pat_id, np.nan)
        Troponin_6to24h.append(trop_value)
        ID_ecg_with_troponin_6to24h_time.append(IDs_6to24h[i])

# Convert to tensors
troponin_tensor_6to24h = torch.tensor(np.array(Troponin_6to24h, dtype=np.float32))
ecg_tensor_6to24h = torch.stack([torch.tensor(ecg, dtype=torch.float32) for ecg in ECG_with_troponin_6to24h])
mvo_tensor_6to24h = torch.tensor(MVO_with_troponin_6to24h)  # assuming tensors
id_tensor_6to24h = ID_ecg_with_troponin_6to24h  # keep as list

# Save
data_dict_6to24h = {
    "troponin": troponin_tensor_6to24h,
    "ecg": ecg_tensor_6to24h,
    "mvo": mvo_tensor_6to24h,
    "id": id_tensor_6to24h,
    "id_time": ID_ecg_with_troponin_6to24h_time
}
torch.save(data_dict_6to24h, "./Troponin_ECG/ecg_troponin_data_6to24h_post_pci.pt")

#%%
# Define features and target
X = troponin_tensor_6to24h.reshape(-1, 1)
y = mvo_tensor_6to24h[:, 0]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)

# Fit logistic regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Logistic regression curve
x_vals = np.linspace(X.min(), X.max(), 300).reshape(-1, 1)
y_probs_curve = model.predict_proba(x_vals)[:, 1]

plt.figure(figsize=(8, 5))
plt.scatter(X, y, alpha=0.4, label="Data")
plt.plot(x_vals, y_probs_curve, color='red', label="Logistic Curve")
plt.xlabel("Troponin_T_peak")
plt.ylabel("Probability of LATE_MVO_BL = 1")
plt.title("Logistic Regression Curve")
plt.legend()
plt.grid(True)
plt.show()

# ROC Curve
y_probs = model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_probs)
auc = roc_auc_score(y_test, y_probs)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc:.3f})', color='blue')
plt.plot([0, 1], [0, 1], 'k--', label='Random Chance')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()

# %%
IDs_24to72h = np.copy(unique_ID)
MVOs_24to72h = np.copy(unique_MVO)
ECGs_24to72h = np.copy(unique_EKG)

# Step 1: Filter indices based on the number after '_'
selected_indices = []
for i, id_str in enumerate(IDs_24to72h):
    try:
        number = float(id_str.split('_')[1].replace('.pt', ''))
        if 24 < number <= 72:
            selected_indices.append(i)
    except (IndexError, ValueError):
        continue  # skip malformed entries

# Step 2: Apply filtered indices to your data
IDs_24to72h = [IDs_24to72h[i] for i in selected_indices]
ECGs_24to72h = [ECGs_24to72h[i] for i in selected_indices]
MVOs_24to72h = [MVOs_24to72h[i] for i in selected_indices]

# Load summary Excel
df_summary = pd.read_excel("../excels/troponin_summary_by_time_interval.xlsx")

# Extract patient IDs with a valid Troponin_24h_to_72h value
patient_ids_trop_24to72h = df_summary.loc[
    df_summary["Troponin_24h_to_72h"].notna(), "Laufnummer"
].astype(str).tolist()

# Optional: print or inspect
print(patient_ids_trop_24to72h)
set_trop_before = set(patient_ids_trop_24to72h)

pat_list_ecgs_24to72h = [f.split('_')[0].lstrip('0') for f in IDs_24to72h]

# Find the intersection
overlap = set_trop_before.intersection(pat_list_ecgs_24to72h)

# Number of overlapping elements
num_overlap = len(overlap)
print(f"Number of overlapping patient IDs: {num_overlap}")

# Prepare lookup
df_summary["Laufnummer_stripped"] = df_summary["Laufnummer"].astype(str).str.lstrip("0")
trop_lookup = dict(zip(df_summary["Laufnummer_stripped"], df_summary["Troponin_24h_to_72h"]))

# Prepare lists
ID_ecg_with_troponin_24to72h = []
ECG_with_troponin_24to72h = []
MVO_with_troponin_24to72h = []
Troponin_24to72h = []
ID_ecg_with_troponin_24to72h_time = []
# Match
for i in range(len(pat_list_ecgs_24to72h)):
    pat_id = pat_list_ecgs_24to72h[i]

    if pat_id in overlap:
        ID_ecg_with_troponin_24to72h.append(pat_id)
        ECG_with_troponin_24to72h.append(ECGs_24to72h[i])
        MVO_with_troponin_24to72h.append(MVOs_24to72h[i])
        trop_value = trop_lookup.get(pat_id, np.nan)
        Troponin_24to72h.append(trop_value)
        ID_ecg_with_troponin_24to72h_time.append(IDs_24to72h[i])

# Convert to tensors
troponin_tensor_24to72h = torch.tensor(np.array(Troponin_24to72h, dtype=np.float32))
ecg_tensor_24to72h = torch.stack([torch.tensor(ecg, dtype=torch.float32) for ecg in ECG_with_troponin_24to72h])
mvo_tensor_24to72h = torch.tensor(MVO_with_troponin_24to72h)  # assuming tensors
id_tensor_24to72h = ID_ecg_with_troponin_24to72h  # keep as list

# Save
data_dict_24to72h = {
    "troponin": troponin_tensor_24to72h,
    "ecg": ecg_tensor_24to72h,
    "mvo": mvo_tensor_24to72h,
    "id": id_tensor_24to72h,
    "id_time": ID_ecg_with_troponin_24to72h_time
}
torch.save(data_dict_24to72h, "./Troponin_ECG/ecg_troponin_data_24to72h_post_pci.pt")

#%%
# Define features and target



# %%
from collections import defaultdict
from collections import defaultdict

# Input
ecg_files = unique_ID
labels = unique_MVO

# Step 1: Strip leading zeros from patient IDs
ecg_files_stripped = []
for fname in ecg_files:
    name = fname.replace(".pt", "")
    pid, time_str = name.split("_")
    pid_stripped = pid.lstrip("0")
    new_name = f"{pid_stripped}_{time_str}.pt"
    ecg_files_stripped.append(new_name)

ecg_files = ecg_files_stripped  # Overwrite with stripped version

# Step 2: Parse patient info into (pid, time, label) records
records = []
for fname, label in zip(ecg_files, labels):
    name = fname.replace(".pt", "")
    pid, time_str = name.split("_")
    time = float(time_str)
    records.append((pid, time, tuple(label)))


# %%
from collections import defaultdict
import numpy as np

# Input
ecg_files = unique_ID  # list of filenames like '000123_5.6.pt'
labels = unique_MVO    # list of tuples like (1,0,0)

# Step 1: Strip leading zeros from patient IDs
ecg_files_stripped = []
for fname in ecg_files:
    name = fname.replace(".pt", "")
    pid, time_str = name.split("_")
    pid_stripped = pid.lstrip("0")
    new_name = f"{pid_stripped}_{time_str}.pt"
    ecg_files_stripped.append(new_name)

ecg_files = ecg_files_stripped  # Overwrite with stripped version

# Step 2: Parse patient info into (pid, time, label) records
records = []
for fname, label in zip(ecg_files, labels):
    name = fname.replace(".pt", "")
    pid, time_str = name.split("_")
    time = float(time_str)
    records.append((pid, time, tuple(label)))

# Step 3: Define time bins
time_bins = {
    #"Before PCI (<0h)": lambda t: t < 0,
    #"0–24h after PCI": lambda t: 0 <= t < 24,
    "24–72h after PCI": lambda t: 24 <= t < 72,
    "After 72h": lambda t: t >= 72,
}

# Step 4: Aggregate data
summary = {}
for bin_label, cond in time_bins.items():
    ecgs_in_bin = [(pid, t, l) for pid, t, l in records if cond(t)]
    n_ecgs = len(ecgs_in_bin)
    unique_pids = set(pid for pid, _, _ in ecgs_in_bin)
    n_patients = len(unique_pids)

    # Label counts (per ECG)
    ecg_label_counts = defaultdict(int)
    for _, _, l in ecgs_in_bin:
        if l == (1, 0, 0):
            ecg_label_counts["MVO only"] += 1
        elif l == (1, 1, 0) or l == (0, 1, 0):
            ecg_label_counts["MVO + IMH"] += 1
        elif l == (0, 0, 1):
            ecg_label_counts["Negative"] += 1
        else:
            ecg_label_counts["Other"] += 1

    # Label counts (per unique patient, first label only)
    patient_labels = {}
    for pid, _, l in ecgs_in_bin:
        if pid not in patient_labels:
            patient_labels[pid] = l

    patient_label_counts = defaultdict(int)
    for l in patient_labels.values():
        if l == (1, 0, 0):
            patient_label_counts["MVO only"] += 1
        elif l == (1, 1, 0) or l == (0, 1, 0):
            patient_label_counts["MVO + IMH"] += 1
        elif l == (0, 0, 1):
            patient_label_counts["Negative"] += 1
        else:
            patient_label_counts["Other"] += 1

    # Overall time statistics for this bin
    times = [t for _, t, _ in ecgs_in_bin]
    if times:
        avg_time = np.mean(times)
        lower_q, upper_q = np.percentile(times, [2.5, 97.5])
    else:
        avg_time = float('nan')
        lower_q, upper_q = float('nan'), float('nan')

    # Group-wise time statistics (per label group)
    group_times = defaultdict(list)
    for _, t, l in ecgs_in_bin:
        if l == (1, 0, 0):
            group_times["MVO only"].append(t)
        elif l == (1, 1, 0) or l == (0, 1, 0):
            group_times["MVO + IMH"].append(t)
        elif l == (0, 0, 1):
            group_times["Negative"].append(t)
        else:
            group_times["Other"].append(t)

    group_time_stats = {}
    for group, times_group in group_times.items():
        if times_group:
            avg = np.mean(times_group)
            lower, upper = np.percentile(times_group, [2.5, 97.5])
            group_time_stats[group] = {
                "avg_time": avg,
                "time_quantiles": (lower, upper),
                "count": len(times_group)
            }
        else:
            group_time_stats[group] = {
                "avg_time": float('nan'),
                "time_quantiles": (float('nan'), float('nan')),
                "count": 0
            }

    summary[bin_label] = {
        "n_ecgs": n_ecgs,
        "n_unique_patients": n_patients,
        "label_distribution_ecgs": dict(ecg_label_counts),
        "label_distribution_patients": dict(patient_label_counts),
        "avg_time": avg_time,
        "time_quantiles": (lower_q, upper_q),
        "group_time_stats": group_time_stats,
    }

# Step 5: Print summary
for bin_name, data in summary.items():
    print(f"\n⏱️ {bin_name}")
    print(f"  📈 ECGs: {data['n_ecgs']}")
    print(f"  🧍 Unique patients: {data['n_unique_patients']}")
    print(f"  🕒 Avg time (h): {data['avg_time']:.2f}")
    print(f"  📊 2.5–97.5% quantiles: ({data['time_quantiles'][0]:.2f}, {data['time_quantiles'][1]:.2f})")
    print("  🧪 Label distribution (by ECG):")
    for label, count in data['label_distribution_ecgs'].items():
        print(f"    - {label}: {count}")
    print("  🧪 Label distribution (by patient):")
    for label, count in data['label_distribution_patients'].items():
        print(f"    - {label}: {count}")

    print("  🕒 Group-wise time stats:")
    for group, stats in data["group_time_stats"].items():
        print(f"    - {group}: count={stats['count']}, avg_time={stats['avg_time']:.2f}, "
              f"95% quantiles=({stats['time_quantiles'][0]:.2f}, {stats['time_quantiles'][1]:.2f})")

# %%
import re

# The full list of filenames
file_list = patient_ids_with_time
# Parse patient numbers and values
patient_values = {}

for filename in file_list:
    match = re.match(r"(\d+)_(-?\d+\.?\d*).pt", filename)
    if match:
        patient, value = match.groups()
        value = float(value)
        if patient not in patient_values:
            patient_values[patient] = []
        patient_values[patient].append(value)

# Find patients with NO value in range [-24, 0]
excluded_patients = [
    patient for patient, values in patient_values.items()
    if not any(0 <= v <= 24 for v in values)
]
excluded_patients_before = [
    patient for patient, values in patient_values.items()
    if not any(v <= 0 for v in values)
]
print("Patients to EXCLUDE (no values between -24 and 0):")
print(excluded_patients)

# %%
excluded_patients
# %%
## make list of patients where ECGs are missing pre-post plus revasc time plus ein pdf
# anhaengen damit es einheitlich extrahiert wird
# %%
import pandas as pd

# Step 1: Collect all patient IDs from the full list
all_patient_ids = set(pid.split("_")[0].lstrip("0") for pid in patient_ids_with_time)

# Step 2: Create DataFrame with one row per patient
df = pd.DataFrame({"patient_id": sorted(all_patient_ids)})

# Step 3: Add flags for exclusions
df["no pre-PCI ecg"] = df["patient_id"].apply(lambda pid: 1 if pid in excluded_patients_before else 0)
df["no ECG within a day after PCI"] = df["patient_id"].apply(lambda pid: 1 if pid in excluded_patients else 0)

# Step 4: Export to Excel
df.to_excel("patient_exclusion_summary.xlsx", index=False)

# %%

import pandas as pd

# Prepare patient IDs (strip leading zeros)
all_patient_ids = set(pid.split("_")[0].lstrip("0") for pid in patient_ids_with_time)

# Create base DataFrame
df = pd.DataFrame({"patient_id": sorted(all_patient_ids)})

# Add exclusion flags
df["no pre-PCI ecg"] = df["patient_id"].apply(lambda pid: 1 if pid in excluded_patients_before else 0)
df["no ECG within a day after PCI"] = df["patient_id"].apply(lambda pid: 1 if pid in excluded_patients else 0)

# Standardize patient ID in df_final
df_final["patient_id"] = df_final["Laufnummer"].astype(str).str.lstrip("0")

# Merge on 'patient_id' to get Revasc_time
df = df.merge(df_final[["patient_id", "Revasc_time"]], on="patient_id", how="left")

# Save to Excel
df.to_excel("patient_exclusion_summary_with_revasc.xlsx", index=False)


# %%
