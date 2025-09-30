#%%
import numpy as np
import os
import torch
import matplotlib.pyplot as plt
from airPLS import airPLS
import pandas as pd
from datetime import datetime, timedelta
from sklearn.model_selection import KFold
from utils import process_ecg, filter_ecg_singal
import neurokit2 as nk
from scipy.signal import resample

#%%

''' this is the script for the preprocessing of the ECG data and extraction of label of the excel file'''
# Directory to save the tensor and label .pt files

script_dir = os.path.dirname(os.path.abspath(__file__))  # directory of the script

# Define full paths to the Excel files
excel_file = os.path.normpath(os.path.join(script_dir, '..', 'excels', 'mvo_clean_labels.xlsx'))
excel_file_master = os.path.normpath(os.path.join(script_dir, '..', 'excels', 'Mastertabelle Stand 15.02.2025.xlsx'))
output_file = os.path.normpath(os.path.join(script_dir, '..', 'excels', 'IMH_revasc_time_all.xlsx'))
# Read Excel files
df = pd.read_excel(excel_file)
df_master = pd.read_excel(excel_file_master)
# Read Excel files
df = pd.read_excel(excel_file)
df_master = pd.read_excel(excel_file_master)

# Ensure 'Revasc_time' is correctly parsed as datetime
df_master['Revasc_time'] = pd.to_datetime(df_master['Revasc_time'], format='%d.%m.%y %H:%M', errors='coerce')

# Merge based on 'Laufnummer', keeping only those rows where 'Revasc_time' is not empty
df_merged = df.merge(df_master[['Laufnummer', 'Revasc_time','IMH_BL_Nein=0_Ja=1']], on='Laufnummer', how='left')

# Drop rows where 'Revasc_time' is NaT (empty)
df_merged = df_merged.dropna(subset=['Revasc_time'])

# Save to a new Excel file
df_merged.to_excel(output_file, index=False)
df_merged = pd.read_excel(output_file)

print(f"Saved merged file with non-empty 'Revasc_time' to: {output_file}")
# Save the updated dataframe if needed
# df.to_excel('/path/to/updated_file.xlsx', index=False)

# Loop through the files
directory = '../ecg_raw'

import os
import pandas as pd
from datetime import datetime
import os
import pandas as pd
from datetime import datetime


# Ensure Laufnummer column is int
df_merged['Laufnummer'] = df_merged['Laufnummer'].astype(int)


# Clean and prepare df_master
df_master['Laufnummer'] = pd.to_numeric(df_master['Laufnummer'], errors='coerce')
df_master = df_master.dropna(subset=['Laufnummer'])
df_master['Laufnummer'] = df_master['Laufnummer'].astype(int)
df_master = df_master.drop_duplicates(subset='Laufnummer')

output = []

for _, row in df_master.iterrows():
    laufnummer = int(row['Laufnummer'])
    revasc_date = row.get('Revasc_time', None)
    revasc_datetime = pd.to_datetime(revasc_date, errors='coerce')

    # Flags default
    before = pos_pci = from_24_to_72 = more_than_72 = "no"

    ecg_dir = os.path.join(directory, str(laufnummer).zfill(4))
    if pd.notnull(revasc_datetime) and os.path.isdir(ecg_dir):
        ecg_files = [e for e in os.listdir(ecg_dir) if e.endswith('.pdf')]
        for ecg_file in ecg_files:
            try:
                file_datetime_str = '_'.join(ecg_file.split('_')[1:3]).split('.')[0]
                file_datetime = datetime.strptime(file_datetime_str, '%Y%m%d_%H%M%S')
            except Exception as e:
                print(f"Skipping file {ecg_file} in Laufnummer {laufnummer}: {e}")
                continue

            diff_hours = (file_datetime - revasc_datetime).total_seconds() / 3600
            if -48 <= diff_hours < 0:
                before = "yes"
            elif 0 <= diff_hours < 24:
                pos_pci = "yes"
            elif 24 <= diff_hours <= 72:
                from_24_to_72 = "yes"
            elif 72 < diff_hours <= 200:
                more_than_72 = "yes"
    else:
        print(f"⚠️  Not processed (no date or folder): {laufnummer}")

    output.append({
        'Laufnummer': laufnummer,
        'Revasc_time': revasc_datetime,
        'ECG_before_present': before,
        'ECG_pos-PCI_present': pos_pci,
        'ECG_24_72_present': from_24_to_72,
        'ECG_more_than_72_present': more_than_72
    })

output_df = pd.DataFrame(output)

# Validate
missing_laufnummer = set(df_master['Laufnummer']) - set(output_df['Laufnummer'])
print(f"✅ 1519 in output: {1519 in output_df['Laufnummer'].values}")
print(f"🔍 Missing Laufnummern: {missing_laufnummer if missing_laufnummer else 'None'}")

# Save output
output_df.to_excel('ecg_time_classification.xlsx', index=False)
print("✅ Saved: ecg_time_classification.xlsx")

# Filter
cols_first3 = ['ECG_before_present', 'ECG_pos-PCI_present', 'ECG_24_72_present']
filtered_first72_missing = output_df[output_df[cols_first3].apply(lambda row: 'no' in row.values, axis=1)]
filtered_first72_missing.to_excel('ecg_time_classification_missing_first72.xlsx', index=False)
print("✅ Saved: ecg_time_classification_missing_first72.xlsx")
# %%
# Filter 2: At least one missing in the first three
cols_first3 = ['ECG_before_present', 'ECG_pos-PCI_present', 'ECG_24_72_present']
filtered_first72_missing = output_df[output_df[cols_first3].apply(lambda row: 'no' in row.values, axis=1)]
filtered_first72_missing.to_excel('ecg_time_classification_missing_first72.xlsx', index=False)
print("✅ Saved: ecg_time_classification_missing_first72.xlsx")
# %%
