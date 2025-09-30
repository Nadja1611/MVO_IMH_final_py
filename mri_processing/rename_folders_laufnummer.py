# -*- encoding: utf-8 -*-
import pandas as pd
import os
import re
from datetime import datetime
#%%
# --- Configuration
modality = 'LGE'
base_dir = '../mri_data/export/rest_BL'
modality_dir = os.path.join(base_dir, modality)

# --- Load Excel
df = pd.read_excel(os.path.join(base_dir, 'filtered_patients_missing_mri-edited.xlsx'))

surnames = df['Name']
names = df['Vorname']
numbers = df['Laufnummer']
mri_dates = df['MRT_BL_am']

# --- Combine names
def combine_surnames_names(surnames, names):
    return [f"{surname}^{name}" for surname, name in zip(surnames, names)]

# --- Normalize
def normalize_string(s):
    s = s.lower()
    s = s.replace('ä', 'a').replace('ö', 'o').replace('ü', 'u') \
         .replace('Ä', 'A').replace('Ö', 'O').replace('Ü', 'U')
    return re.sub(r'[^a-zA-Z0-9]', '', s)

# --- Format date
def format_date(date_obj):
    if pd.isna(date_obj):
        return None
    try:
        return pd.to_datetime(date_obj, dayfirst=True).strftime("%Y%m%d")
    except Exception as e:
        print(f"⚠️ Date parsing failed: {date_obj} → {e}")
        return None

# --- Build lookup: normalized name → (laufnummer, mridate)
combined_names = combine_surnames_names(surnames, names)
name_to_info = {
    normalize_string(name): (str(number), format_date(date))
    for name, number, date in zip(combined_names, numbers, mri_dates)
}

# --- Rename folders
for folder in os.listdir(modality_dir):
    folder_path = os.path.join(modality_dir, folder)
    if not os.path.isdir(folder_path):
        continue

    name_part = folder.split('_')[0]  # Keep only name part before _
    normalized_folder = normalize_string(name_part)
    matched = False

    for norm_name, (number, mri_date) in name_to_info.items():
        if norm_name == normalized_folder and mri_date:
            new_name = f"{number}_{mri_date}"
            new_path = os.path.join(modality_dir, new_name)

            if os.path.exists(new_path):
                print(f"Skipping (target exists): {new_path}")
            elif folder_path != new_path:
                print(f"Renaming:\n  {folder_path}\n→ {new_path}")
                os.rename(folder_path, new_path)
            else:
                print(f"Already correctly named: {folder}")
            matched = True
            break

    if not matched:
        print(f" No match found for folder: {folder}")

# %%
base_dir = '../mri_data/export/BL'
modality = 'LGE'
modality_dir = os.path.join(base_dir, modality)

# --- Load Excel
df = pd.read_excel(os.path.join(base_dir, 'Tabelle_Datensatz.xlsx'))

surnames = df['Name']
names = df['Vorname']
numbers = df['Nummer']
mri_dates = df['MRT_Datum_BL']

# --- Combine names
def combine_surnames_names(surnames, names):
    return [f"{surname}^{name}" for surname, name in zip(surnames, names)]

# --- Normalize
def normalize_string(s):
    s = s.lower()
    s = s.replace('ä', 'a').replace('ö', 'o').replace('ü', 'u') \
         .replace('Ä', 'A').replace('Ö', 'O').replace('Ü', 'U')
    return re.sub(r'[^a-zA-Z0-9]', '', s)

# --- Format date
def format_date(date_obj):
    if pd.isna(date_obj):
        return None
    try:
        return pd.to_datetime(date_obj, dayfirst=True).strftime("%Y%m%d")
    except Exception as e:
        print(f"Date parsing failed: {date_obj} → {e}")
        return None

# --- Build lookup: normalized name → (laufnummer, mridate)
combined_names = combine_surnames_names(surnames, names)
name_to_info = {
    normalize_string(name): (str(number), format_date(date))
    for name, number, date in zip(combined_names, numbers, mri_dates)
}

# --- Rename folders
for folder in os.listdir(modality_dir):
    folder_path = os.path.join(modality_dir, folder)
    if not os.path.isdir(folder_path):
        continue

    name_part = folder.split('_')[0]  # Keep only name part before _
    normalized_folder = normalize_string(name_part)
    matched = False

    for norm_name, (number, mri_date) in name_to_info.items():
        if norm_name == normalized_folder and mri_date:
            new_name = f"{number}_{mri_date}"
            new_path = os.path.join(modality_dir, new_name)

            if os.path.exists(new_path):
                print(f"Skipping (target exists): {new_path}")
            elif folder_path != new_path:
                print(f"Renaming:\n  {folder_path}\n→ {new_path}")
                os.rename(folder_path, new_path)
            else:
                print(f"Already correctly named: {folder}")
            matched = True
            break

    if not matched:
        print(f"No match found for folder: {folder}")

# %%
import os
import shutil
import os
import shutil

root_dir = "../mri_data/export/rest_BL"
sequences = ['LGE', 'Cine', 'T2_STAR']

for seq in sequences:
    seq_path = os.path.join(root_dir, seq)
    
    if not os.path.isdir(seq_path):
        continue

    for patient in os.listdir(seq_path):
        patient_path = os.path.join(seq_path, patient)
        if not os.path.isdir(patient_path):
            continue
        
        inner_folders = [f for f in os.listdir(patient_path) if os.path.isdir(os.path.join(patient_path, f))]

        if len(inner_folders) != 1:
            print(f" Skipping {patient_path}, expected exactly 1 folder inside, found {len(inner_folders)}: {inner_folders}")
            continue

        redundant_folder_path = os.path.join(patient_path, inner_folders[0])

        # Move files and folders up one level
        for item in os.listdir(redundant_folder_path):
            src = os.path.join(redundant_folder_path, item)
            dst = os.path.join(patient_path, item)
            print(f"Moving {src} → {dst}")
            shutil.move(src, dst)

        # Remove redundant folder (even if not empty)
        shutil.rmtree(redundant_folder_path)
        print(f"Removed {redundant_folder_path}")


# %%
