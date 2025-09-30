#%%
import os
import shutil
from datetime import datetime
import pandas as pd

# --- Pfade definieren ---
ecg_raw_dir = '../ecg_raw'
ecg_npz_dir = './ECG_NPZ'
output_flat_dir = '../philips_ecgs'
script_dir = os.path.dirname(os.path.abspath(__file__))

# Zielordner erstellen (falls nicht vorhanden)
os.makedirs(output_flat_dir, exist_ok=True)

#%%
# --- Mastertabelle laden ---
excel_file_master = os.path.normpath(os.path.join(script_dir, '..', 'excels', 'Mastertabelle Stand 15.02.2025.xlsx'))
df_master = pd.read_excel(excel_file_master)

# Sicherstellen, dass Laufnummern ganzzahlig sind
df_master['Laufnummer'] = pd.to_numeric(df_master['Laufnummer'], errors='coerce').dropna().astype(int)

# Revasc-Zeit als datetime parsen
df_master['Revasc_time'] = pd.to_datetime(df_master['Revasc_time'], format='%d.%m.%y %H:%M', errors='coerce')
df_master = df_master.dropna(subset=['Revasc_time'])

#%%
# --- Verarbeitung pro Patient ---
for _, row in df_master.iterrows():
    # your code here
    laufnummer = int(row['Laufnummer'])
    revasc_datetime = row['Revasc_time']

    ecg_raw_folder = os.path.join(ecg_raw_dir, str(laufnummer).zfill(4))
    ecg_npz_folder = os.path.join(ecg_npz_dir, str(laufnummer).zfill(4))

    print(f"\n➡️ Processing Laufnummer: {laufnummer}")
    print(f"  Raw folder: {ecg_raw_folder}")
    print(f"  NPZ folder: {ecg_npz_folder}")

    if not os.path.isdir(ecg_raw_folder):
        print(f"Raw folder not found: {ecg_raw_folder}")
        continue

    ecg_files = [f for f in os.listdir(ecg_raw_folder) if f.endswith('.pdf')]

    for ecg_file in ecg_files:
        try:
            file_datetime_str = '_'.join(ecg_file.split('_')[1:3]).split('.')[0]
            file_datetime = datetime.strptime(file_datetime_str, '%Y%m%d_%H%M%S')
            print(file_datetime)
        except Exception as e:
            print(f"Skipping invalid filename: {ecg_file} ({e})")
            continue

        diff_hours = (file_datetime - revasc_datetime).total_seconds() / 3600
        print(f"{ecg_file}: {diff_hours:.2f} h from Revasc")

        # Zeitfenster filtern
        if not (
            (-48 <= diff_hours < 0) or
            (0 <= diff_hours < 24) or
            (24 <= diff_hours <= 72) or
            (72 < diff_hours <= 200)
        ):
            continue  # nicht im Zeitfenster

        # Prüfen, ob Datei bereits als .npz oder .png vorhanden ist
        npz_png_match_found = False
        if os.path.isdir(ecg_npz_folder):
            for ext in ['.png', '.npz']:
                matching_file = ecg_file.replace('.pdf', ext)
                if os.path.exists(os.path.join(ecg_npz_folder, matching_file)):
                    npz_png_match_found = True
                    break

        if not npz_png_match_found:
            # Datei kopieren
            src = os.path.join(ecg_raw_folder, ecg_file)
            dst = os.path.join(output_flat_dir, f'{ecg_file}')
            shutil.copy2(src, dst)
            print(f" Copied: {src} → {dst}")
        else:
            print(f" Already processed: {ecg_file}")

# %%
