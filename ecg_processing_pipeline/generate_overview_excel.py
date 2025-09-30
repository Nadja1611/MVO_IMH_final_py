#%%
import numpy as np
import os
import torch
import matplotlib.pyplot as plt
import pandas as pd

#%%


script_dir = os.path.dirname(os.path.abspath(__file__))  # directory of the script

# Define full paths to the Excel files
# specify excel with clean mvo labels
excel_file = os.path.normpath(os.path.join(script_dir, '..', 'excels', 'mvo_clean_labels.xlsx'))
# specify master tabelle
excel_file_master = os.path.normpath(os.path.join(script_dir, '..', 'excels', 'Mastertabelle Stand 15.06.2025.xlsx'))
# specify output files
output_file = os.path.normpath(os.path.join(script_dir, '..', 'excels', 'overview_excel.xlsx'))
# Read Excel files
df = pd.read_excel(excel_file)
df_master = pd.read_excel(excel_file_master)
#%%
# Parse 'Revasc_time' as datetime (with format day.month.year hour:minute)
df_master['Revasc_time'] = pd.to_datetime(df_master['Revasc_time'], format='%d.%m.%y %H:%M', errors='coerce')

# Merge based on 'Laufnummer', keep only rows with valid 'Revasc_time'
df_merged = df.merge(df_master[['Laufnummer', 'Revasc_time', 'MRT_BL_am', 'IMH_BL_Nein=0_Ja=1', 'Troponin_T_peak', 'Troponin_T_peak_wann', 'Troponin_T_admission', 'Troponin_T_admission_wann', 'Troponin_T_6h', 'Troponin_T_6h_wann', 'Troponin_T_12h', 'Troponin_T_12h_wann', 'Troponin_T_24h', 'Troponin_T_24h_wann', 'Troponin_T_72h', 'Troponin_T_72h_wann', 'LVEF_MR_BL', 'Infarktlokalisation_(0:_non-anterior,_1:_Anterior=LAD,_2:_unbekannt_=_keine_CAG_und_EKG_unklar,_3:_diffuse_KHK/oberfl._Wandveränderungen)', 'CNN_MVO_BL_ml']], on='Laufnummer', how='left')

# Drop rows where 'Revasc_time' is missing (NaT)
df_merged = df_merged.dropna(subset=['Revasc_time'])
print('number of patients included after those without revasc time were removed: ', len(df_merged))
df_merged = df_merged.dropna(subset=['IMH_BL_Nein=0_Ja=1'])
print('number of patients included after those without imh label were removed: ', len(df_merged))
df_merged = df_merged.dropna(subset=['LATE_MVO_BL,_nein:0,_ja:1,_nicht_sicher:3,2_:_nicht_durchgeführt,4:_noch_auszuwerten'])
print('number of patients included after those without revasc time were removed: ', len(df_merged))
#%%
rename_dict = {
    'IMH_BL_Nein=0_Ja=1': 'IMH_BL',
    'Troponin_T_peak': 'TnT_peak',
    'Troponin_T_peak_wann': 'TnT_peak_time',
    'Troponin_T_admission': 'TnT_admission',
    'Troponin_T_admission_wann': 'TnT_admission_time',
    'Troponin_T_6h': 'TnT_6h',
    'Troponin_T_6h_wann': 'TnT_6h_time',
    'Troponin_T_12h': 'TnT_12h',
    'Troponin_T_12h_wann': 'TnT_12h_time',
    'Troponin_T_24h': 'TnT_24h',
    'Troponin_T_24h_wann': 'TnT_24h_time',
    'Troponin_T_72h': 'TnT_72h',
    'Troponin_T_72h_wann': 'TnT_72h_time',
    'LVEF_MR_BL': 'LVEF_BL',
    'Infarktlokalisation_(0:_non-anterior,_1:_Anterior=LAD,_2:_unbekannt_=_keine_CAG_und_EKG_unklar,_3:_diffuse_KHK/oberfl._Wandveränderungen)': 'Infarktlokalisation'
}

df_merged = df_merged.rename(columns=rename_dict)

# Save merged dataframe to Excel
df_merged.to_excel(output_file, index=False)

# %%
