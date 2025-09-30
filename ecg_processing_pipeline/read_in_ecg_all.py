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
#%%
log_file = open("my_log.txt", "w")
sys.stdout = log_file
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

# Read Excel files
df = pd.read_excel(excel_file)
# Read Excel files


# Save the updated dataframe if needed
# df.to_excel('/path/to/updated_file.xlsx', index=False)

print(df.head())  # Check the first few rows
#%%
# Loop through the files
i = 1
directory = '../ecg_data/ECG_NPZ_UPDATE'
files = os.listdir(directory)
data = []
labels = []
patientIDs = []
volumes = []
mvo_volumes = []
mvo = []
infarct_size = []
mvo_size = []
mvo_experts_bin = []
mvo_bin = []
Times = []
IMH_but_no_MVO, IMH_but_no_MVO_unagree, IMH_but_no_MVO_agree = [], [], []
MVO_neg, MVO_pos, IMH_neg, IMH_pos = [], [], [], []
NO_ECG = []
MVO_not_assigned = []
Date_mismatch = []
# initialize new columns of excel
df['pre-pci ecg'] = ''   # initialize empty columns
df['post-pci ecg'] = ''

Patients_looking_up = []
for f in sorted(files)[:]:
    if f != '.DS_Store' and 'xlsx' not in f:
        number = 0
        # Find the corresponding label from the Excel file
        label_row = df[df['Laufnummer'] == int(f)]  # Ensure f is an integer and matches Laufnummer

        if not label_row.empty:  # Check if label_row is not empty
            revasc_date = label_row['Revasc_time'].values[0]
        else:
            print(f"Warning: No matching Revasc_time for Laufnummer {f}")
            Date_mismatch.append(f)
            revasc_date = None  # Set a default value if no match is found
            continue

            # Convert the revasc_date to datetime
        revasc_datetime = pd.to_datetime(revasc_date)
        print("####-------------------######")
        print('PCI date: ', revasc_date)
        print("#####------------------#####")

        ecg_dates = os.listdir(os.path.join(directory, f))
        ecg_dates = [e for e in ecg_dates if e.endswith('npz')]
        
        closest_file = None
        smallest_diff = float('inf')
     
        Patients_looking_up.append(label_row['Laufnummer'].values[0])

        for ecg_file in ecg_dates:
            count = 0
            file_datetime_str = '_'.join(ecg_file.split('_')[1:3]).split('.')[0]
            file_datetime = datetime.strptime(file_datetime_str, '%Y%m%d_%H%M%S')

            # Define the valid time window
            lower_bound = revasc_datetime - timedelta(hours=48)
            ## not allowed to be longer than 5 days after PCI
            upper_bound = revasc_datetime + timedelta(hours=120)

            # Check if the file's datetime is within the valid window
            if lower_bound <= file_datetime <= upper_bound:
                count +=1
                ## we want to count the number of IMH positive and IMH negative patients we have included in our study
                if count == 1:
                    if label_row['LATE_MVO_BL,_nein:0,_ja:1,_nicht_sicher:3,2_:_nicht_durchgeführt,4:_noch_auszuwerten'].values[0] == 0.0:
                        MVO_neg.append(f)        
                    elif label_row['LATE_MVO_BL,_nein:0,_ja:1,_nicht_sicher:3,2_:_nicht_durchgeführt,4:_noch_auszuwerten'].values[0] == 1.0:
                        MVO_pos.append(f)
                    else:
                        MVO_not_assigned.append(f)    
                          
                    if label_row['IMH_BL'].values[0] == 0.0:
                        IMH_neg.append(f)        
                    if label_row['IMH_BL'].values[0] == 1.0:
                        IMH_pos.append(f)  



                closest_file = ecg_file
                print('this ecg is loaded', closest_file)


                number += 1

                #### extracting IMH label
                mvo = label_row['LATE_MVO_BL,_nein:0,_ja:1,_nicht_sicher:3,2_:_nicht_durchgeführt,4:_noch_auszuwerten'].values[0]
                imh = label_row['IMH_BL'].values[0]

                if mvo == 1.0 and imh == 1.0:
                    I = torch.tensor([1,1,0])  
                elif mvo == 1.0 and imh == 0.0:
                    I = torch.tensor([1,0,0])   
                elif mvo == 0.0 and imh == 1.0:
                    IMH_but_no_MVO.append(f)
                    if label_row['CNN_MVO_BL_ml'].values[0] > 0:
                        I = torch.tensor([1,1,0])
                        IMH_but_no_MVO_unagree.append(f)

                    else:
                        I = torch.tensor([0,0,1])  
                        IMH_but_no_MVO_agree.append(f)

                else:
                    I = torch.tensor([0,0,1])  

    
                patients_with_labels.append(f)
                path = os.path.join(directory, f)
                np_data = np.load(os.path.join(path, closest_file))['ecg']
                np_data = np.transpose(np_data)
                print(np_data.shape)
                
                if frequency == 250:
                    ecg_data = np.zeros((12, 1250))
                    np_data = resample(np_data, 2500, axis=1)
                    ecg_data[:6, :1250] = np_data[:6, :1250]
                    ecg_data[6:, :1250] = np_data[6:, 1250:]
                else:
                    ecg_data = np.zeros((12,2500))
                    ecg_data[:6, :2500] = np_data[:6, :2500]
                    ecg_data[6:, :2500] = np_data[6:, 2500:]

                for k in range(12):
                    ecg_data[k], info = filter_ecg_signal(ecg_data[k], frequency)

                processed_sample = process_ecg(ecg_data)
                print('patient, ', f)
                print('number, ',   number)
                print(I)
                data.append(processed_sample)

                ### if ECG was BEFORE revasc time, difference is computed by upper bound-
                if file_datetime <= revasc_datetime:
                    
                    difference = np.round((file_datetime - revasc_datetime).total_seconds() / 3600,1)
                    os.makedirs(f'../ecg_data/data_paper_{frequency}/ecg_before_imh_mvo/', exist_ok = True)
                    os.makedirs(f'../ecg_data/data_paper_{frequency}/imh_mvo_before/', exist_ok = True)
                    torch.save(processed_sample, f'../ecg_data/data_paper_{frequency}/ecg_before_imh_mvo/' + f.lstrip('0') + '_' + str(difference) + '.pt' )
                    torch.save(I, f'../ecg_data/data_paper_{frequency}/imh_mvo_before/' + f.lstrip('0') + '_' + str(difference) + '.pt' )
                    df.loc[df['Laufnummer'] == int(f), 'pre-pci ecg'] = 'yes'

                else:
                    difference = np.round((file_datetime - revasc_datetime).total_seconds() / 3600,1)
                    if difference < 24: 
                        df.loc[df['Laufnummer'] == int(f), 'post-pci ecg'] = 'yes'
  

                os.makedirs(f'../ecg_data/data_paper_{frequency}/ecg_within120h_imh_mvo/', exist_ok = True)
                os.makedirs(f'../ecg_data/data_paper_{frequency}/imh_mvo_within120h/', exist_ok = True)
                torch.save(processed_sample, f'../ecg_data/data_paper_{frequency}/ecg_within120h_imh_mvo/' + f.lstrip('0') + '_' + str(difference) + '.pt' )
                torch.save(I, f'../ecg_data/data_paper_{frequency}/imh_mvo_within120h/' + f.lstrip('0') + '_' + str(difference) + '.pt' )
                

            else:
                print('ECG time not fitting to revasc time ' + str(revasc_datetime) + ' ' + ecg_file)
                patients_without_labels.append(f)

        if number == 0 and (label_row['LATE_MVO_BL,_nein:0,_ja:1,_nicht_sicher:3,2_:_nicht_durchgeführt,4:_noch_auszuwerten'].values[0] == 0.0 or  label_row['LATE_MVO_BL,_nein:0,_ja:1,_nicht_sicher:3,2_:_nicht_durchgeführt,4:_noch_auszuwerten'].values[0]==1.0):
            print(number)

            print('Not a single ECG found for ' + f)
            print('#################################--------#########################')
            NO_ECG.append(f)
    print('#################################--------#########################')
df.to_excel(excel_file, index=False)

# %%
print(IMH_but_no_MVO)
# %%
patients_with_labels
# %%
log_file.close()

# %%
df
# %%
