#!/usr/bin/env python
# coding: utf-8
"""This script reads in the ECG data and the corresponding labels and it matches the troponin data"""
# In[37]:
import os
import torch
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from collections import defaultdict
from collections import Counter
from utils import match_troponin_to_ecg, save_subfolds_pt, merge_pairs, pick_to_remove
from collections import defaultdict
#%%
frequency = 250
if frequency == 250:
    path = '../ecg_data/data_paper_250/'
else: 
    path = '../ecg_data/data_paper_500/'

#%%
# Define folder paths
ecg_ids = os.listdir(os.path.join(path, 'ecg_within120h_imh_mvo'))
ecgs_sorted = sorted(ecg_ids)
len(ecgs_sorted)

mri_list = os.listdir(os.path.join(path, 'infarct_volume_percent'))
print(mri_list)
# In[48]:


from collections import Counter

unique_patients = sorted(set(f.split('_')[0] for f in ecg_ids))

print(len(unique_patients))

# Extract patient IDs
patient_ids = [f.split('_')[0] for f in ecg_ids]

# Count how many times each patient ID appears
patient_counts = Counter(patient_ids)

# Calculate the mean number of ECGs per patient
mean_ecgs = sum(patient_counts.values()) / len(patient_counts)

print(f"Mean number of ECGs per patient: {mean_ecgs:.2f}")
unique_patients
len(unique_patients)
#%%
# Collect matching data
MVO, EKG, ID, MVO_size, IS_size = [], [], [], [], []
for x in ecgs_sorted:
    print(x)
    result = x.lstrip('0').split('_')[0]
    print(result)


    if  'DS' not in x:
        try:
            MVO_size.append(torch.load(path + 'mvo_volume_percent/' + result +'.pt'))
            IS_size.append(torch.load(path + 'infarct_volume_percent/' + result +'.pt'))
        except:
            MVO_size.append(None)
            IS_size.append(None)
        ID.append(x)
        MVO.append(torch.load(path + 'imh_mvo_within120h/' + x))
        EKG.append(torch.load(path + 'ecg_within120h_imh_mvo/' + x))
    else:
        print('does not work for ', result)

# Convert to tensors
EKG = torch.tensor(EKG).float()
MVO = torch.stack(MVO)
print(len(MVO))
print(len(IS_size))
print(IS_size)

# In[41]
index_to_remove = []
index_to_remove_diff = []
count_duplicates = 0
for i in range(len(EKG)):
    for j in range(i + 1, len(EKG)):
        if torch.equal(EKG[i], EKG[j]):
            print(ID[i], ID[j])
            count_duplicates += 1
            if ID[i].replace('.pt', '').split('_')[0] == ID[j].replace('.pt', '').split('_')[0]:

                    index_to_remove.append((j,i))

            else:
                print('different patients!!!')   
                index_to_remove_diff.append((i,j))

different_patients = [x for pair in index_to_remove_diff for x in pair]
                

print("Exactly duplicate ECGs:", count_duplicates)


#%%
groups = merge_pairs(index_to_remove)
remove = pick_to_remove(groups, ID)

remove += different_patients
print("Groups:", groups)

index_to_remove = remove
ID_new = [ID[i] for i in range(len(ID)) if i not in index_to_remove]

#%%
### we now filter out duplicate ecgs
ID_new = [ID[i] for i in range(len(ID)) if i not in index_to_remove]
EKG = torch.stack([EKG[i] for i in range(len(ID)) if i not in index_to_remove])
MVO = torch.stack([MVO[i] for i in range(len(ID)) if i not in index_to_remove])
IS_size =  [IS_size[i] for i in range(len(ID)) if i not in index_to_remove]
MVO_size = [MVO_size[i] for i in range(len(ID)) if i not in index_to_remove]
ID = ID_new
# In[42]:



seen = {}
duplicates = []

for idx, tensor in enumerate(EKG):
    tensor_hash = hash(tensor.cpu().numpy().tobytes())
    if tensor_hash in seen:
        duplicates.append((seen[tensor_hash], idx))
    else:
        seen[tensor_hash] = idx

if duplicates:
    print(f"Duplicate tensors found at indices: {duplicates}")
else:
    print("No duplicate tensors found.")



#%%
pattern_110 = torch.tensor([1, 1, 0])
pattern_100 = torch.tensor([1, 0, 0])

# Count occurrences
count_110 = sum(torch.equal(x, pattern_110) for x in MVO)
count_100 = sum(torch.equal(x, pattern_100) for x in MVO)

# Avoid division by zero
if (count_110 + count_100) > 0:
    percentage = count_110 / (count_110 + count_100) * 100
    print(f"Percentage of (1,1,0) among (1,1,0) and (1,0,0): {percentage:.2f}%")
else:
    print("No matching (1,1,0) or (1,0,0) patterns found.")
#%%
unique_patients = sorted(set(f.split('_')[0] for f in ID))

print('we have so many patients with IMH and MVO: ', len(unique_patients))

# Extract patient IDs
patient_ids = [f.split('_')[0] for f in ID]

# Count how many times each patient ID appears
patient_counts = Counter(patient_ids)

# Calculate the mean number of ECGs per patient
mean_ecgs = sum(patient_counts.values()) / len(patient_counts)
max_ecgs = max(patient_counts.values())
print(f"Mean number of ECGs per patient: {mean_ecgs:.2f}")
print(f"Max number of ECGs per patient: {max_ecgs:.2f}")
(patient_counts.values())


#%%
## we find matching troponin values , matching in the time sense
troponin_folder = path + 'troponin/'
troponin_matches, troponin_time, ecgs_to_keep = match_troponin_to_ecg(ID, troponin_folder)
# IDs that were kept
ecgs_to_keep_set = set(ecgs_to_keep)

# IDs that were thrown away
ecgs_thrown_away = [ecg_id for ecg_id in ID if ecg_id not in ecgs_to_keep_set]

#%%
indices = [list(ID).index(x) for x in ecgs_to_keep]
EKG_trop = EKG[indices]
MVO_trop = MVO[indices]
ID_trop = np.array(ID)[indices]
Trop = troponin_matches
print(indices)


indices = [list(ID).index(x) for x in ecgs_thrown_away]
EKG_notrop = EKG[indices]
MVO_notrop = MVO[indices]
ID_notrop = np.array(ID)[indices]
Trop_notrop = [0]*len(ID_notrop)


# In[32]:
## how many patients do we have with matching ecg and troponin times
ID_trop = np.array(ID_trop)
patient_ids = list(set([x.split('_')[0] for x in ID]))  # Unique patient IDs
print(len(patient_ids) )

#%% we create train and test splits in advance for troponin analysis


# define output folder
out_folder = f'../ecg_data/data_paper_{frequency}_troponin_all/training_data_{frequency}'
os.makedirs(out_folder, exist_ok=True)

# save each tensor separately
torch.save(ID, os.path.join(out_folder, "IDs_train.pt"))
torch.save(EKG, os.path.join(out_folder, "ecgs_train.pt"))
torch.save(MVO, os.path.join(out_folder, "mvo_train.pt"))

print(f"Saved training data to {out_folder}")

os.makedirs(f'../ecg_data/DATA_{frequency}/training_data_{frequency}_troponin', exist_ok=True)
os.makedirs(f'../ecg_data/DATA_{frequency}/training_data_{frequency}_notroponin', exist_ok=True)

#### the data is saved in that form: in test, there are the data fitting to the current time with/without fitting troponin values, in train, all other data allowed to use for training are saved
save_subfolds_pt(ID_trop, EKG_trop, MVO_trop, ID_trop, Trop, out_folder=f'../ecg_data/DATA_{frequency}/training_data_{frequency}_troponin')
save_subfolds_pt(ID_notrop, EKG_notrop, MVO_notrop, ID_notrop, Trop_notrop, out_folder=f'../ecg_data/DATA_{frequency}/training_data_{frequency}_notroponin')

#%% save all data for bootstrap alg
# 




# %%
