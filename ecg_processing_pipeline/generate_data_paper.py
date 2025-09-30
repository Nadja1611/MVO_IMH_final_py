#!/usr/bin/env python
# coding: utf-8

# In[37]:

import os
import torch
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from collections import defaultdict
from collections import Counter
from collections import defaultdict
from utils import  merge_pairs, pick_to_remove

#%%
frequency = 250
if frequency == 250:
    path = '../ecg_data/data_paper_250/'
else: 
    path = '../ecg_data/data_paper_500/'
# In[47]: here we load the ecgs, ids and labels from ecgs that are before the PCI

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


# In[49]:
# Collect matching data
MVO, EKG, ID, MVO_size, IS_size, patient_with_volume, patient_without_volume = [], [], [], [], [], [], []
for x in ecgs_sorted:
    print(x)
    result = x.lstrip('0').split('_')[0]
    print(result)


    if  'DS' not in x:
        try:
            MVO_size.append(torch.load(path + 'mvo_volume_percent/' + result +'.pt'))
            IS_size.append(torch.load(path + 'infarct_volume_percent/' + result +'.pt'))
        except:
            print('None')
            patient_without_volume.append(result)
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


#%%
index_to_remove = []
index_to_remove_diff = []
count_duplicates = 0
for i in range(len(EKG)):
    for j in range(i + 1, len(EKG)):
        if torch.equal(EKG[i], EKG[j]):
            print(ID[i], ID[j])
            count_duplicates += 1
            if ID[i].replace('.pt', '').split('_')[0] == ID[j].replace('.pt', '').split('_')[0]:
              #  if ID[i].replace('.pt', '').split('_')[1] >  ID[j].replace('.pt', '').split('_')[1]:
                    index_to_remove.append((j,i))
                  #  index_to_keep.append(i)
               # else:
                #    index_to_remove.append(i)
                 #   index_to_keep.append(j)
            else:
                print('different patients!!!')   
                index_to_remove_diff.append((i,j))

different_patients = [x for pair in index_to_remove_diff for x in pair]
                

print("Exactly duplicate ECGs:", count_duplicates)


# In[41]:
groups = merge_pairs(index_to_remove)
remove = pick_to_remove(groups, ID)

remove += different_patients
print("Groups:", groups)

index_to_remove = remove
ID_new = [ID[i] for i in range(len(ID)) if i not in index_to_remove]

#%%
### we now filter out duplicate ecgs
EKG = torch.stack([EKG[i] for i in range(len(ID)) if i not in index_to_remove])
MVO = torch.stack([MVO[i] for i in range(len(ID)) if i not in index_to_remove])
IS_size =  [IS_size[i] for i in range(len(ID)) if i not in index_to_remove]
MVO_size = [MVO_size[i] for i in range(len(ID)) if i not in index_to_remove]    
    

#%%
### we now filter out duplicate ecgs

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



# In[28]:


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



# In[29]:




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




# In[32]:

ID = np.array(ID)
patient_ids = list(set([x.split('_')[0] for x in ID]))  # Unique patient IDs
print(len(patient_ids))

#%% we want to figure out those patients who have ECG BEFORE and AFTER PCI!!!!
# Group files by patient ID
patient_to_times = defaultdict(list)

for entry in ID:  # e.g., '698_-0.3.pt'
    patient_id, time_str = entry.replace('.pt', '').split('_')
    time_val = float(time_str)
    patient_to_times[patient_id].append(time_val)

# Keep only patients who have both negative and positive time values
patients_with_before_and_after = {
    pid for pid, times in patient_to_times.items()
    if any(t < 0 for t in times) and any(t > 0 for t in times)
}

print(f"Patients with both pre- and post-PCI ECGs: {len(patients_with_before_and_after)}")
patients_with_before_and_after = list(patients_with_before_and_after)
#%% save all data for bootstrap alg
# 

os.makedirs(f'../ecg_data/DATA_{frequency}/training_data_{frequency}', exist_ok=True)
fold_path = f'../ecg_data/DATA_{frequency}/training_data_{frequency}'
# Save ECGs
torch.save(EKG, f"{fold_path}/ecgs_train.pt")

# Save MVO
torch.save(MVO, f"{fold_path}/mvo_train.pt")

# Save IDs
torch.save(ID, f"{fold_path}/IDs_train.pt")

# Save IS_size
torch.save(np.array(IS_size), f"{fold_path}/IS_size_train.pt")

# Save MVO_size
torch.save(np.array(MVO_size), f"{fold_path}/mvo_size_train.pt")

#%%
#### we save the testing data for the different time points that are avaialble 
timings = ['before', '0-12', '12-36', '36-120']
files = ID
values = np.array([float(f.split('_')[1].replace('.pt','')) for f in files])
# Create boolean masks
mask_before = values < 0
mask_0_12 = (values >= 0) & (values < 12)
mask_12_36 = (values >= 12) & (values < 36)
mask_36_120 = (values >= 36) & (values < 120)


for t in timings:
    os.makedirs(f'../ecg_data/DATA_{frequency}/training_data_{frequency}_times/{t}/', exist_ok=True)
    fold_path = f'../ecg_data/DATA_{frequency}/training_data_{frequency}_times/{t}/'

    if t == 'before':
        # Save ECGs
        torch.save(EKG[mask_before], f"{fold_path}/ecgs_test.pt")
        # Save MVO
        torch.save(MVO[mask_before], f"{fold_path}/mvo_test.pt")
        # Save IDs
        torch.save(ID[mask_before], f"{fold_path}/IDs_test.pt")
        print(EKG[mask_before].shape)
    if t == '0-12':
        # Save ECGs
        torch.save(EKG[mask_0_12], f"{fold_path}/ecgs_test.pt")
        # Save MVO
        torch.save(MVO[mask_0_12], f"{fold_path}/mvo_test.pt")
        # Save IDs
        torch.save(ID[mask_0_12], f"{fold_path}/IDs_test.pt")
    
    
    if t == '12-36':
        # Save ECGs
        torch.save(EKG[mask_12_36], f"{fold_path}/ecgs_test.pt")
        # Save MVO
        torch.save(MVO[mask_12_36], f"{fold_path}/mvo_test.pt")
        # Save IDs
        torch.save(ID[mask_12_36], f"{fold_path}/IDs_test.pt")



    if t == '36-120':
        # Save ECGs
        torch.save(EKG[mask_36_120], f"{fold_path}/ecgs_test.pt")
        # Save MVO
        torch.save(MVO[mask_36_120], f"{fold_path}/mvo_test.pt")
        # Save IDs
        torch.save(ID[mask_36_120], f"{fold_path}/IDs_test.pt")
        print(ID[mask_36_120].shape
)
    

        #%%
        # Extract the number after the underscore




# %%
num_nones = IS_size.count(None)
print('missing infarct and mvo volumes, as MRI not there :', num_nones)  # 3
# %%
