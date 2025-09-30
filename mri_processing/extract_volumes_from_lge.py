#%%
import os
import numpy as np
import torch
import pydicom as dcm
import torch.nn.functional as F
import pandas as pd 
import matplotlib.pyplot as plt
from skimage.transform import resize
import pandas as pd

### this script reads in the lge and segmented lge data and extracts the volumes of
# MVO and infarct scar per patient
#%%
def constant_pad(x, size, c=0):
    padding_size = ((0, size - x.shape[0]), (0, size - x.shape[1]))
    return np.pad(x, padding_size, mode='constant', constant_values=c)



def extract_patch(image, mask, patch_size=(150, 150)):
    # Calculate centroid of the segmentation mask
    indices = np.argwhere(mask == 1)
    centroid = np.mean(indices, axis=0).astype(int)
    
    # Patch dimensions
    patch_height, patch_width = patch_size
    half_height, half_width = patch_height // 2, patch_width // 2
    
    # Calculate the patch's top-left and bottom-right corners
    y_min = max(centroid[0] - half_height, 0)
    y_max = min(centroid[0] + half_height, image.shape[0])
    x_min = max(centroid[1] - half_width, 0)
    x_max = min(centroid[1] + half_width, image.shape[1])
    
    # Ensure the patch is exactly 100x100, adjust if near boundaries
    if y_max - y_min < patch_height:
        if y_min == 0:
            y_max = patch_height
        elif y_max == image.shape[0]:
            y_min = image.shape[0] - patch_height
    if x_max - x_min < patch_width:
        if x_min == 0:
            x_max = patch_width
        elif x_max == image.shape[1]:
            x_min = image.shape[1] - patch_width

    # Extract patch from the image
    patch = image[y_min:y_max, x_min:x_max]
    return patch
#%%

# Read the marina stemi Excel file
excel_file = '../excels/Mastertabelle Stand 15.02.2025.xlsx'
df = pd.read_excel(excel_file)
df['Revasc_time'] = pd.to_datetime(df['Revasc_time'], format='%d.%m.%y %H:%M')
#%%
save_dir = '../mri_data/extracted_volumes'
os.makedirs(save_dir + '/mvo/', exist_ok=True )
os.makedirs(save_dir + '/mvo_bin/', exist_ok=True)
os.makedirs(save_dir + '/vol_infarct/', exist_ok=True)
os.makedirs(save_dir + '/cine_tensors', exist_ok=True)
os.makedirs(save_dir + '/infarct_volume_percent', exist_ok=True)
os.makedirs(save_dir + '/mvo_volume_percent', exist_ok=True)

# Ensure the following lists are defined where your loop processes patient data
patient_ids = []  # Store patient IDs
volume = []
Volume = []
volume_lge = []
Volume_lge = []
volume_lge_seg = []
Volume_lge_seg = []
Revasc_times = []
scar_volume = []
mvo_volume = []
mvo_binary = []
labels = []
cine_heatmap = []


data_dir_lge = "../mri_data/BL/LGE/"
data_dir_lge_seg = "..//mri_data/segementations/segmentations/"

rel_volume_scar, rel_volume_mvo, volume_scar, volume_mvo, volume_myo = [], [],  [], [], []
for pat in sorted(os.listdir(data_dir_lge)[:]):
    print(pat)
    volume = []
    volume_lge_seg = []
    volume_lge = []


    if pat in os.listdir(data_dir_lge) and pat in os.listdir(data_dir_lge_seg):
        if pat != '.DS_Store' and pat != '1575_20220905' and pat!= '1794_20240514':
        
            label_row = df[df['Laufnummer'] == int(pat.split('_')[0])]
            revasc_date = label_row['Revasc_time'].values[0]
            print(revasc_date)
            if label_row.empty:
                continue

            # Cine MRI loading
            newpath_lge = os.path.join(data_dir_lge, pat)
            dicoms_lge = sorted([f for f in os.listdir(newpath_lge)], key=lambda x: dcm.dcmread(os.path.join(newpath_lge, x)).InstanceNumber)
            middle_index = len(dicoms_lge) // 2
            # Segmentation loading
            newpath_lge_seg = os.path.join(data_dir_lge_seg, pat)
            dicoms_seg = sorted([f for f in os.listdir(newpath_lge_seg)], key=lambda x: dcm.dcmread(os.path.join(newpath_lge_seg, x)).InstanceNumber)

            if len(dicoms_lge) == len(dicoms_seg):
                # Proceed with the same middle_index
                lge_file = os.path.join(newpath_lge, dicoms_lge[middle_index])
                seg_file_middle = os.path.join(newpath_lge_seg, dicoms_seg[middle_index])
            else:
                print(f"Mismatch for patient {pat}: LGE({len(dicoms_lge)}) vs Seg({len(dicoms_seg)})")


            lge_image = dcm.dcmread(lge_file).pixel_array
            lge_image = constant_pad(lge_image, 256)
            patient_ids.append(pat.split('_')[0])
            Revasc_times.append(revasc_date)


            V = 0
            M = 0
            Myocard = 0


            for f in dicoms_seg:
                seg_file = os.path.join(newpath_lge_seg, f)
                seg_slice = dcm.dcmread(seg_file)
                seg_array = seg_slice.pixel_array > 2
                seg_array_heart = seg_slice.pixel_array > 1
                mvo_array = seg_slice.pixel_array > 3
 
                pixel_spacing = seg_slice.PixelSpacing
                thickness = seg_slice.SliceThickness
                V += np.sum(seg_array * thickness * pixel_spacing[0] * pixel_spacing[1])
                M += np.sum(mvo_array * thickness * pixel_spacing[0] * pixel_spacing[1])
                Myocard += np.sum(seg_array_heart * thickness * pixel_spacing[0] * pixel_spacing[1])

            print('myo ', Myocard)
            print('scar ', V*100/Myocard)
            print('mvo ', M*100/Myocard)


            volume_myo.append(Myocard)  # if you want to keep myocardium volume
            volume_mvo.append(M)
            volume_scar.append(V)
            rel_volume_mvo.append(M*100/Myocard)
            rel_volume_scar.append(V*100/Myocard)

            if M > 0:
                bin =[1,0]
            else:
                bin = [0,1]  

            print('bin '+ str(bin))

            torch.save(torch.tensor(V*100/Myocard),   save_dir + '/infarct_volume_percent/' +  pat.split('_')[0] + '.pt')
            torch.save(torch.tensor(M*100/Myocard),   save_dir + '/mvo_volume_percent/' +  pat.split('_')[0] + '.pt')

            torch.save(torch.tensor(M),   save_dir + '/mvo/' +  pat.split('_')[0] + '.pt')
            torch.save(torch.tensor(bin), save_dir + '/mvo_bin/' +  pat.split('_')[0] + '.pt')
            torch.save(torch.tensor(V),   save_dir + '/vol_infarct/' +  pat.split('_')[0] + '.pt')
# %%
# Create DataFrame summarizing MVO and scar metrics
summary_df = pd.DataFrame({
    'Patient_ID': patient_ids,
    'Scar_volume_ml': [round(v, 2) for v in volume_scar],
    'Scar_volume_%': [round(v,2) for v in rel_volume_scar],
    'MVO_volume_ml': [round(v, 2) for v in volume_mvo],
    'MVO_volume_%': [round(v, 2) for v in rel_volume_mvo],
    'Myocard_volume_ml': [round(m, 2) for m in volume_myo],
    'MVO_binary': [1 if v > 0 else 0 for v in volume_mvo]
})
# Ensure both are string for merging
summary_df['Patient_ID'] = summary_df['Patient_ID'].astype(str)
df['Laufnummer'] = pd.to_numeric(df['Laufnummer'], errors='coerce').dropna().astype(int).astype(str)

# Then merge
summary_df = summary_df.merge(
    df[['Laufnummer', 'CNN_Rel_Infarkt_BL_%', 'CNN_MVO_BL_ml']],
    left_on='Patient_ID',
    right_on='Laufnummer',
    how='left'
)

# Optionally drop 'Laufnummer' from the merged result
summary_df.drop(columns=['Laufnummer'], inplace=True)


# Save to Excel
output_path = '../excels/mvo_scar_summary.xlsx'
summary_df.to_excel(output_path, index=False)
print(f"Summary saved to: {output_path}")

# %%
