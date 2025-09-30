import os
import numpy as np
import torch
import pydicom as dcm
import torch.nn.functional as F
import pandas as pd 
import matplotlib.pyplot as plt
from skimage.transform import resize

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


# Read the marina stemi Excel file
excel_file = '../excels/Mastertabelle Stand 15.02.2025.xlsx'
df = pd.read_excel(excel_file)
df['Revasc_time_(dd.mm.yyyy hh:mm)'] = pd.to_datetime(df['Revasc_time_(dd.mm.yyyy hh:mm)'], format='%d.%m.%y %H:%M')

save_dir = '../mri_data/extracted_volumes'
os.makedirs(save_dir + '/mvo/', exist_ok=True )
os.makedirs(save_dir + '/mvo_bin/', exist_ok=True)
os.makedirs(save_dir + '/vol_infarct/', exist_ok=True)
os.makedirs(save_dir + '/cine_tensors', exist_ok=True)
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


path_mri = '../mri_data'
path = os.path.join(path_mri, '/Cine_phases')
data_dir_lge = os.path.join(path_mri, "LGE/")
data_dir_lge_seg = os.path.join(path_mri, "LGE_segmentations_LV_Scar_MVO")


for pat in os.listdir(path)[:]:
    print(pat)
    volume = []
    volume_lge_seg = []
    volume_lge = []

    try:
        if pat in os.listdir(data_dir_lge_seg):
            
            label_row = df[df['Laufnusmmer_Marina_STEMI'] == int(pat.split('_')[0])]
            revasc_date = label_row['Revasc_time'].values[0]
            print(revasc_date)
            if label_row.empty:
                continue
            labels.append(torch.eye(2)[int(label_row['IMH_BL_Nein=0_Ja=1'].values[0])])
            if int(label_row['IMH_BL_Nein=0_Ja=1'].values[0]) ==1:
                print(pat + ' has a IMH')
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

            middle_seg_slice = dcm.dcmread(seg_file_middle).pixel_array
            middle_seg_slice = constant_pad(middle_seg_slice, 256)

            middle_seg_array = middle_seg_slice > 0
            for f in dicoms_seg:
                seg_file = os.path.join(newpath_lge_seg, f)
                seg_slice = dcm.dcmread(seg_file)
                seg_array = seg_slice.pixel_array > 2
                seg_array_heart = seg_slice.pixel_array > 0
                mvo_array = seg_slice.pixel_array > 3

                pixel_spacing = seg_slice.PixelSpacing
                thickness = seg_slice.SpacingBetweenSlices
                V += np.sum(seg_array * thickness * pixel_spacing[0] * pixel_spacing[1])
                M += np.sum(mvo_array * thickness * pixel_spacing[0] * pixel_spacing[1])

            scar_volume.append(V/1000)
            mvo_volume.append(M/1000)
            if M > 0:
                bin =[1,0]
            else:
                bin = [0,1]  

            print('bin '+ str(bin))
            torch.save(torch.tensor(M),   save_dir + '/mvo/' +  pat.split('_')[0] + '.pt')
            torch.save(torch.tensor(bin), save_dir + '/mvo_bin/' +  pat.split('_')[0] + '.pt')
            torch.save(torch.tensor(V),   save_dir + '/vol_infarct/' +  pat.split('_')[0] + '.pt')

            patch_lge = extract_patch(lge_image, middle_seg_array)
            Volume_lge.append(torch.tensor(resize(patch_lge, (210,210))))
            patch_seg = extract_patch(middle_seg_slice, middle_seg_array)
            Volume_lge_seg.append(torch.tensor(resize(patch_seg, (210,210))))

            # Cine volume
            cine_volume = []
            for phase in os.listdir(os.path.join(path, pat)):
                if 'DS' not in pat and 'DS' not in phase and 'png' not in phase and 'mid_dia' not in phase:
                    print(phase)
                    cine_path = os.path.join(path, pat, phase)
                    dicoms_cine = sorted([f for f in os.listdir(cine_path)])
                    cine_file = os.path.join(cine_path, dicoms_cine[middle_index])
                    cine_image = dcm.dcmread(cine_file).pixel_array
                    cine_image = constant_pad(cine_image, 256)
                    patch_cine = extract_patch(cine_image, middle_seg_array)
                    patch_cine = resize(patch_cine, (210, 210))
                    patch_cine = patch_cine - np.min(patch_cine)
                    patch_cine = patch_cine/(np.max(patch_cine)+1e-9)
                    cine_volume.append(patch_cine)

            Volume.append(torch.tensor(cine_volume))
            torch.save(torch.tensor(cine_volume), save_dir + '/cine_tensors/' + pat.split('_')[0] + '.pt')


    except Exception as e:
        print(f"For {pat}, it failed due to: {str(e)}")


print('len vol ' + str(len(Volume)))  
print(len(Volume_lge))  

print(len(labels))
for i in range(len(Volume)):     
    print(Volume[i].shape) 

print(len(patient_ids))
print((scar_volume))
print((mvo_volume))

# Create a DataFrame after your main loop
data = {
    'Patient ID': patient_ids,
    'Volume': scar_volume,
    'MVO_Volume': mvo_volume,
    'Label': labels,
    'Revasc_time': Revasc_times
}
df_output = pd.DataFrame(data)

# Export to Excel
output_file = '/Users/nadjagruber/Documents/MVO_Project_Technical/excels/Patient_Volume_Data.xlsx'
df_output.to_excel(output_file, index=False)
print(f"Data saved to {output_file}")

# Initialize filtered lists
filtered_patient_ids = []
filtered_volume = []
filtered_labels = []
filtered_scar_volume = []
filtered_mvo_volume = []
filtered_revasc = []
print(len(Volume))
print(len(scar_volume))
# Iterate through the data
for i in range(len(scar_volume)):
    if scar_volume[i] != 0 and Volume[i].shape[0]==3:
        filtered_patient_ids.append(patient_ids[i])
        filtered_volume.append(Volume[i])
        filtered_labels.append(labels[i])
        filtered_revasc.append(Revasc_times[i])
        filtered_scar_volume.append(scar_volume[i])
        filtered_mvo_volume.append(mvo_volume[i])

# Check lengths of filtered lists
print(len(filtered_volume))
print(len(filtered_scar_volume))
print(len(filtered_mvo_volume))

print(filtered_labels)
print(len(filtered_labels))

# Print shapes of the filtered Volume list


print(len(filtered_patient_ids))

# Create a DataFrame after filtering
data = {
    'Patient ID': filtered_patient_ids,
    'Volume_CNN': filtered_scar_volume,
    'MVO_Volume_CNN': filtered_mvo_volume,
    'MVO_yes_CNN=1': [1 if num > 0 else 0 for num in filtered_mvo_volume],
    'Label': filtered_labels,
    'Revasc_time': filtered_revasc

}
df_output = pd.DataFrame(data)
filtered_binary_mvo_volume =  [1 if num > 50 else 0 for num in filtered_mvo_volume]
# Export to Excel
#output_file = '/Users/nadjagruber/Documents/MVO_Project_Technical/excels/Patient_Volume_Data_filtered_cineslices.xlsx'
#df_output.to_excel(output_file, index=False)
#print(f"Data saved to {output_file}")


