#%%
import neurokit2 as nk
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import os
#%%
# Simulate noisy 12-lead ECG
ti = np.random.normal((-70, -15, 0, 15, 100), 3)
ai = np.random.normal((1.2, -5, 30, -7.5, 0.75), 1)
bi = np.random.normal((0.25, 0.1, 0.1, 0.1, 0.4), 0.05)
ecg12 = nk.ecg_simulate(duration=10, method="multileads", ti=ti, ai=ai, bi=bi)

# Plot multilead ECG
ecg12.iloc[:10000].plot(subplots=True)
plt.show()

#%%
# R-peak detection on lead 0
SAMPLING_RATE = 1000
ecg_cleaned = nk.ecg_clean(ecg12.iloc[:, 0], sampling_rate=SAMPLING_RATE)
signals, info = nk.ecg_peaks(ecg_cleaned, sampling_rate=SAMPLING_RATE)
rpeaks = info["ECG_R_Peaks"]

# Visualize
nk.events_plot(rpeaks, ecg_cleaned)
plt.show()

# %%
_, waves_peak = nk.ecg_delineate(ecg_cleaned, rpeaks, sampling_rate=SAMPLING_RATE, method="peak")

# Zooming into the first 3 R-peaks, with focus on T_peaks, P-peaks, Q-peaks and S-peaks
plot = nk.events_plot([waves_peak['ECG_T_Peaks'][:3], 
                       waves_peak['ECG_P_Peaks'][:3],
                       waves_peak['ECG_Q_Peaks'][:3],
                       waves_peak['ECG_S_Peaks'][:3]], ecg_cleaned[:4 * SAMPLING_RATE])
# %%
# Delineate the ECG signal and visualizing all P-peaks boundaries
signal_peak, waves_peak = nk.ecg_delineate(ecg_cleaned, 
                                           rpeaks, 
                                           sampling_rate=SAMPLING_RATE,
                                           method="peak", 
                                           show=True, 
                                           show_type='bounds_P')
# %%
# Delineate the ECG signal
signal_cwt, waves_cwt = nk.ecg_delineate(ecg_cleaned, 
                                         rpeaks, 
                                         sampling_rate=SAMPLING_RATE, 
                                         method="cwt", 
                                         show=True, 
                                         show_type='all')
# %%
# Visualize P-peaks and T-peaks
signal_cwt, waves_cwt = nk.ecg_delineate(ecg_cleaned, 
                                         rpeaks, 
                                         sampling_rate=SAMPLING_RATE, 
                                         method="cwt", 
                                         show=True, 
                                         show_type='peaks')
# %%
len(signal_cwt['ECG_P_Onsets'][signal_cwt['ECG_P_Onsets']>0])
# %%
# Delineate the ECG signal
signal_cwt, waves_cwt = nk.ecg_delineate(ecg_cleaned, 
                                         rpeaks, 
                                         sampling_rate=SAMPLING_RATE, 
                                         method="cwt", 
                                         show=True, 
                                         show_type='all')
# %%
frequency = 500
if frequency == 250:
    path = '../ecg_processing_pipeline/data_paper_250/'
else: 
    path = '../ecg_processing_pipeline/data_paper/'
# In[47]: here we load the ecgs, ids and labels from ecgs that are before the PCI

# Load ECGs, IDs, and labels from ECGs that are before the PCI
ids_before_pci = torch.load(os.path.join(path, 'IDs_BEFORE_PCI.pt'))
ecgs_before = torch.load(os.path.join(path, 'ECGs_BEFORE_PCI.pt'))
mvos_before = torch.load(os.path.join(path, 'MVO_IMHs_BEFORE_PCI.pt'))

ecgs_sorted = sorted(ids_before_pci)
len(ecgs_sorted)

# %%
SAMPLING_RATE = 500
ecg_cleaned = nk.ecg_clean(ecgs_before[19, 1], sampling_rate=SAMPLING_RATE)
signals, info = nk.ecg_peaks(ecg_cleaned, sampling_rate=SAMPLING_RATE)
rpeaks = info[ "ECG_R_Peaks"]

# Visualize
nk.events_plot(rpeaks, ecg_cleaned)              
plt.show()
_, waves_peak = nk.ecg_delineate(ecg_cleaned, rpeaks, sampling_rate=SAMPLING_RATE, method="peak")

# Zooming into the first 3 R-peaks, with focus on T_peaks, P-peaks, Q-peaks and S-peaks
plot = nk.events_plot([waves_peak['ECG_T_Peaks'][:3], 
                       waves_peak['ECG_P_Peaks'][:3],
                       waves_peak['ECG_Q_Peaks'][:3],
                       waves_peak['ECG_S_Peaks'][:3]], ecg_cleaned[:4 * SAMPLING_RATE])
# %%
# Delineate the ECG signal and visualizing all P-peaks boundaries
signal_peak, waves_peak = nk.ecg_delineate(ecg_cleaned, 
                                           rpeaks, 
                                           sampling_rate=SAMPLING_RATE,
                                           method="peak", 
                                           show=True, 
                                           show_type='bounds_P')
# %%
# Delineate the ECG signal
signal_cwt, waves_cwt = nk.ecg_delineate(ecg_cleaned, 
                                         rpeaks, 
                                         sampling_rate=SAMPLING_RATE, 
                                         method="cwt", 
                                         show=True, 
                                         show_type='all')
# %%
# Visualize P-peaks and T-peaks
signal_cwt, waves_cwt = nk.ecg_delineate(ecg_cleaned, 
                                         rpeaks, 
                                         sampling_rate=SAMPLING_RATE, 
                                         method="dwt", 
                                         show=True, 
                                         show_type='peaks')
# %%
len(signal_cwt['ECG_P_Onsets'][signal_cwt['ECG_P_Onsets']>0])
# %%
# Delineate the ECG signal
signal_cwt, waves_cwt = nk.ecg_delineate(ecg_cleaned, 
                                         rpeaks, 
                                         sampling_rate=SAMPLING_RATE, 
                                         method="cwt", 
                                         show=True, 
                                         show_type='all')

# %%
fig, axarr = plt.subplots(6, 2, sharex=True)
axarr = axarr.T.ravel()
for i in range(12):
    axarr[i].plot(ecgs_before[19, i])
# %%
