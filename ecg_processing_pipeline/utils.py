#%%
import os
import torch
import numpy as np
from scipy import sparse
import scipy.signal
from scipy.sparse.linalg import spsolve
import os
import matplotlib.pyplot as plt
from airPLS import airPLS
import pandas as pd
from datetime import datetime, timedelta
from sklearn.model_selection import KFold
from collections import defaultdict
from typing import Sequence
from numpy.typing import ArrayLike
import neurokit2 as nk

#%%
class Normalisation(object):
    """
    Normalise the data.
    """
    def __init__(self, mode="sample_wise", groups=[3, 6, 12]) -> None:
        self.mode = mode
        self.groups = groups

    def __call__(self, sample) -> np.array:
        sample_dtype = sample.dtype

        if self.mode == "sample_wise":
            mean = np.mean(sample)
            var = np.var(sample)
        
        elif self.mode == "channel_wise":
            mean = np.mean(sample, axis=-1, keepdims=True)
            var = np.var(sample, axis=-1, keepdims=True)
        
        elif self.mode == "group_wise":
            mean = []
            var = []

            lower_bound = 0
            for idx in self.groups:

                mean_group = np.mean(sample[lower_bound:idx], axis=(0, 1), keepdims=True)
                print('g' , mean_group)
                mean_group1 = np.mean(sample[lower_bound:idx], keepdims=True)
                print('g1', mean_group1)
                mean_group = np.repeat(mean_group, repeats=int(idx-lower_bound), axis=0)
                var_group = np.var(sample[lower_bound:idx], axis=(0, 1), keepdims=True)
                var_group = np.repeat(var_group, repeats=int(idx-lower_bound), axis=0)
                lower_bound = idx

                mean.extend(mean_group)
                var.extend(var_group)

            mean = np.array(mean, dtype=sample_dtype)
            var = np.array(var, dtype=sample_dtype)

        normalised_sample = (sample - mean) / (var + 1.e-5)**.5

        return normalised_sample
    

def baseline_als(y, lam=1e8, p=1e-2, niter=10):
    """
    Paul H. C. Eilers and Hans F.M. Boelens: Baseline Correction with Asymmetric Least Squares Smoothing
    """
    L = len(y)
    D = sparse.diags([1,-2,1], [0,-1,-2], shape=(L, L-2))
    D = lam * D.dot(D.transpose())
    w = np.ones(L)
    W = sparse.spdiags(w, 0, L, L)
    for i in range(niter):
        W.setdiag(w)
        Z = W + D
        z = spsolve(Z, w*y)
        w = p * (y > z) + (1-p) * (y < z)
    return z


def process_ecg(sample):
    # remove nan
    sample = np.nan_to_num(sample)
    # clamp
    sample_std = sample.std()
    sample = np.clip(sample, a_min=-4*sample_std, a_max=4*sample_std)

    # remove baseline wander
    baselines = np.zeros_like(sample)
    for lead in range(sample.shape[0]):
        baselines[lead] = baseline_als(sample[lead], lam=1e7, p=0.3, niter=5)
    sample = sample - baselines

    # normalise 
    transform = Normalisation(mode="channel_wise", groups=[3, 6, 12])
    sample = transform(sample)

    return sample

def process_ecg_nobl(sample):
    print(sample.shape)
    sample = np.nan_to_num(sample)


    # normalise 
    transform = Normalisation(mode="channel_wise", groups=[3, 6, 12])
    sample = transform(sample)

    return sample



"""Provides algorithms and utilities for signal processing."""


def filter_ecg_signal(ECG, fs):               
    #filtered_signal = nk.signal_filter(ECG, sampling_rate=500, 
     #                              lowcut=None, highcut=1, method="butterworth")

    cleaned_ecg = nk.ecg_clean(ECG, sampling_rate=fs, method="neurokit",  powerline = 50)
           
    _, info = nk.ecg_peaks(cleaned_ecg, sampling_rate=fs)
    return cleaned_ecg, info



def simple_peak_detector(
    x: ArrayLike, fs: float, lp: float = 1.5, mindist: float = 0.4
) -> np.ndarray:
    """Simple algorithm looking for peaks in the lowpass-filtered absolute signal.

    Args:
        x: 1D input signal
        fs: sample rate of the input signal
        lp: cutoff frequency for the lowpass filter
        mindist: minimum distance between peaks

    Returns:
        array of peak indices
    """
    lp = scipy.signal.iirfilter(N=4, Wn=lp, btype="low", output="sos", fs=fs)
    xfilt = scipy.signal.sosfiltfilt(lp, np.abs(x))
    return scipy.signal.find_peaks(xfilt, distance=int(mindist * fs))[0]


def refine_peak(idx: int, signal: ArrayLike, window: int) -> int:
    """Find the local maximum in a region close to the given index."""
    start = max(0, idx - window)
    stop = min(np.shape(signal)[0], idx + window)

    return int(start + np.argmax(np.asarray(signal)[start:stop]))


def refine_peaks(indices: ArrayLike, signal: ArrayLike, window: int) -> np.ndarray:
    """Find local maxima near given coarse peak estimates."""
    peaks = [refine_peak(idx, signal, window) for idx in np.asarray(indices, dtype=int)]
    return np.array(peaks)


def extract_window(x: np.ndarray, idx: int, nbefore: int, nafter: int) -> np.ndarray:
    """Extract window from signal around a single peak location.

    The signal is zero-padded if needed. To extract waveforms for multiple peaks at
    once, use the `extract_waveforms` function.

    Args:
        x: n-dimensional input. First axis must be time.
        idx: index around which to extract the window
        nbefore: number of samples before the peak
        nafter: number of samples after the peak

    Returns:
        extracted window
    """
    lpad = max(0, nbefore - idx)
    rpad = max(0, idx + nafter - len(x))
    snip = x[idx - nbefore + lpad : idx + nafter - rpad]
    return np.r_[np.zeros_like(x[:lpad]), snip, np.zeros_like(x[:rpad])]


def extract_waveform(
    x: np.ndarray,
    idx: int,
    fs: float,
    before: float,
    after: float | None = None,
) -> np.ndarray:
    """Extract waveform from signal around peak locations.

    Convenience function working with sample rate and time units instead of samples.
    For bulk extraction, use the `extract_waveforms` function.
    """
    if after is None:
        after = before
    nbefore = int(before * fs)
    nafter = int(after * fs)
    return extract_window(x, idx, nbefore, nafter)


def extract_waveforms(
    x: np.ndarray,
    indices: Sequence | np.ndarray,
    fs: float,
    before: float,
    after: float | None = None,
) -> np.ndarray:
    """Extract waveforms from signal around peak locations.

    Args:
        x: n-dimensional input. First axis must be time.
        indices: array of peak indices
        fs: sample rate of the input signal
        before: included time before the peak (in seconds)
        after: included time after the peak (in seconds)

    Returns:
        array of extracted waveforms NxTxC (N: number of peaks, T: time, C: channels)
    """
    return np.array([extract_waveform(x, idx, fs, before, after) for idx in indices])

# %%
def match_troponin_to_ecg(ID, troponin_folder, time_tolerance=6.0):
    """
    Matches troponin measurements to ECG times.
    
    Parameters:
        ID (list of str): List of ECG filenames.
        troponin_folder (str): Path to folder containing troponin .pt files.
        time_tolerance (float): Maximum allowed time difference in hours between ECG and troponin.
        
    Returns:
        troponin_matches (list): Matched troponin values.
        troponin_time (list): Times of matched troponin measurements.
        ecgs_to_keep (list): ECG filenames with matched troponin measurements.
    """
    troponin_time = []
    troponin_matches = []
    ecgs_to_keep = []

    for x in ID:
        result = x.lstrip('0').split('_')[0]

        # Skip DS cases
        if 'DS' in x:
            troponin_matches.append(np.nan)
            continue

        # Extract ECG timing from filename
        ecg_time = float(x.split('_')[1].replace('.pt',''))

        # Load patient's troponin files
        patient_troponin_files = [f for f in os.listdir(troponin_folder) if f.startswith(result+'_')]
        if not patient_troponin_files:
            continue

        # Extract times and values from filenames
        trop_times = np.array([float(f.split('_')[1].replace('.pt','')) for f in patient_troponin_files])
        trop_values = np.array([torch.load(os.path.join(troponin_folder, f)).item() for f in patient_troponin_files])

        # Keep only negative or positive timings according to ECG
        mask = trop_times < 0 if ecg_time < 0 else trop_times > 0
        trop_times = trop_times[mask]
        trop_values = trop_values[mask]

        if trop_times.size == 0:
            continue

        # Find closest troponin measurement within tolerance
        time_diffs = np.abs(trop_times - ecg_time)
        closest_idx = np.argmin(time_diffs)
        if time_diffs[closest_idx] <= time_tolerance:
            print(result)
            troponin_matches.append(trop_values[closest_idx])
            troponin_time.append(trop_times[closest_idx])
            ecgs_to_keep.append(x)

    return troponin_matches, troponin_time, ecgs_to_keep




def save_subfolds_pt(files, EKG, MVO, ID, Trop, out_folder='subfolds'):
    """
    Split arrays based on timing in `files` and save each subfold as .pt files
    in a folder named according to the timing range.
    """
    os.makedirs(out_folder, exist_ok=True)
    
    files = np.array(files)
    times = np.array([float(f.split('_')[1].replace('.pt','')) for f in files])
    
    # Define subfolds with names
    subfold_defs = [
        ('before', times < 0),
        ('0-12', (times >= 0) & (times < 12)),
        ('12-36', (times >= 12) & (times < 36)),
        ('36-120', (times >= 36) & (times < 120)),
    ]
    
    # Filter main arrays to only include files in `files`
    indices_to_keep = [i for i, f in enumerate(ID) if f in files]
    EKG_sub = np.array(EKG)[indices_to_keep]
    MVO_sub = np.array(MVO)[indices_to_keep]
    ID_sub = np.array(ID)[indices_to_keep]
    Trop_sub = np.array(Trop)[indices_to_keep]
    files_sub = np.array(ID)[indices_to_keep]
    
    # Save each subfold
    for name, mask in subfold_defs:
        fold_folder = os.path.join(out_folder, name)
        os.makedirs(fold_folder, exist_ok=True)
        
        mask_sub = np.array([f in files for f in files_sub]) & mask
        if mask_sub.sum() == 0:
            continue
        torch.save(EKG_sub[mask_sub], os.path.join(fold_folder, 'ecgs_test.pt'))
        torch.save(MVO_sub[mask_sub], os.path.join(fold_folder, 'mvo_test.pt'))
        torch.save(ID_sub[mask_sub], os.path.join(fold_folder, 'IDs_test.pt'))
        torch.save(Trop_sub[mask_sub], os.path.join(fold_folder, 'troponin_test.pt'))
        print(f"Saved {mask_sub.sum()} test samples to {fold_folder}")

        mask_train = (np.array([f in files for f in files]) &  ~mask)#%%
        torch.save(EKG_sub[mask_train], os.path.join(fold_folder, 'ecgs_train.pt'))
        torch.save(MVO_sub[mask_train], os.path.join(fold_folder, 'mvo_train.pt'))
        torch.save(ID_sub[mask_train], os.path.join(fold_folder, 'IDs_train.pt'))
        torch.save(Trop_sub[mask_train], os.path.join(fold_folder, 'troponin_train.pt'))
        print(f"Saved {mask_train.sum()} training samples to {fold_folder}")

def merge_pairs(pairs):
    graph = defaultdict(set)
    for a, b in pairs:
        graph[a].add(b)
        graph[b].add(a)

    visited = set()
    groups = []

    def dfs(node, group):
        visited.add(node)
        group.add(node)
        for neighbor in graph[node]:
            if neighbor not in visited:
                dfs(neighbor, group)

    for node in graph:
        if node not in visited:
            group = set()
            dfs(node, group)
            groups.append(sorted(group))
    return groups


def pick_to_remove(groups, ID):
    remove_indices = []
    for group in groups:
        earliest = min(group, key=lambda idx: float(ID[idx].split('_')[-1].replace('.pt', '')))
        to_remove = [idx for idx in group if idx != earliest]
        remove_indices.extend(to_remove)
    return remove_indices


# %%
