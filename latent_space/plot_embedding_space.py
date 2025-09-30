#%%
import torch
from sklearn.decomposition import PCA
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import umap
import os
import pandas as pd
import numpy as np
import re
from collections import defaultdict
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import numpy as np
from matplotlib.patches import Patch
# %%

# Load the Excel file
file_path = '../excels/overview_excel_with_times.xlsx'
df = pd.read_excel(file_path)

# Display the first few rows
print(df.head())
excel = df
excel['CNN_Rel_Infarkt_BL_%']
# %%
data = torch.load('./embeddings.pt')
embeddings = data['features']
labels = np.concatenate(data['labels'])
patients = data['patients']
print(labels)
print(labels.shape)
# %%


# Define colormaps

soft_red = '#C62828'   # warm side (positive)
petrol = '#77B5A9'     # cool side (negative)

# Define your colors
colors = [petrol, '#ffffff', soft_red]  # diverging: cool → neutral → warm
cmap_name = 'petrol_softred'

# Create the colormap
custom_cmap = mcolors.LinearSegmentedColormap.from_list(cmap_name, colors, N=256)

# Optional: register it globally using cm, not plt

# Visualize the colormap
gradient = np.linspace(0, 1, 256).reshape(1, -1)
plt.figure(figsize=(8, 1.2))
plt.imshow(gradient, aspect='auto', cmap=custom_cmap)
plt.axis('off')
plt.title("Custom Diverging Colormap: Petrol → White → Soft Red", fontsize=12)
plt.show()

#%%
reducer = umap.UMAP(n_components=2, random_state=42, min_dist=0.15, n_neighbors=16)

emb2d = reducer.fit_transform(np.concatenate(embeddings))
#%%
laufnummer_tabelle = [p.split('_')[0] for p in patients]
troponin_admission = [df.loc[df['Laufnummer'].astype(str) == x, 'TnT_admission'].values for x in laufnummer_tabelle]
troponin = [df.loc[df['Laufnummer'].astype(str) == x, 'TnT_peak'].values for x in laufnummer_tabelle]
localisation = [df.loc[df['Laufnummer'].astype(str) == x, 'Infarktlokalisation'].values for x in laufnummer_tabelle]
lvef = [df.loc[df['Laufnummer'].astype(str) == x, 'LVEF_BL'].values for x in laufnummer_tabelle]
mvo =  [df.loc[df['Laufnummer'].astype(str) == x, 'MVO_binary'].values for x in laufnummer_tabelle]
imh =  [df.loc[df['Laufnummer'].astype(str) == x, 'IMH_BL'].values for x in laufnummer_tabelle]
infarct_size =  [df.loc[df['Laufnummer'].astype(str) == x, 'Scar_volume_%'].values for x in laufnummer_tabelle]
#%%

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import numpy as np
import matplotlib.colors as mcolors

import matplotlib.colors as mcolors

# Define a discrete version of your existing custom colormap
# Assume custom_cmap has at least 3 distinguishable colors
cmap_colors = [custom_cmap(0.1), custom_cmap(0.6), custom_cmap(0.9)]  # pick spaced colors
discrete_cmap = mcolors.ListedColormap(cmap_colors[:3])  # petrol, red, third color
bounds = [-0.5, 0.5, 1.5, 2.5]
norm = mcolors.BoundaryNorm(bounds, discrete_cmap.N)

# 2D embeddings
x, y = emb2d[:,0], emb2d[:,1]

# clinical variables & titles
features = [
    (combined_labels,   "MVO/IMH",    "categorical"),
    (loc,               "Infarct location",  "binary"),
    (trop_admission,    "TnT admission (ng/L)",     "continuous"),
    (lvef_plot,         "LVEF (% LV)",              "continuous"),
    (infarct_size_plot, "Infarct Size (% LV)",  "continuous"),
    (trop,              "TnT peak (ng/L)",          "continuous"),
]
import matplotlib.colors as mcolors

# Extract the petrol and red from your custom colormap
petrol  = custom_cmap(0.1)   # petrol tone
red     = custom_cmap(0.95)   # strong red
mustard ='tan'          # mustard yellow

# --- Binary colormap (location) ---
binary_cmap   = mcolors.ListedColormap([petrol, red])
binary_bounds = [-0.5, 0.5, 1.5]
binary_norm   = mcolors.BoundaryNorm(binary_bounds, binary_cmap.N)

# --- 3-class categorical colormap (MVO/IMH) ---
cat_cmap   = mcolors.ListedColormap([petrol, red, mustard])
cat_bounds = [-0.5, 0.5, 1.5, 2.5]
cat_norm   = mcolors.BoundaryNorm(cat_bounds, cat_cmap.N)

# --- Plotting ---
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
axes = axes.ravel()

for ax, (vals, title, vtype) in zip(axes, features):
    if vtype == "continuous":
        sc = ax.scatter(x, y, c=vals, cmap=custom_cmap, s=60, alpha=0.9, edgecolor = 'gray',linewidths=0.3)
        cbar = fig.colorbar(sc, ax=ax, shrink=0.95)
        cbar.ax.tick_params(labelsize=20, width=2)

    elif vtype == "binary":
        sc = ax.scatter(x, y, c=vals, cmap=binary_cmap, norm=binary_norm, s=60, alpha=0.9, linewidths=0.3)
        cbar = fig.colorbar(sc, ax=ax, ticks=[0,1], shrink=0.95)
        cbar.ax.set_yticklabels(["Anterior", "Non-anterior"], rotation=90, va="center", fontsize=18)
        cbar.ax.tick_params(width=2)

    elif vtype == "categorical":
        sc = ax.scatter(x, y, c=vals, cmap=cat_cmap, norm=cat_norm, s=60, alpha=0.9, linewidths=0.3)
        cbar = fig.colorbar(sc, ax=ax, ticks=[0,1,2], shrink=0.95)
        cbar.ax.set_yticklabels(["MVO$^-$/IMH$^-$", "MVO$^+$/IMH$^-$", "MVO$^+$/IMH$^+$"], rotation=90, va="center", fontsize=18)
        cbar.ax.tick_params(width=2)

    # formatting each subplot
    ax.set_title(title, fontsize=24)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    for spine in ax.spines.values():
        spine.set_linewidth(2.5)

plt.tight_layout()
plt.savefig('../plots/latent.svg')
plt.show()


# %%
