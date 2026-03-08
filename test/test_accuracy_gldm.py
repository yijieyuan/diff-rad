"""
Test accuracy of DiffGLDM features vs alpha (smoothness) parameter.
Uses gldm_a=0 (strict dependency) to match PyRadiomics default.
Plots percentage error for each feature vs alpha and saves to test/feature accuracy/.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

from diffgldm import DiffGLDM
from pyradiomics_api import pyradiomics_gldm

# ── Setup ────────────────────────────────────────────────────────────────────

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

img = Image.open(os.path.join(os.path.dirname(__file__), '..', 'assets', 'cameraman.png')).convert('L')
img = img.resize((256, 256))
image_array = np.array(img, dtype=np.float32) / 255.0
image_tensor = torch.from_numpy(image_array).to(device).unsqueeze(0).unsqueeze(0)

Ng = 16
DISTANCE = 1
Nd = (2 * DISTANCE + 1) ** 2   # derived: number of dependency bins
low_bound = 0.0
high_bound = 1.0
gldm_a = 0

# Feature names in the ORDER that DiffGLDM outputs them (must match torch.stack in diffgldm.py)
diff_feature_names = [
    'SmallDependenceEmphasis',               # 0
    'LargeDependenceEmphasis',               # 1
    'GrayLevelNonUniformity',                # 2
    'DependenceNonUniformity',               # 3
    'DependenceNonUniformityNormalized',     # 4
    'GrayLevelVariance',                     # 5
    'DependenceVariance',                    # 6
    'DependenceEntropy',                     # 7
    'LowGrayLevelEmphasis',                  # 8
    'HighGrayLevelEmphasis',                 # 9
    'SmallDependenceLowGrayLevelEmphasis',   # 10
    'SmallDependenceHighGrayLevelEmphasis',  # 11
    'LargeDependenceLowGrayLevelEmphasis',   # 12
    'LargeDependenceHighGrayLevelEmphasis',  # 13
]

# ── PyRadiomics reference ─────────────────────────────────────────────────────

_, pyrad_features = pyradiomics_gldm(
    image_array, low_bound=low_bound, high_bound=high_bound,
    bin_count=Ng, gldm_a=gldm_a
)
pyrad_vals = np.array([pyrad_features[n][0] for n in diff_feature_names])

# ── Helper ────────────────────────────────────────────────────────────────────

def compute_errors(alpha1, differentiable):
    model = DiffGLDM(
        low_bound=low_bound, high_bound=high_bound,
        Ng=Ng, distance=DISTANCE, alpha_threshold=gldm_a,
        alpha1=alpha1, alpha2=alpha1, alpha3=alpha1,
        precompute=True, differentiable=differentiable
    ).to(device)
    with torch.no_grad():
        _, diff_features = model(image_tensor)
    diff_vals = diff_features[0, :].cpu().numpy()
    eps = 1e-8
    return np.abs(diff_vals - pyrad_vals) / (np.abs(pyrad_vals) + eps) * 100.0

# ── Sweep alphas ─────────────────────────────────────────────────────────────

alphas = [5, 10, 20, 50, 100, 200]
pct_errors = np.array([compute_errors(a, differentiable=True) for a in alphas])
pct_errors_nondiff = compute_errors(10, differentiable=False)

ylim_max = compute_errors(1, differentiable=True).max()

# ── Plot ─────────────────────────────────────────────────────────────────────

x_positions = list(range(len(alphas) + 1))
x_labels = [str(a) for a in alphas] + ['non-diff']

fig, ax = plt.subplots(figsize=(13, 7))

cmap = plt.get_cmap('tab20')
n = len(diff_feature_names)
for i, name in enumerate(diff_feature_names):
    color = cmap(i / n)
    ax.plot(x_positions[:-1], pct_errors[:, i], marker='o', label=name, color=color)
    ax.plot(x_positions[-1], pct_errors_nondiff[i], marker='*', markersize=10, color=color)

_all_vals = np.concatenate([pct_errors.flatten(), pct_errors_nondiff])
ax.set_ylim(0, min(150, _all_vals.max() * 1.05))
ax.set_xticks(x_positions)
ax.set_xticklabels(x_labels, fontsize=9)
ax.set_xlabel('Alpha (smoothness)', fontsize=13)
ax.set_ylabel('Percentage Error (%)', fontsize=13)
ax.set_title('GLDM Feature Accuracy vs Alpha\n(DiffGLDM differentiable vs PyRadiomics)', fontsize=14)
ax.legend(loc='upper right', fontsize=7, ncol=2)
ax.grid(True, which='both', alpha=0.3)

out_dir = os.path.join(os.path.dirname(__file__), 'feature accuracy')
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, 'gldm_accuracy.png')
fig.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"Saved: {out_path}")
plt.close(fig)
