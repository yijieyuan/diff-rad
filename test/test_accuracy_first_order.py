"""
Test accuracy of DiffHist first-order features vs alpha (smoothness) parameter.
Plots percentage error for each feature vs alpha and saves to test/feature accuracy/.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

from diffhist import DiffHist
from pyradiomics_api import pyradiomics_firstorder

# ── Setup ────────────────────────────────────────────────────────────────────

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

img = Image.open(os.path.join(os.path.dirname(__file__), '..', 'assets', 'cameraman.png')).convert('L')
img = img.resize((256, 256))
image_array = np.array(img, dtype=np.float32) / 255.0
image_tensor = torch.from_numpy(image_array).to(device).unsqueeze(0).unsqueeze(0)

Ng = 16
low_bound = 0.0
high_bound = 1.0

diff_feature_names = [
    'Energy', 'TotalEnergy', 'Entropy', 'Minimum', 'Percentile10', 'Percentile90',
    'Maximum', 'Mean', 'Median', 'InterquartileRange', 'Range',
    'MeanAbsoluteDeviation', 'RobustMeanAbsoluteDeviation', 'RootMeanSquared',
    'StandardDeviation', 'Skewness', 'Kurtosis', 'Variance', 'Uniformity'
]

# ── PyRadiomics reference ────────────────────────────────────────────────────

_, pyrad_features = pyradiomics_firstorder(
    image_array, low_bound=low_bound, high_bound=high_bound,
    bin_count=Ng, voxel_array_shift=0
)
pyrad_vals = np.array([pyrad_features[n][0] for n in diff_feature_names])

# ── Helper ────────────────────────────────────────────────────────────────────

def compute_errors(alpha, differentiable):
    model = DiffHist(
        image_size=256, low_bound=low_bound, high_bound=high_bound,
        Ng=Ng, alpha=alpha, differentiable=differentiable
    ).to(device)
    with torch.no_grad():
        _, diff_features = model(image_tensor)
    diff_vals = diff_features[0, :, 0].cpu().numpy()
    eps = 1e-8
    return np.abs(diff_vals - pyrad_vals) / (np.abs(pyrad_vals) + eps) * 100.0

# ── Sweep alphas ─────────────────────────────────────────────────────────────

alphas = [5, 10, 20, 50, 100, 200]
pct_errors = np.array([compute_errors(a, differentiable=True) for a in alphas])
pct_errors_nondiff = compute_errors(10, differentiable=False)

# y-axis ceiling: max error at alpha=1 (computed but not plotted)
ylim_max = compute_errors(1, differentiable=True).max()

# ── Plot ─────────────────────────────────────────────────────────────────────

x_positions = list(range(len(alphas) + 1))
x_labels = [str(a) for a in alphas] + ['non-diff']

fig, ax = plt.subplots(figsize=(12, 7))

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
ax.set_title('First-Order Feature Accuracy vs Alpha\n(DiffHist differentiable vs PyRadiomics)', fontsize=14)
ax.legend(loc='upper right', fontsize=7, ncol=2)
ax.grid(True, which='both', alpha=0.3)

out_dir = os.path.join(os.path.dirname(__file__), 'feature accuracy')
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, 'first_order_accuracy.png')
fig.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"Saved: {out_path}")
plt.close(fig)
