"""
Test accuracy of DiffGLCM features vs alpha (smoothness) parameter.
Averages across 4 directions to match PyRadiomics default behaviour.
Plots percentage error for each feature vs alpha and saves to test/feature accuracy/.
MCC is excluded from the plot (DiffGLCM returns 0 for MCC).
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

from diffglcm import DiffGLCM
from pyradiomics_api import pyradiomics_glcm

# ── Setup ────────────────────────────────────────────────────────────────────

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

img = Image.open(os.path.join(os.path.dirname(__file__), '..', 'assets', 'cameraman.png')).convert('L')
img = img.resize((256, 256))
image_array = np.array(img, dtype=np.float32) / 255.0
image_tensor = torch.from_numpy(image_array).to(device).unsqueeze(0).unsqueeze(0)

Ng = 16
low_bound = 0.0
high_bound = 1.0
angles = [(1, 0), (0, 1), (1, 1), (1, -1)]

# Feature names in the ORDER that DiffGLCM outputs them (must match torch.stack in diffglcm.py)
diff_feature_names = [
    'Autocorrelation',       # 0
    'ClusterProminence',     # 1
    'ClusterShade',          # 2
    'ClusterTendency',       # 3
    'Contrast',              # 4
    'Correlation',           # 5
    'DifferenceAverage',     # 6
    'DifferenceEntropy',     # 7
    'DifferenceVariance',    # 8
    'Id',                    # 9
    'Idm',                   # 10
    'Idmn',                  # 11
    'Idn',                   # 12
    'Imc1',                  # 13
    'Imc2',                  # 14
    'InverseVariance',       # 15
    'JointAverage',          # 16
    'JointEnergy',           # 17
    'JointEntropy',          # 18
    'MCC',                   # 19  — excluded from plot
    'MaximumProbability',    # 20
    'SumAverage',            # 21
    'SumEntropy',            # 22
    'SumSquares',            # 23
]
EXCLUDE = {'MCC'}

# ── PyRadiomics reference (mean over all angles) ─────────────────────────────

_, pyrad_features = pyradiomics_glcm(
    image_array, low_bound=low_bound, high_bound=high_bound,
    bin_count=Ng, symmetricalGLCM=True, angle=None, distance=1
)
pyrad_vals = np.array([pyrad_features[n][0] for n in diff_feature_names])

# ── Helper ────────────────────────────────────────────────────────────────────

def compute_errors(alpha, differentiable):
    model = DiffGLCM(
        image_size=256, low_bound=low_bound, high_bound=high_bound,
        Ng=Ng, alpha=alpha, differentiable=differentiable
    ).to(device)
    with torch.no_grad():
        angle_features = []
        for offset_r, offset_c in angles:
            _, feats = model(image_tensor, offset_r=offset_r, offset_c=offset_c)
            angle_features.append(feats)
        diff_features = torch.stack(angle_features).mean(dim=0)
    diff_vals = diff_features[0, :, 0].cpu().numpy()
    eps = 1e-8
    return np.abs(diff_vals - pyrad_vals) / (np.abs(pyrad_vals) + eps) * 100.0

# ── Sweep alphas ─────────────────────────────────────────────────────────────

alphas = [5, 10, 20, 50, 100, 200]
pct_errors = np.array([compute_errors(a, differentiable=True) for a in alphas])
pct_errors_nondiff = compute_errors(10, differentiable=False)

# y-axis ceiling: max error at alpha=1, excluding MCC
errors_at_1 = compute_errors(1, differentiable=True)
ylim_max = max(v for i, v in enumerate(errors_at_1) if diff_feature_names[i] not in EXCLUDE)

# ── Plot ─────────────────────────────────────────────────────────────────────

x_positions = list(range(len(alphas) + 1))
x_labels = [str(a) for a in alphas] + ['non-diff']

fig, ax = plt.subplots(figsize=(13, 7))

cmap = plt.get_cmap('tab20')
plotted = [n for n in diff_feature_names if n not in EXCLUDE]
n = len(plotted)
color_idx = 0
for i, name in enumerate(diff_feature_names):
    if name in EXCLUDE:
        continue
    color = cmap(color_idx / n)
    color_idx += 1
    ax.plot(x_positions[:-1], pct_errors[:, i], marker='o', label=name, color=color)
    ax.plot(x_positions[-1], pct_errors_nondiff[i], marker='*', markersize=10, color=color)

_plot_idx = [i for i, name in enumerate(diff_feature_names) if name not in EXCLUDE]
_all_vals = np.concatenate([pct_errors[:, _plot_idx].flatten(), pct_errors_nondiff[_plot_idx]])
ax.set_ylim(0, min(150, _all_vals.max() * 1.05))
ax.set_xticks(x_positions)
ax.set_xticklabels(x_labels, fontsize=9)
ax.set_xlabel('Alpha (smoothness)', fontsize=13)
ax.set_ylabel('Percentage Error (%)', fontsize=13)
ax.set_title('GLCM Feature Accuracy vs Alpha\n(DiffGLCM differentiable, averaged over 4 angles, vs PyRadiomics)', fontsize=14)
ax.legend(loc='upper right', fontsize=7, ncol=2)
ax.grid(True, which='both', alpha=0.3)

out_dir = os.path.join(os.path.dirname(__file__), 'feature accuracy')
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, 'glcm_accuracy.png')
fig.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"Saved: {out_path}")
plt.close(fig)
