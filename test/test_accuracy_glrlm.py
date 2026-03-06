"""
Test accuracy of DiffGLRLM features vs alpha1 (smoothness) parameter.
alpha2 is kept at alpha1 / 10 to maintain the ratio used in the notebooks.
Uses a single angle (1, 0) matching the notebook default.
Plots percentage error for each feature vs alpha1 and saves to test/feature accuracy/.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

from diffglrlm import DiffGLRLM
from pyradiomics_api import pyradiomics_glrlm

# ── Setup ────────────────────────────────────────────────────────────────────

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

img = Image.open(os.path.join(os.path.dirname(__file__), '..', 'assets', 'cameraman.png')).convert('L')
img = img.resize((256, 256))
image_array = np.array(img, dtype=np.float32) / 255.0
image_tensor = torch.from_numpy(image_array).to(device).unsqueeze(0).unsqueeze(0)

Ng = 32
Nr = 256
low_bound = 0.0
high_bound = 1.0
offset_r, offset_c = 1, 0

# Feature names in the ORDER that DiffGLRLM outputs them (must match torch.stack in diffglrlm.py)
diff_feature_names = [
    'GrayLevelNonUniformity',            # 0
    'GrayLevelNonUniformityNormalized',  # 1
    'GrayLevelVariance',                 # 2
    'HighGrayLevelRunEmphasis',          # 3
    'LongRunEmphasis',                   # 4
    'LongRunHighGrayLevelEmphasis',      # 5
    'LongRunLowGrayLevelEmphasis',       # 6
    'LowGrayLevelRunEmphasis',           # 7
    'RunEntropy',                        # 8
    'RunLengthNonUniformity',            # 9
    'RunLengthNonUniformityNormalized',  # 10
    'RunPercentage',                     # 11
    'RunVariance',                       # 12
    'ShortRunEmphasis',                  # 13
    'ShortRunHighGrayLevelEmphasis',     # 14
    'ShortRunLowGrayLevelEmphasis',      # 15
]

# ── PyRadiomics reference ─────────────────────────────────────────────────────

_, pyrad_features = pyradiomics_glrlm(
    image_array, low_bound=low_bound, high_bound=high_bound,
    bin_count=Ng, angle=[offset_r, offset_c]
)
pyrad_vals = np.array([pyrad_features[n][0] for n in diff_feature_names])

# ── Helper ────────────────────────────────────────────────────────────────────

def compute_errors(alpha1, alpha2, differentiable):
    model = DiffGLRLM(
        low_bound=low_bound, high_bound=high_bound,
        Ng=Ng, Nr=Nr, alpha1=alpha1, alpha2=alpha2,
        batch_size=1, differentiable=differentiable
    )
    with torch.no_grad():
        _, diff_features = model(image_tensor, offset_r=offset_r, offset_c=offset_c)
    diff_vals = diff_features[0, :, 0].cpu().numpy()
    eps = 1e-8
    return np.abs(diff_vals - pyrad_vals) / (np.abs(pyrad_vals) + eps) * 100.0

# ── Sweep alpha1 values (alpha2 = alpha1 / 10) ───────────────────────────────

alpha1_vals = [5, 10, 20, 50, 100, 200]
pct_errors = np.array([compute_errors(a1, a1 / 10.0, differentiable=True) for a1 in alpha1_vals])
pct_errors_nondiff = compute_errors(100, 10, differentiable=False)

# y-axis ceiling: max error at alpha1=5 (first point, smallest alpha shown)
ylim_max = compute_errors(5, 0.5, differentiable=True).max()

# ── Plot ─────────────────────────────────────────────────────────────────────

x_positions = list(range(len(alpha1_vals) + 1))
x_labels = [str(a) for a in alpha1_vals] + ['non-diff']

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
ax.set_xlabel('Alpha1 (smoothness, alpha2=alpha1/10)', fontsize=13)
ax.set_ylabel('Percentage Error (%)', fontsize=13)
ax.set_title('GLRLM Feature Accuracy vs Alpha1\n(DiffGLRLM differentiable, angle=(1,0), vs PyRadiomics)', fontsize=14)
ax.legend(loc='upper right', fontsize=7, ncol=2)
ax.grid(True, which='both', alpha=0.3)

out_dir = os.path.join(os.path.dirname(__file__), 'feature accuracy')
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, 'glrlm_accuracy.png')
fig.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"Saved: {out_path}")
plt.close(fig)
