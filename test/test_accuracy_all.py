"""
Combined approximation accuracy: 1x5 subplots showing percentage error vs alpha
for all five DiffRad feature families vs PyRadiomics reference.
Saves to test/feature accuracy/all_accuracy.png.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

from diffhist import DiffHist
from diffglcm import DiffGLCM
from diffglrlm import DiffGLRLM
from diffgldm import DiffGLDM
from diffngtdm import DiffNGTDM
from pyradiomics_api import (
    pyradiomics_firstorder, pyradiomics_glcm,
    pyradiomics_glrlm, pyradiomics_gldm, pyradiomics_ngtdm
)

# ── Shared setup ──────────────────────────────────────────────────────────────

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

img = Image.open(os.path.join(os.path.dirname(__file__), '..', 'assets', 'cameraman.png')).convert('L')
img = img.resize((256, 256))
image_array = np.array(img, dtype=np.float32) / 255.0
image_tensor = torch.from_numpy(image_array).to(device).unsqueeze(0).unsqueeze(0)

low_bound, high_bound = 0.0, 1.0
Ng = 16
alphas = [5, 10, 20, 50, 100, 200]
eps = 1e-8

# ── First-Order ───────────────────────────────────────────────────────────────

fo_names = [
    'Energy', 'TotalEnergy', 'Entropy', 'Minimum', 'Percentile10', 'Percentile90',
    'Maximum', 'Mean', 'Median', 'InterquartileRange', 'Range',
    'MeanAbsoluteDeviation', 'RobustMeanAbsoluteDeviation', 'RootMeanSquared',
    'StandardDeviation', 'Skewness', 'Kurtosis', 'Variance', 'Uniformity'
]
_, pyrad_fo = pyradiomics_firstorder(
    image_array, low_bound=low_bound, high_bound=high_bound,
    bin_count=Ng, voxel_array_shift=0
)
pyrad_fo_vals = np.array([pyrad_fo[n][0] for n in fo_names])

def compute_fo(alpha, differentiable):
    model = DiffHist(
        image_size=256, low_bound=low_bound, high_bound=high_bound,
        Ng=Ng, alpha=alpha, differentiable=differentiable
    ).to(device)
    with torch.no_grad():
        _, feats = model(image_tensor)
    return np.abs(feats[0, :, 0].cpu().numpy() - pyrad_fo_vals) / (np.abs(pyrad_fo_vals) + eps) * 100.0

fo_errors = np.array([compute_fo(a, True) for a in alphas])
fo_nondiff = compute_fo(10, False)

# ── GLCM ──────────────────────────────────────────────────────────────────────

glcm_names = [
    'Autocorrelation', 'ClusterProminence', 'ClusterShade', 'ClusterTendency',
    'Contrast', 'Correlation', 'DifferenceAverage', 'DifferenceEntropy',
    'DifferenceVariance', 'Id', 'Idm', 'Idmn', 'Idn', 'Imc1', 'Imc2',
    'InverseVariance', 'JointAverage', 'JointEnergy', 'JointEntropy',
    'MCC', 'MaximumProbability', 'SumAverage', 'SumEntropy', 'SumSquares',
]
GLCM_EXCLUDE = {'MCC'}
angles_glcm = [(1, 0), (0, 1), (1, 1), (1, -1)]
_, pyrad_glcm = pyradiomics_glcm(
    image_array, low_bound=low_bound, high_bound=high_bound,
    bin_count=Ng, symmetricalGLCM=True, angle=None, distance=1
)
pyrad_glcm_vals = np.array([pyrad_glcm[n][0] for n in glcm_names])

def compute_glcm(alpha, differentiable):
    model = DiffGLCM(
        image_size=256, low_bound=low_bound, high_bound=high_bound,
        Ng=Ng, alpha=alpha, differentiable=differentiable
    ).to(device)
    with torch.no_grad():
        angle_feats = [model(image_tensor, offset_r=r, offset_c=c)[1] for r, c in angles_glcm]
        feats = torch.stack(angle_feats).mean(dim=0)
    return np.abs(feats[0, :, 0].cpu().numpy() - pyrad_glcm_vals) / (np.abs(pyrad_glcm_vals) + eps) * 100.0

glcm_errors = np.array([compute_glcm(a, True) for a in alphas])
glcm_nondiff = compute_glcm(10, False)

# ── GLRLM ─────────────────────────────────────────────────────────────────────

glrlm_names = [
    'GrayLevelNonUniformity', 'GrayLevelNonUniformityNormalized', 'GrayLevelVariance',
    'HighGrayLevelRunEmphasis', 'LongRunEmphasis', 'LongRunHighGrayLevelEmphasis',
    'LongRunLowGrayLevelEmphasis', 'LowGrayLevelRunEmphasis', 'RunEntropy',
    'RunLengthNonUniformity', 'RunLengthNonUniformityNormalized', 'RunPercentage',
    'RunVariance', 'ShortRunEmphasis', 'ShortRunHighGrayLevelEmphasis',
    'ShortRunLowGrayLevelEmphasis',
]
Ng_rl, Nr = 16, 256
_, pyrad_glrlm = pyradiomics_glrlm(
    image_array, low_bound=low_bound, high_bound=high_bound,
    bin_count=Ng_rl, angle=[1, 0]
)
pyrad_glrlm_vals = np.array([pyrad_glrlm[n][0] for n in glrlm_names])

def compute_glrlm(alpha, differentiable):
    model = DiffGLRLM(
        low_bound=low_bound, high_bound=high_bound,
        Ng=Ng_rl, Nr=Nr, alpha1=alpha, alpha2=alpha,
        batch_size=1, differentiable=differentiable
    )
    with torch.no_grad():
        _, feats = model(image_tensor, offset_r=1, offset_c=0)
    return np.abs(feats[0, :, 0].cpu().numpy() - pyrad_glrlm_vals) / (np.abs(pyrad_glrlm_vals) + eps) * 100.0

glrlm_errors = np.array([compute_glrlm(a, True) for a in alphas])
glrlm_nondiff = compute_glrlm(10, False)

# ── GLDM ──────────────────────────────────────────────────────────────────────

gldm_names = [
    'SmallDependenceEmphasis', 'LargeDependenceEmphasis', 'GrayLevelNonUniformity',
    'DependenceNonUniformity', 'DependenceNonUniformityNormalized', 'GrayLevelVariance',
    'DependenceVariance', 'DependenceEntropy', 'LowGrayLevelEmphasis', 'HighGrayLevelEmphasis',
    'SmallDependenceLowGrayLevelEmphasis', 'SmallDependenceHighGrayLevelEmphasis',
    'LargeDependenceLowGrayLevelEmphasis', 'LargeDependenceHighGrayLevelEmphasis',
]
_, pyrad_gldm = pyradiomics_gldm(
    image_array, low_bound=low_bound, high_bound=high_bound,
    bin_count=Ng, gldm_a=0
)
pyrad_gldm_vals = np.array([pyrad_gldm[n][0] for n in gldm_names])

def compute_gldm(alpha, differentiable):
    model = DiffGLDM(
        low_bound=low_bound, high_bound=high_bound, Ng=Ng, distance=1,
        alpha_threshold=0, alpha1=alpha, alpha2=alpha, alpha3=alpha,
        precompute=True, differentiable=differentiable
    ).to(device)
    with torch.no_grad():
        _, feats = model(image_tensor)
    return np.abs(feats[0, :].cpu().numpy() - pyrad_gldm_vals) / (np.abs(pyrad_gldm_vals) + eps) * 100.0

gldm_errors = np.array([compute_gldm(a, True) for a in alphas])
gldm_nondiff = compute_gldm(10, False)

# ── NGTDM ─────────────────────────────────────────────────────────────────────

ngtdm_names = ['Coarseness', 'Contrast', 'Busyness', 'Complexity', 'Strength']
_, pyrad_ngtdm = pyradiomics_ngtdm(
    image_array, low_bound=low_bound, high_bound=high_bound, bin_count=Ng
)
pyrad_ngtdm_vals = np.array([pyrad_ngtdm[n][0] for n in ngtdm_names])

def compute_ngtdm(alpha, differentiable):
    model = DiffNGTDM(
        low_bound=low_bound, high_bound=high_bound,
        Ng=Ng, window_size=3, alpha=alpha, differentiable=differentiable
    ).to(device)
    with torch.no_grad():
        _, _, feats = model(image_tensor)
    return np.abs(feats[0, :].cpu().numpy() - pyrad_ngtdm_vals) / (np.abs(pyrad_ngtdm_vals) + eps) * 100.0

ngtdm_errors = np.array([compute_ngtdm(a, True) for a in alphas])
ngtdm_nondiff = compute_ngtdm(10, False)

# ── 1x5 box plots ─────────────────────────────────────────────────────────────

families = [
    ('First-Order',  fo_names,    fo_errors,    fo_nondiff,    None        ),
    ('GLCM',         glcm_names,  glcm_errors,  glcm_nondiff,  GLCM_EXCLUDE),
    ('GLRLM',        glrlm_names, glrlm_errors, glrlm_nondiff, None        ),
    ('GLDM',         gldm_names,  gldm_errors,  gldm_nondiff,  None        ),
    ('NGTDM',        ngtdm_names, ngtdm_errors, ngtdm_nondiff, None        ),
]

x_labels = [str(a) for a in alphas] + ['non-diff']

import matplotlib.font_manager as _fm
_font_dir = os.path.join(os.path.dirname(__file__), '..', 'assets', 'fonts', 'Outfit', 'static')
for _f in os.listdir(_font_dir):
    if _f.endswith('.ttf'):
        _fm.fontManager.addfont(os.path.join(_font_dir, _f))

plt.rcParams.update({
    'font.family': 'Outfit',
    'font.size': 11,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
})

import matplotlib.patheffects as pe

COLOR_DIFF    = '#4C9BE8'
COLOR_NONDIFF = '#F28C5E'
RNG = np.random.default_rng(0)

OUTLINE = [pe.withStroke(linewidth=3, foreground='white')]

fig, axes = plt.subplots(1, 5, figsize=(18, 4), sharey=False)

for col_idx, (ax, (title, names, errors, nondiff, exclude)) in enumerate(zip(axes, families)):
    plot_idx = [i for i, n in enumerate(names) if exclude is None or n not in exclude]

    data_cols = [errors[k, plot_idx] for k in range(len(alphas))] + [nondiff[plot_idx]]
    n_cols = len(data_cols)
    positions = list(range(1, n_cols + 1))

    stats = []
    for k, col in enumerate(data_cols):
        stats.append({
            'med':    float(np.median(col)),
            'q1':     float(np.percentile(col, 10)),
            'q3':     float(np.percentile(col, 90)),
            'whislo': float(np.min(col)),
            'whishi': float(np.max(col)),
            'fliers': [],
        })

    bp = ax.bxp(
        stats,
        positions=positions,
        patch_artist=True,
        widths=0.55,
        showfliers=False,
        medianprops=dict(color='#222222', linewidth=0.8, linestyle=(0, (3, 2))),
        whiskerprops=dict(linewidth=0.8, color='#444444'),
        capprops=dict(linewidth=0.8, color='#444444'),
        boxprops=dict(linewidth=0.8),
    )

    for k, patch in enumerate(bp['boxes']):
        patch.set_facecolor(COLOR_DIFF if k < len(alphas) else COLOR_NONDIFF)
        patch.set_alpha(0.85)

    ax.set_xticks(positions)
    ax.set_xticklabels(x_labels, fontsize=11, rotation=45, ha='right')
    ax.tick_params(axis='y', labelsize=11)
    ax.set_xlabel('$\\alpha$', fontsize=13)
    ax.set_xlim(0.3, n_cols + 0.7)
    ax.set_ylim(bottom=0)

    t = ax.set_title(title, fontsize=14, fontweight='bold', pad=5)
    t.set_path_effects(OUTLINE)

    if col_idx == 0:
        ax.set_ylabel('Percentage Error (%)', fontsize=12)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linewidth=0.5, alpha=0.35, linestyle='-')
    ax.set_axisbelow(True)

plt.tight_layout(w_pad=1.0)

out_dir = os.path.join(os.path.dirname(__file__), 'feature accuracy')
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, 'all_accuracy.png')
fig.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"Saved: {out_path}")
plt.close(fig)
