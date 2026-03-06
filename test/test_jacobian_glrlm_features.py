"""
test_jacobian_glrlm_features.py

Compare per-pixel PyTorch autograd gradients vs central-difference numerical gradients
for the 16 GLRLM texture features from DiffGLRLM (horizontal offset (0,1)).

DiffGLRLM requires the batch_size to be fixed at init time, so two module instances
are used: one with batch_size=1 for autograd, one with batch_size=CHUNK for numerical.
The image is 64x64, so Nr=64 (max run length = image width).

Image  : cameraman.png resized to 64x64, normalised to [0, 1]
Bins   : Ng = 16, delta = 1/16 (one bin width)
Scheme : central difference; forward/backward at bin-1/bin-16 boundaries
Layout : <= 2 features per row, each: [PyTorch Autograd | Numerical] side by side
Output : test/vs_numerical/glrlm_feature.png
"""

import os
import sys
import torch
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from diffglrlm import DiffGLRLM

# ── Config ─────────────────────────────────────────────────────────────────────
IMG_SIZE         = 32
Ng               = 8
Nr               = IMG_SIZE     # max run length must equal image size
ALPHA1           = 20
ALPHA2           = 10
DELTA            = 1.0 / Ng
CHUNK            = 256          # must divide n_pixels = 32*32 = 1024 exactly
FEATURES_PER_ROW = 2
OFFSET_R, OFFSET_C = 0, 1      # horizontal

FEATURE_NAMES = [
    'GLN',     'GLNN',    'GLV',
    'HGLRE',   'LRE',     'LRHGLE',
    'LRLGLE',  'LGLRE',   'RunEntropy',
    'RLN',     'RLNN',    'RunPct',
    'RunVar',  'SRE',     'SRHGLE',
    'SRLGLE',
]
N_FEAT = len(FEATURE_NAMES)   # 16

IMG_PATH = os.path.join(os.path.dirname(__file__), '..', 'assets', 'cameraman.png')
OUT_PATH = os.path.join(os.path.dirname(__file__), 'vs_numerical', 'glrlm_feature.png')

# ── Setup ──────────────────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}\n")

# Two separate modules: autograd needs batch_size=1, numerical needs batch_size=CHUNK
module_auto = DiffGLRLM(
    low_bound=0, high_bound=1, Ng=Ng, Nr=Nr,
    alpha1=ALPHA1, alpha2=ALPHA2, batch_size=1, differentiable=True
).to(device)

module_num = DiffGLRLM(
    low_bound=0, high_bound=1, Ng=Ng, Nr=Nr,
    alpha1=ALPHA1, alpha2=ALPHA2, batch_size=CHUNK, differentiable=True
).to(device)

img_pil = Image.open(IMG_PATH).convert('L').resize((IMG_SIZE, IMG_SIZE))
img_np  = np.array(img_pil, dtype=np.float32) / 255.0
img_dev = torch.from_numpy(img_np).to(device).unsqueeze(0).unsqueeze(0)
img_cpu = torch.from_numpy(img_np).unsqueeze(0).unsqueeze(0)

H, W     = IMG_SIZE, IMG_SIZE
n_pixels = H * W   # 4096 = 16 * CHUNK, divides evenly

# ── 1. Autograd gradients ──────────────────────────────────────────────────────
print("Step 1/2 — PyTorch autograd gradients")
autograd_grads = np.zeros((N_FEAT, H, W), dtype=np.float32)

for f_idx in range(N_FEAT):
    x = img_dev.clone().requires_grad_(True)
    _, feats = module_auto(x, OFFSET_R, OFFSET_C)   # feats: [1, 16, 1]
    feats[0, f_idx, 0].backward()
    if x.grad is not None:
        autograd_grads[f_idx] = x.grad[0, 0].detach().cpu().numpy()
    print(f"  [{f_idx+1:2d}/{N_FEAT}]  {FEATURE_NAMES[f_idx]}")

# ── 2. Numerical gradients ─────────────────────────────────────────────────────
print("\nStep 2/2 — Numerical gradients")

with torch.no_grad():
    _, base_feats = module_auto(img_dev, OFFSET_R, OFFSET_C)
base_np = base_feats[0, :, 0].cpu().numpy()   # [N_FEAT]

pix_idx  = torch.arange(n_pixels)
rows_idx = pix_idx // W
cols_idx = pix_idx % W
orig_v   = img_cpu[0, 0, rows_idx, cols_idx]

imgs_plus  = img_cpu.expand(n_pixels, -1, -1, -1).clone()
imgs_minus = img_cpu.expand(n_pixels, -1, -1, -1).clone()
imgs_plus [pix_idx, 0, rows_idx, cols_idx] = (orig_v + DELTA).clamp(0.0, 1.0)
imgs_minus[pix_idx, 0, rows_idx, cols_idx] = (orig_v - DELTA).clamp(0.0, 1.0)

feats_plus  = np.zeros((n_pixels, N_FEAT), dtype=np.float32)
feats_minus = np.zeros((n_pixels, N_FEAT), dtype=np.float32)

for start in range(0, n_pixels, CHUNK):
    end = min(start + CHUNK, n_pixels)
    with torch.no_grad():
        _, fp = module_num(imgs_plus [start:end].to(device), OFFSET_R, OFFSET_C)
        _, fm = module_num(imgs_minus[start:end].to(device), OFFSET_R, OFFSET_C)
    feats_plus [start:end] = fp[:, :, 0].cpu().numpy()
    feats_minus[start:end] = fm[:, :, 0].cpu().numpy()
    print(f"  pixels {start:4d} - {end:4d} / {n_pixels}")

gray_lv  = np.clip(np.floor(img_np.flatten() * Ng).astype(int) + 1, 1, Ng)
num_flat = (feats_plus - feats_minus) / (2.0 * DELTA)

mask_lo = gray_lv <= 1
num_flat[mask_lo] = (feats_plus[mask_lo] - base_np[None]) / DELTA
mask_hi = gray_lv >= Ng
num_flat[mask_hi] = (base_np[None] - feats_minus[mask_hi]) / DELTA

numerical_grads = num_flat.T.reshape(N_FEAT, H, W)

# ── 3. Visualise ───────────────────────────────────────────────────────────────
print("\nRendering figure ...")

n_rows = (N_FEAT + FEATURES_PER_ROW - 1) // FEATURES_PER_ROW
n_cols = FEATURES_PER_ROW * 2

fig_w = n_cols * 3.5 + 0.5
fig_h = n_rows * 3.0 + 1.4

fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), constrained_layout=True)
axes = np.atleast_2d(axes)

fig.suptitle(
    'PyTorch Autograd vs Numerical Gradients — GLRLM Features  (offset 0,1)\n'
    f'Cameraman {IMG_SIZE}x{IMG_SIZE}  |  Ng = {Ng}  |  Nr = {Nr}  |  delta = 1/Ng = {DELTA:.4f}',
    fontsize=14, fontweight='bold'
)

CMAP = 'RdBu_r'
for feat_idx in range(N_FEAT):
    row, cp = feat_idx // FEATURES_PER_ROW, feat_idx % FEATURES_PER_ROW
    ax_a, ax_n = axes[row, cp * 2], axes[row, cp * 2 + 1]
    ag, ng = autograd_grads[feat_idx], numerical_grads[feat_idx]
    vmax = max(float(np.abs(ag).max()), float(np.abs(ng).max()), 1e-10)
    kw = dict(cmap=CMAP, vmin=-vmax, vmax=vmax, interpolation='nearest')
    ax_a.imshow(ag, **kw)
    im = ax_n.imshow(ng, **kw)
    fname = FEATURE_NAMES[feat_idx]
    ax_a.set_title(f'{fname}\nPyTorch Autograd', fontsize=11, fontweight='bold', pad=4)
    ax_n.set_title(f'{fname}\nNumerical',        fontsize=11, fontweight='bold', pad=4)
    ax_a.axis('off'); ax_n.axis('off')
    cbar = fig.colorbar(im, ax=ax_n, fraction=0.05, pad=0.03, aspect=20)
    cbar.ax.tick_params(labelsize=8)

for feat_idx in range(N_FEAT, n_rows * FEATURES_PER_ROW):
    row, cp = feat_idx // FEATURES_PER_ROW, feat_idx % FEATURES_PER_ROW
    axes[row, cp * 2].set_visible(False)
    axes[row, cp * 2 + 1].set_visible(False)

plt.savefig(OUT_PATH, dpi=120, bbox_inches='tight')
print(f"Saved -> {OUT_PATH}")
plt.show()
