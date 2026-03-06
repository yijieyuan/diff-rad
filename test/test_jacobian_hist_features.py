"""
test_jacobian_hist_features.py

Compare per-pixel PyTorch autograd gradients vs central-difference numerical gradients
for the 19 first-order histogram features from DiffHist.

Image  : cameraman.png resized to 64×64, normalised to [0, 1]
Bins   : Ng = 16, δ = 1/16 (one bin width)
Scheme : central difference for interior bins;
         forward-only  for pixels whose gray level is bin 1;
         backward-only for pixels whose gray level is bin 16.
Layout : ≤ 3 features per row, each feature: [Autograd | Numerical] side by side
Output : test/vs_numerical/hist_feature.png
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
from diffhist import DiffHist

# ── Config ─────────────────────────────────────────────────────────────────────
IMG_SIZE         = 64
Ng               = 16
ALPHA            = 10
DELTA            = 1.0 / Ng          # bin width  (= 0.0625)
CHUNK            = 256               # mini-batch size for numerical passes
FEATURES_PER_ROW = 2

FEATURE_NAMES = [
    'Energy',    'Total Energy', 'Entropy',
    'Minimum',   '10th Pct.',   '90th Pct.',
    'Maximum',   'Mean',        'Median',
    'IQR',       'Range',       'MAD',
    'RMAD',      'RMS',         'Std Dev',
    'Skewness',  'Kurtosis',    'Variance',
    'Uniformity',
]
N_FEAT = len(FEATURE_NAMES)

IMG_PATH = os.path.join(os.path.dirname(__file__), '..', 'assets', 'cameraman.png')
OUT_PATH = os.path.join(os.path.dirname(__file__), 'vs_numerical', 'hist_feature.png')

# ── Setup ──────────────────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}\n")

module = DiffHist(
    image_size=IMG_SIZE, low_bound=0, high_bound=1,
    Ng=Ng, alpha=ALPHA, differentiable=True
).to(device)

img_pil = Image.open(IMG_PATH).convert('L').resize((IMG_SIZE, IMG_SIZE))
img_np  = np.array(img_pil, dtype=np.float32) / 255.0       # [H, W]  in [0, 1]
img_dev = (torch.from_numpy(img_np)
           .to(device).unsqueeze(0).unsqueeze(0))            # [1, 1, H, W]  on device
img_cpu = torch.from_numpy(img_np).unsqueeze(0).unsqueeze(0) # [1, 1, H, W]  on CPU

H, W     = IMG_SIZE, IMG_SIZE
n_pixels = H * W

# ── 1. PyTorch autograd gradients ─────────────────────────────────────────────
print("Step 1/2 — PyTorch autograd gradients")
autograd_grads = np.zeros((N_FEAT, H, W), dtype=np.float32)

for f_idx in range(N_FEAT):
    x = img_dev.clone().requires_grad_(True)
    _, feats = module(x)
    feats[0, f_idx, 0].backward()
    if x.grad is not None:
        autograd_grads[f_idx] = x.grad[0, 0].detach().cpu().numpy()
    print(f"  [{f_idx+1:2d}/{N_FEAT}]  {FEATURE_NAMES[f_idx]}")

# ── 2. Numerical (finite-difference) gradients ────────────────────────────────
print("\nStep 2/2 — Numerical (finite-difference) gradients")

# Base features for one-sided differences at boundaries
with torch.no_grad():
    _, base_feats = module(img_dev)
base_np = base_feats[0, :, 0].cpu().numpy()   # [N_FEAT]

# Build perturbed image tensors — vectorised, kept on CPU to save GPU memory
pix_idx  = torch.arange(n_pixels)
rows_idx = pix_idx // W
cols_idx = pix_idx % W
orig_v   = img_cpu[0, 0, rows_idx, cols_idx]  # [n_pixels]

imgs_plus  = img_cpu.expand(n_pixels, -1, -1, -1).clone()   # [n_pixels, 1, H, W]
imgs_minus = img_cpu.expand(n_pixels, -1, -1, -1).clone()

imgs_plus [pix_idx, 0, rows_idx, cols_idx] = (orig_v + DELTA).clamp(0.0, 1.0)
imgs_minus[pix_idx, 0, rows_idx, cols_idx] = (orig_v - DELTA).clamp(0.0, 1.0)

feats_plus  = np.zeros((n_pixels, N_FEAT), dtype=np.float32)
feats_minus = np.zeros((n_pixels, N_FEAT), dtype=np.float32)

for start in range(0, n_pixels, CHUNK):
    end = min(start + CHUNK, n_pixels)
    with torch.no_grad():
        _, fp = module(imgs_plus [start:end].to(device))
        _, fm = module(imgs_minus[start:end].to(device))
    feats_plus [start:end] = fp[:, :, 0].cpu().numpy()
    feats_minus[start:end] = fm[:, :, 0].cpu().numpy()
    print(f"  pixels {start:4d} – {end:4d} / {n_pixels}")

# Assign finite-difference scheme per pixel
gray_lv  = np.clip(np.floor(img_np.flatten() * Ng).astype(int) + 1, 1, Ng)

num_flat = (feats_plus - feats_minus) / (2.0 * DELTA)             # central (default)

mask_lo = gray_lv <= 1                                             # bin 1: forward only
num_flat[mask_lo] = (feats_plus[mask_lo] - base_np[None]) / DELTA

mask_hi = gray_lv >= Ng                                            # bin Ng: backward only
num_flat[mask_hi] = (base_np[None] - feats_minus[mask_hi]) / DELTA

numerical_grads = num_flat.T.reshape(N_FEAT, H, W)                # [N_FEAT, H, W]

# ── 3. Visualise ───────────────────────────────────────────────────────────────
print("\nRendering figure ...")

n_rows = (N_FEAT + FEATURES_PER_ROW - 1) // FEATURES_PER_ROW
n_cols = FEATURES_PER_ROW * 2    # autograd + numerical per feature

# Panel size: 3.5" wide × 3.8" tall each
panel_w = 3.5
panel_h = 3.8
fig_w   = n_cols * panel_w + 0.5
fig_h   = n_rows * panel_h + 1.4

fig, axes = plt.subplots(
    n_rows, n_cols,
    figsize=(fig_w, fig_h),
    constrained_layout=True
)
axes = np.atleast_2d(axes)

fig.suptitle(
    'PyTorch Autograd vs Numerical Gradients — First-Order Histogram Features\n'
    f'Cameraman {IMG_SIZE}x{IMG_SIZE}  |  Ng = {Ng}  |  delta = 1/Ng = {DELTA:.4f}',
    fontsize=15, fontweight='bold'
)

CMAP = 'RdBu_r'

for feat_idx in range(N_FEAT):
    row = feat_idx // FEATURES_PER_ROW
    cp  = feat_idx  % FEATURES_PER_ROW

    ax_a = axes[row, cp * 2]
    ax_n = axes[row, cp * 2 + 1]

    ag   = autograd_grads[feat_idx]
    ng   = numerical_grads[feat_idx]
    vmax = max(float(np.abs(ag).max()), float(np.abs(ng).max()), 1e-10)

    kw = dict(cmap=CMAP, vmin=-vmax, vmax=vmax, interpolation='nearest')

    ax_a.imshow(ag, **kw)
    im = ax_n.imshow(ng, **kw)

    fname = FEATURE_NAMES[feat_idx]
    ax_a.set_title(f'{fname}\nPyTorch Autograd', fontsize=12, fontweight='bold', pad=5)
    ax_n.set_title(f'{fname}\nNumerical',        fontsize=12, fontweight='bold', pad=5)
    ax_a.axis('off')
    ax_n.axis('off')

    # Colorbar to the right of the numerical panel
    cbar = fig.colorbar(im, ax=ax_n, fraction=0.05, pad=0.03, aspect=20)
    cbar.ax.tick_params(labelsize=9)

# Hide leftover axes in the last partially-filled row
for feat_idx in range(N_FEAT, n_rows * FEATURES_PER_ROW):
    row = feat_idx // FEATURES_PER_ROW
    cp  = feat_idx  % FEATURES_PER_ROW
    axes[row, cp * 2    ].set_visible(False)
    axes[row, cp * 2 + 1].set_visible(False)

plt.savefig(OUT_PATH, dpi=120, bbox_inches='tight')
print(f"Saved -> {OUT_PATH}")
plt.show()
