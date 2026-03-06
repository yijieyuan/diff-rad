"""
test_jacobian_hist_itself.py

Compare PyTorch autograd vs numerical finite-difference Jacobian of the
DiffHist *histogram* with respect to each input pixel.

Image   : cameraman.png resized to 16x16, normalised to [0, 1]
Bins    : Ng = 16, delta = 1/16 (one bin width)
Output  : Jacobian of shape (256, 16)
            rows (256) = flattened input pixels
            cols  (16) = histogram bins
Scheme  : central difference; forward/backward at bin-1/bin-16 boundaries
Layout  : [Autograd Jacobian] | [Numerical Jacobian] | |Autograd - Numerical|
Output  : test/vs_numerical/hist_itself.png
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
IMG_SIZE = 16
Ng       = 16
ALPHA    = 10
DELTA    = 1.0 / Ng    # bin width  (= 0.0625)

IMG_PATH = os.path.join(os.path.dirname(__file__), '..', 'assets', 'cameraman.png')
OUT_PATH = os.path.join(os.path.dirname(__file__), 'vs_numerical', 'hist_itself.png')

# ── Setup ──────────────────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}\n")

module = DiffHist(
    image_size=IMG_SIZE, low_bound=0, high_bound=1,
    Ng=Ng, alpha=ALPHA, differentiable=True
).to(device)

img_pil = Image.open(IMG_PATH).convert('L').resize((IMG_SIZE, IMG_SIZE))
img_np  = np.array(img_pil, dtype=np.float32) / 255.0       # [H, W]
img_dev = torch.from_numpy(img_np).to(device).unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
img_cpu = torch.from_numpy(img_np).unsqueeze(0).unsqueeze(0)             # CPU

H, W     = IMG_SIZE, IMG_SIZE
n_pixels = H * W    # 256

# ── 1. Autograd Jacobian: d(H_j) / d(x_i)  shape (n_pixels, Ng) ───────────────
print("Step 1/2 — PyTorch autograd Jacobian")
autograd_J = np.zeros((n_pixels, Ng), dtype=np.float32)

for bin_j in range(Ng):
    x    = img_dev.clone().requires_grad_(True)
    hist = module.compute_histogram(x)    # [1, 1, Ng]
    hist[0, 0, bin_j].backward()
    if x.grad is not None:
        autograd_J[:, bin_j] = x.grad[0, 0].detach().cpu().numpy().flatten()
    print(f"  bin {bin_j+1:2d}/{Ng}")

# ── 2. Numerical Jacobian ──────────────────────────────────────────────────────
print("\nStep 2/2 — Numerical Jacobian")

# Base histogram
with torch.no_grad():
    base_hist    = module.compute_histogram(img_dev)   # [1, 1, Ng]
base_hist_np = base_hist[0, 0].cpu().numpy()           # [Ng]

# Build all perturbed images at once (256 images, each 16x16 — tiny)
pix_idx  = torch.arange(n_pixels)
rows_idx = pix_idx // W
cols_idx = pix_idx % W
orig_v   = img_cpu[0, 0, rows_idx, cols_idx]          # [n_pixels]

imgs_plus  = img_cpu.expand(n_pixels, -1, -1, -1).clone()
imgs_minus = img_cpu.expand(n_pixels, -1, -1, -1).clone()

imgs_plus [pix_idx, 0, rows_idx, cols_idx] = (orig_v + DELTA).clamp(0.0, 1.0)
imgs_minus[pix_idx, 0, rows_idx, cols_idx] = (orig_v - DELTA).clamp(0.0, 1.0)

# Single forward pass for all 256 perturbed images
with torch.no_grad():
    hists_plus  = module.compute_histogram(imgs_plus .to(device))  # [256, 1, Ng]
    hists_minus = module.compute_histogram(imgs_minus.to(device))  # [256, 1, Ng]

hists_plus_np  = hists_plus [:, 0, :].cpu().numpy()   # [256, Ng]
hists_minus_np = hists_minus[:, 0, :].cpu().numpy()   # [256, Ng]

# Finite-difference scheme per pixel
gray_lv    = np.clip(np.floor(img_np.flatten() * Ng).astype(int) + 1, 1, Ng)
numerical_J = (hists_plus_np - hists_minus_np) / (2.0 * DELTA)

mask_lo = gray_lv <= 1
numerical_J[mask_lo] = (hists_plus_np[mask_lo] - base_hist_np[None]) / DELTA

mask_hi = gray_lv >= Ng
numerical_J[mask_hi] = (base_hist_np[None] - hists_minus_np[mask_hi]) / DELTA

# ── 3. Visualise ───────────────────────────────────────────────────────────────
print("\nRendering figure ...")

diff_J = np.abs(autograd_J - numerical_J)

fig, axes = plt.subplots(1, 3, figsize=(16, 9), constrained_layout=True)
fig.suptitle(
    'Jacobian of Histogram w.r.t. Input Pixels — PyTorch Autograd vs Numerical\n'
    f'Cameraman {IMG_SIZE}x{IMG_SIZE}  |  Ng = {Ng}  |  delta = 1/Ng = {DELTA:.4f}',
    fontsize=14, fontweight='bold'
)

# Shared symmetric scale for autograd + numerical
vmax = max(float(np.abs(autograd_J).max()), float(np.abs(numerical_J).max()), 1e-10)

bin_ticks = np.arange(Ng)
bin_labels = [str(b + 1) for b in range(Ng)]

# Grid lines every IMG_SIZE pixels (= one image row)
row_lines = np.arange(IMG_SIZE, n_pixels, IMG_SIZE) - 0.5

def draw_panel(ax, data, title, cmap, vmin, vmax):
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax,
                   aspect='auto', interpolation='nearest')
    ax.set_title(title, fontsize=13, fontweight='bold', pad=8)
    ax.set_xlabel('Histogram Bin', fontsize=12)
    ax.set_ylabel('Input Pixel Index  (row x col of 16x16 image)', fontsize=11)
    ax.set_xticks(bin_ticks)
    ax.set_xticklabels(bin_labels, fontsize=10)
    # y-ticks every 16 pixels (= one image row boundary)
    ax.set_yticks(np.arange(0, n_pixels, IMG_SIZE))
    ax.set_yticklabels(np.arange(0, n_pixels, IMG_SIZE), fontsize=9)
    # Horizontal grid lines at image-row boundaries
    for y in row_lines:
        ax.axhline(y, color='white', linewidth=0.5, alpha=0.6)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, aspect=30)
    cbar.ax.tick_params(labelsize=10)

draw_panel(axes[0], autograd_J, 'PyTorch Autograd',             'RdBu_r', -vmax,  vmax)
draw_panel(axes[1], numerical_J, 'Numerical',                   'RdBu_r', -vmax,  vmax)
draw_panel(axes[2], diff_J,      '|Autograd - Numerical|',      'Reds',   0,      diff_J.max() + 1e-10)

plt.savefig(OUT_PATH, dpi=120, bbox_inches='tight')
print(f"Saved -> {OUT_PATH}")
plt.show()
