"""
test_gradient_descent_glcm.py

Optimise a random image via gradient descent so its GLCM matches the GLCM of
the cameraman image.  Saves the optimisation process as an animated GIF.

Loss   : MSE on GLCM matrix  +  FEAT_WEIGHT * MSE on normalised features.
         The feature term is needed because some GLCM features (e.g. Cluster
         Prominence = Σ P(i,j)·(i+j−μ)⁴) are 4th-power weighted sums: a
         tiny per-entry matrix error at high gray levels is negligible in MSE
         but large in ClProm.  Adding a direct feature gradient fixes this.
Layout : 2×3 (all panels equal size)
  Row 0: [Reference image]  [Current image]  [Feature bar chart  ]
  Row 1: [Target GLCM    ]  [Current GLCM ]  [Diff |cur − tgt|   ]
Direction: (offset_r=0, offset_c=1)  —  horizontal right-neighbour.
"""

import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from io import BytesIO

try:
    import imageio.v2 as imageio
except ImportError:
    import imageio

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from diffglcm import DiffGLCM

# ─── Configuration ────────────────────────────────────────────────────────────
IMG_SIZE   = 64           # default: 64  (DiffGLCM image_size)
Ng         = 16           # default: 64  (DiffGLCM Ng)
ALPHA      = 10           # default: 10  (DiffGLCM alpha)
OFFSET_R   = 0
OFFSET_C   = 1
N_STEPS    = 500
SAVE_EVERY = 10
LR         = 0.3
FEAT_WEIGHT = 0.00   # weight for the per-feature normalised MSE term

FEATURE_NAMES = [
    'AutoCorr', 'ClProm', 'ClShade', 'ClTend', 'Contrast', 'Corr',
    'DiffAvg', 'DiffEnt', 'DiffVar', 'ID', 'IDM', 'IDMN', 'IDN',
    'IMC1', 'IMC2', 'InvVar', 'JtAvg', 'JtEnrg', 'JtEnt', 'MCC',
    'MaxProb', 'SumAvg', 'SumEnt', 'SumSq',
]

IMG_PATH = os.path.join(os.path.dirname(__file__), '..', 'assets', 'cameraman.png')
GIF_PATH = os.path.join(os.path.dirname(__file__), 'gifs', 'glcm.gif')
os.makedirs(os.path.dirname(GIF_PATH), exist_ok=True)

# ─── Helpers ──────────────────────────────────────────────────────────────────
def plot_matrix(ax, mat_np, title, cmap, vmin, vmax):
    ticks  = np.arange(Ng)
    labels = np.arange(1, Ng + 1)
    im = ax.imshow(mat_np, aspect='equal', cmap=cmap, vmin=vmin, vmax=vmax,
                   origin='lower', interpolation='nearest')
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('Gray level j', fontsize=8)
    ax.set_ylabel('Gray level i', fontsize=8)
    ax.set_xticks(ticks[::2]);  ax.set_xticklabels(labels[::2], fontsize=7)
    ax.set_yticks(ticks[::2]);  ax.set_yticklabels(labels[::2], fontsize=7)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

# ─── Device & target ──────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

img = Image.open(IMG_PATH).convert('L').resize((IMG_SIZE, IMG_SIZE))
ref_img_np   = np.array(img, dtype=np.float32) / 255.0
target_image = torch.from_numpy(ref_img_np).to(device).unsqueeze(0).unsqueeze(0)

module = DiffGLCM(
    image_size=IMG_SIZE, low_bound=0, high_bound=1,
    Ng=Ng, alpha=ALPHA, differentiable=True
).to(device)

module_hard = DiffGLCM(
    image_size=IMG_SIZE, low_bound=0, high_bound=1,
    Ng=Ng, alpha=ALPHA, differentiable=False
).to(device)

with torch.no_grad():
    target_mat, target_feat = module(target_image, OFFSET_R, OFFSET_C)
    # [1,1,Ng,Ng,1] — DiffGLCM already normalises to sum=1
    target_mat_hard, target_feat_hard = module_hard(target_image, OFFSET_R, OFFSET_C)

tgt_mat_np = target_mat_hard[0, 0, :, :, 0].cpu().numpy()   # [Ng, Ng]
vmax = tgt_mat_np.max() * 1.1

_tgt_n  = target_feat_hard[0, :, 0].cpu().numpy()
_tgt_n  = _tgt_n / (np.abs(_tgt_n) + 1.0)
_margin = 0.2 * max(abs(_tgt_n.max()), abs(_tgt_n.min()))
feat_ymin = _tgt_n.min() - _margin
feat_ymax = _tgt_n.max() + _margin


# ─── Render helper ────────────────────────────────────────────────────────────
def render_frame(step, x_img, cur_feat, tgt_feat, cur_mat_np, loss):
    cur   = cur_feat[0, :, 0].cpu().numpy()
    tgt   = tgt_feat[0, :, 0].cpu().numpy()
    scale = np.abs(tgt) + 1.0
    cur_n = cur / scale
    tgt_n = tgt / scale

    n_feat = len(FEATURE_NAMES)
    x_pos  = np.arange(n_feat)
    width  = 0.35
    diff   = np.abs(cur_mat_np - tgt_mat_np)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    fig.suptitle(f'GLCM  —  step {step:04d}  |  loss {loss:.4e}', fontsize=13)

    # ── (0,0) Reference image ──
    ax = axes[0, 0]
    ax.imshow(ref_img_np, cmap='gray', vmin=0, vmax=1)
    ax.set_title('Reference image', fontsize=10)
    ax.axis('off')

    # ── (0,1) Current image ──
    ax = axes[0, 1]
    ax.imshow(x_img[0, 0].cpu().numpy(), cmap='gray', vmin=0, vmax=1)
    ax.set_title('Current image', fontsize=10)
    ax.axis('off')

    # ── (0,2) Feature bar chart ──
    ax = axes[0, 2]
    ax.bar(x_pos - width / 2, tgt_n, width, label='Target',  color='#F4A261', alpha=0.85)
    ax.bar(x_pos + width / 2, cur_n, width, label='Current', color='#2A9D8F', alpha=0.85)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(FEATURE_NAMES, rotation=60, ha='right', fontsize=7)
    ax.set_ylabel('val / (|target| + 1)', fontsize=8)
    ax.set_title('Features (normalised)', fontsize=10)
    ax.legend(fontsize=8)
    ax.axhline(0, color='black', linewidth=0.5)
    ax.set_ylim(feat_ymin, feat_ymax)

    # ── (1,0) Target GLCM ──
    plot_matrix(axes[1, 0], tgt_mat_np, 'Target GLCM  (normalised)', 'hot', 0, vmax)

    # ── (1,1) Current GLCM ──
    plot_matrix(axes[1, 1], cur_mat_np, 'Current GLCM  (normalised)', 'hot', 0, vmax)

    # ── (1,2) Diff |current − target| ──
    plot_matrix(axes[1, 2], diff, 'Diff  |current − target|', 'Reds', 0, vmax)

    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=80)
    plt.close(fig)
    buf.seek(0)
    return np.array(Image.open(buf).convert('RGB'))


# ─── Optimisation ─────────────────────────────────────────────────────────────
param     = torch.randn(1, 1, IMG_SIZE, IMG_SIZE, device=device, requires_grad=True)
optimizer = torch.optim.Adam([param], lr=LR)
frames    = []

print(f"Optimising random image → GLCM target  ({N_STEPS} steps, device={device})")
for step in range(N_STEPS + 1):
    optimizer.zero_grad()
    x = torch.sigmoid(param)
    cur_mat, cur_feat = module(x, OFFSET_R, OFFSET_C)
    loss_mat  = F.mse_loss(cur_mat, target_mat.detach())
    # Normalise each feature by |target|, clamp to ≥1 so small/zero targets
    # don't blow up the scale.  Then MSE drives every feature equally.
    feat_scale = target_feat.abs().clamp(min=1.0).detach()
    loss_feat  = F.mse_loss(cur_feat / feat_scale, target_feat.detach() / feat_scale)
    loss       = loss_mat + FEAT_WEIGHT * loss_feat

    if step < N_STEPS:
        loss.backward()
        optimizer.step()

    if step % SAVE_EVERY == 0:
        with torch.no_grad():
            cur_mat_hard, cur_feat_hard = module_hard(x.detach(), OFFSET_R, OFFSET_C)
        cur_mat_np = cur_mat_hard[0, 0, :, :, 0].cpu().numpy()
        frames.append(render_frame(
            step, x.detach(), cur_feat_hard, target_feat_hard,
            cur_mat_np, loss.item()
        ))
        print(f"  step {step:4d}  loss={loss.item():.6f}")

imageio.mimsave(GIF_PATH, frames, fps=5)
print(f"\nSaved → {GIF_PATH}  ({len(frames)} frames)")
