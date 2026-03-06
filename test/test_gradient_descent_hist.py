"""
test_gradient_descent_hist.py

Optimise a random image via gradient descent so its histogram matches the
histogram of the cameraman image.  Saves the optimisation process as an animated GIF.

Loss   : MSE on histograms normalised to sum = 1.
Layout : 2×3 (all panels equal size)
  Row 0: [Reference image    ] [Current image      ] [Feature bar chart       ]
  Row 1: [Target histogram   ] [Current histogram  ] [Diff |cur − tgt|        ]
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
from diffhist import DiffHist

# ─── Configuration ────────────────────────────────────────────────────────────
IMG_SIZE   = 256          # default: 64  (DiffHist image_size)
Ng         = 16           # default: 64  (DiffHist Ng)
ALPHA      = 10           # default: 10  (DiffHist alpha)
N_STEPS    = 500
SAVE_EVERY = 10
LR         = 0.3

FEATURE_NAMES = [
    'Energy', 'TotEng', 'Entropy', 'Min', 'P10', 'P90', 'Max',
    'Mean', 'Median', 'IQR', 'Range', 'MAD', 'RMAD', 'RMS',
    'Std', 'Skew', 'Kurt', 'Var', 'Unif',
]
GRAY_TICKS = np.arange(1, Ng + 1)

IMG_PATH = os.path.join(os.path.dirname(__file__), '..', 'assets', 'cameraman.png')
GIF_PATH = os.path.join(os.path.dirname(__file__), 'gifs', 'hist.gif')
os.makedirs(os.path.dirname(GIF_PATH), exist_ok=True)

# ─── Helpers ──────────────────────────────────────────────────────────────────
def normalize_hist(hist):
    """Normalise histogram [B, 1, Ng] to sum = 1."""
    total = hist.sum(dim=-1, keepdim=True).clamp(min=1e-10)
    return hist / total

def plot_hist(ax, hist_np, title, color, ymax):
    gi = np.arange(Ng)
    ax.bar(gi, hist_np, color=color, alpha=0.85)
    ax.set_xticks(gi)
    ax.set_xticklabels(GRAY_TICKS, fontsize=7)
    ax.set_xlabel('Gray level bin', fontsize=8)
    ax.set_ylabel('Probability', fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_ylim(0, ymax)

# ─── Device & target ──────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

img = Image.open(IMG_PATH).convert('L').resize((IMG_SIZE, IMG_SIZE))
ref_img_np   = np.array(img, dtype=np.float32) / 255.0
target_image = torch.from_numpy(ref_img_np).to(device).unsqueeze(0).unsqueeze(0)

module = DiffHist(
    image_size=IMG_SIZE, low_bound=0, high_bound=1,
    Ng=Ng, alpha=ALPHA, differentiable=True
).to(device)

with torch.no_grad():
    target_hist_raw, target_feat = module(target_image)

target_hist_norm = normalize_hist(target_hist_raw)
tgt_hist_np      = target_hist_norm[0, 0].cpu().numpy()   # [Ng]
ymax             = tgt_hist_np.max() * 1.25

_tgt_n  = target_feat[0, :, 0].cpu().numpy()
_tgt_n  = _tgt_n / (np.abs(_tgt_n) + 1.0)
_margin = 0.2 * max(abs(_tgt_n.max()), abs(_tgt_n.min()))
feat_ymin = _tgt_n.min() - _margin
feat_ymax = _tgt_n.max() + _margin


# ─── Render helper ────────────────────────────────────────────────────────────
def render_frame(step, x_img, cur_feat, tgt_feat, cur_hist_np, loss):
    cur   = cur_feat[0, :, 0].cpu().numpy()
    tgt   = tgt_feat[0, :, 0].cpu().numpy()
    scale = np.abs(tgt) + 1.0
    cur_n = cur / scale
    tgt_n = tgt / scale

    n_feat = len(FEATURE_NAMES)
    x_pos  = np.arange(n_feat)
    width  = 0.35
    diff   = np.abs(cur_hist_np - tgt_hist_np)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    fig.suptitle(f'Histogram  —  step {step:04d}  |  loss {loss:.4e}', fontsize=13)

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
    ax.set_xticklabels(FEATURE_NAMES, rotation=55, ha='right', fontsize=7)
    ax.set_ylabel('val / (|target| + 1)', fontsize=8)
    ax.set_title('Features (normalised)', fontsize=10)
    ax.legend(fontsize=8)
    ax.axhline(0, color='black', linewidth=0.5)
    ax.set_ylim(feat_ymin, feat_ymax)

    # ── (1,0) Target histogram ──
    plot_hist(axes[1, 0], tgt_hist_np,  'Target histogram  (normalised)', '#F4A261', ymax)

    # ── (1,1) Current histogram ──
    plot_hist(axes[1, 1], cur_hist_np,  'Current histogram  (normalised)', '#2A9D8F', ymax)

    # ── (1,2) Diff |current − target| ──
    gi = np.arange(Ng)
    axes[1, 2].bar(gi, diff, color='#E76F51', alpha=0.85)
    axes[1, 2].set_xticks(gi)
    axes[1, 2].set_xticklabels(GRAY_TICKS, fontsize=7)
    axes[1, 2].set_xlabel('Gray level bin', fontsize=8)
    axes[1, 2].set_ylabel('|current − target|', fontsize=8)
    axes[1, 2].set_title('Diff  |current − target|', fontsize=10)
    axes[1, 2].set_ylim(0, ymax)

    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=80)
    plt.close(fig)
    buf.seek(0)
    return np.array(Image.open(buf).convert('RGB'))


# ─── Optimisation ─────────────────────────────────────────────────────────────
param     = torch.randn(1, 1, IMG_SIZE, IMG_SIZE, device=device, requires_grad=True)
optimizer = torch.optim.Adam([param], lr=LR)
frames    = []

print(f"Optimising random image → Histogram target  ({N_STEPS} steps, device={device})")
for step in range(N_STEPS + 1):
    optimizer.zero_grad()
    x = torch.sigmoid(param)
    cur_hist_raw, cur_feat = module(x)
    cur_hist_norm = normalize_hist(cur_hist_raw)
    loss = F.mse_loss(cur_hist_norm, target_hist_norm.detach())

    if step < N_STEPS:
        loss.backward()
        optimizer.step()

    if step % SAVE_EVERY == 0:
        cur_hist_np = cur_hist_norm[0, 0].detach().cpu().numpy()
        frames.append(render_frame(
            step, x.detach(), cur_feat.detach(), target_feat.detach(),
            cur_hist_np, loss.item()
        ))
        print(f"  step {step:4d}  loss={loss.item():.6f}")

imageio.mimsave(GIF_PATH, frames, fps=5)
print(f"\nSaved → {GIF_PATH}  ({len(frames)} frames)")
