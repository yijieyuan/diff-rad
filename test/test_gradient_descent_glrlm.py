"""
test_gradient_descent_glrlm.py

Optimise a random image via gradient descent so its GLRLM matches the GLRLM of
the cameraman image.  Saves the optimisation process as an animated GIF.

Loss   : MSE on GLRLM matrices normalised to sum = 1.
Layout : 2×3 (all panels equal size)
  Row 0: [Reference image]  [Current image]  [Feature bar chart     ]
  Row 1: [Target GLRLM   ]  [Current GLRLM]  [Diff |cur − tgt|      ]
Direction: (offset_r=0, offset_c=1)  —  horizontal right runs.

Note: DiffGLRLM requires the image to be exactly Nr×Nr pixels.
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
from diffglrlm import DiffGLRLM

# ─── Configuration ────────────────────────────────────────────────────────────
# DiffGLRLM requires image to be exactly Nr×Nr pixels.
IMG_SIZE   = 32
Ng         = 8            # default: 32  (DiffGLRLM Ng)
Nr         = IMG_SIZE     # default: 128 (DiffGLRLM Nr)
ALPHA1     = 10           # default: 100 (DiffGLRLM alpha1)
ALPHA2     = 10           # default: 10  (DiffGLRLM alpha2)
OFFSET_R   = 0
OFFSET_C   = 1
N_STEPS    = 500
SAVE_EVERY = 10
LR         = 0.2

FEATURE_NAMES = [
    'GLN', 'GLNN', 'GLV', 'HGLRE', 'LRE', 'LRHGLE', 'LRLGLE', 'LGLRE',
    'RE', 'RLN', 'RLNN', 'RP', 'RV', 'SRE', 'SRHGLE', 'SRLGLE',
]

IMG_PATH = os.path.join(os.path.dirname(__file__), '..', 'assets', 'cameraman.png')
GIF_PATH = os.path.join(os.path.dirname(__file__), 'gifs', 'glrlm.gif')
os.makedirs(os.path.dirname(GIF_PATH), exist_ok=True)

# ─── Helpers ──────────────────────────────────────────────────────────────────
def normalize_mat(mat):
    """Normalise GLRLM [B, Ng, Nr, 1] to sum = 1 per batch item."""
    total = mat.sum(dim=(1, 2, 3), keepdim=True).clamp(min=1e-10)
    return mat / total

def plot_matrix(ax, mat_np, title, cmap, vmin, vmax):
    gl_ticks  = np.arange(Ng)
    gl_labels = np.arange(1, Ng + 1)
    rl_step   = max(1, Nr // 8)
    rl_ticks  = np.arange(0, Nr, rl_step)
    rl_labels = rl_ticks + 1
    im = ax.imshow(mat_np, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax,
                   origin='lower', interpolation='nearest')
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('Run length r', fontsize=8)
    ax.set_ylabel('Gray level i', fontsize=8)
    ax.set_xticks(rl_ticks);  ax.set_xticklabels(rl_labels, fontsize=7)
    ax.set_yticks(gl_ticks);  ax.set_yticklabels(gl_labels, fontsize=7)
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04)

# ─── Device & target ──────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

img = Image.open(IMG_PATH).convert('L').resize((IMG_SIZE, IMG_SIZE))
ref_img_np   = np.array(img, dtype=np.float32) / 255.0
target_image = torch.from_numpy(ref_img_np).to(device).unsqueeze(0).unsqueeze(0)

module = DiffGLRLM(
    low_bound=0, high_bound=1, Ng=Ng, Nr=Nr,
    alpha1=ALPHA1, alpha2=ALPHA2, batch_size=1, differentiable=True
).to(device)

with torch.no_grad():
    target_mat_raw, target_feat = module(target_image, OFFSET_R, OFFSET_C)
    # target_mat_raw: [1, Ng, Nr, 1]
    # target_feat:    [1, 16, 1]

target_mat_norm = normalize_mat(target_mat_raw)          # [1, Ng, Nr, 1]
tgt_mat_np = target_mat_norm[0, :, :, 0].cpu().numpy()  # [Ng, Nr]
vmax = tgt_mat_np.max() * 1.1

_tgt_n  = target_feat[0, :, 0].cpu().numpy()
_tgt_n  = _tgt_n / (np.abs(_tgt_n) + 1.0)
_margin = 0.2 * max(abs(_tgt_n.max()), abs(_tgt_n.min()))
feat_ymin = _tgt_n.min() - _margin
feat_ymax = _tgt_n.max() + _margin


# ─── Render helper ────────────────────────────────────────────────────────────
def render_frame(step, x_img, cur_feat, tgt_feat, cur_mat_np, loss):
    cur   = cur_feat[0, :, 0].cpu().numpy()    # [16]
    tgt   = tgt_feat[0, :, 0].cpu().numpy()    # [16]
    scale = np.abs(tgt) + 1.0
    cur_n = cur / scale
    tgt_n = tgt / scale

    n_feat = len(FEATURE_NAMES)
    x_pos  = np.arange(n_feat)
    width  = 0.35
    diff   = np.abs(cur_mat_np - tgt_mat_np)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    fig.suptitle(f'GLRLM  —  step {step:04d}  |  loss {loss:.4e}', fontsize=13)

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

    # ── (1,0) Target GLRLM ──
    plot_matrix(axes[1, 0], tgt_mat_np, 'Target GLRLM  (normalised)', 'hot', 0, vmax)

    # ── (1,1) Current GLRLM ──
    plot_matrix(axes[1, 1], cur_mat_np, 'Current GLRLM  (normalised)', 'hot', 0, vmax)

    # ── (1,2) Diff |current − target| ──
    plot_matrix(axes[1, 2], diff, 'Diff  |current − target|', 'Reds', 0, vmax)

    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=80)
    plt.close(fig)
    buf.seek(0)
    return np.array(Image.open(buf).convert('RGB'))


# ─── Optimisation ─────────────────────────────────────────────────────────────
param     = torch.randn(1, 1, IMG_SIZE, IMG_SIZE, device=device, requires_grad=True)
optimizer = torch.optim.AdamW([param], lr=LR)
frames    = []

print(f"Optimising random image → GLRLM target  ({N_STEPS} steps, device={device})")
for step in range(N_STEPS + 1):
    optimizer.zero_grad()
    x = torch.sigmoid(param)
    cur_mat_raw, cur_feat = module(x, OFFSET_R, OFFSET_C)
    cur_mat_norm = normalize_mat(cur_mat_raw)
    loss = F.mse_loss(cur_mat_norm, target_mat_norm.detach())

    if step < N_STEPS:
        loss.backward()
        optimizer.step()

    if step % SAVE_EVERY == 0:
        cur_mat_np = cur_mat_norm[0, :, :, 0].detach().cpu().numpy()
        frames.append(render_frame(
            step, x.detach(), cur_feat.detach(), target_feat.detach(),
            cur_mat_np, loss.item()
        ))
        print(f"  step {step:4d}  loss={loss.item():.6f}")

imageio.mimsave(GIF_PATH, frames, fps=5)
print(f"\nSaved → {GIF_PATH}  ({len(frames)} frames)")
