"""
test_gradient_descent_ngtdm.py

Optimise a random image via gradient descent so its NGTDM matches the NGTDM of
the cameraman image.  Saves the optimisation process as an animated GIF.

Loss   : MSE on s_i vectors normalised by Nvp.
Layout : 2×3 (all panels equal size)
  Row 0: [Reference image]  [Current image]  [Feature bar chart   ]
  Row 1: [Target s_i      ] [Current s_i   ] [Diff |cur - tgt| s_i]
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
import matplotlib.ticker as ticker
import matplotlib.font_manager as _fm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from diffngtdm import DiffNGTDM

# ─── Outfit font ─────────────────────────────────────────────────────────────
_font_dir = os.path.join(os.path.dirname(__file__), '..', 'assets', 'fonts', 'Outfit', 'static')
for _f in os.listdir(_font_dir):
    if _f.endswith('.ttf'):
        _fm.fontManager.addfont(os.path.join(_font_dir, _f))

plt.rcParams.update({
    'font.family':       'Outfit',
    'font.size':         13,
    'mathtext.fontset':  'custom',
    'mathtext.default':  'it',
    'axes.linewidth':    0.6,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'xtick.major.size':  3,
    'ytick.major.size':  3,
    'xtick.direction':   'in',
    'ytick.direction':   'in',
})

# ─── Visual style ────────────────────────────────────────────────────────────
C_INIT   = '#AAAAAA'
C_TARGET = '#E07B39'
C_CURRENT = '#1A8A76'

# Font sizes
FS_SUPTITLE = 16
FS_TITLE    = 13
FS_LABEL    = 12
FS_TICK     = 10
FS_FEAT     = 11
FS_LEGEND   = 11

# ─── Configuration ────────────────────────────────────────────────────────────
IMG_SIZE   = 64
Ng         = 16           # default: 32  (DiffNGTDM Ng)
ALPHA      = 10           # default: 10  (DiffNGTDM alpha)
N_STEPS    = 500
SAVE_EVERY = 10
LR         = 0.2

FEATURE_NAMES = ['Coarseness', 'Contrast', 'Busyness', 'Complexity', 'Strength']
GRAY_TICKS    = np.arange(1, Ng + 1)

IMG_PATH = os.path.join(os.path.dirname(__file__), '..', 'assets', 'cameraman.png')
GIF_PATH = os.path.join(os.path.dirname(__file__), 'gifs', 'ngtdm.gif')
os.makedirs(os.path.dirname(GIF_PATH), exist_ok=True)

# ─── Helpers ──────────────────────────────────────────────────────────────────
def normalize_si(s_i, n_i):
    """Normalise s_i by Nvp (total valid pixels)."""
    nvp = n_i.sum(dim=1, keepdim=True).clamp(min=1e-10)
    return s_i / nvp

def plot_si(ax, si_np, title, color, ymax):
    gi = np.arange(Ng)
    ax.bar(gi, si_np, color=color, alpha=0.85)
    ax.set_xticks(gi[::2])
    ax.set_xticklabels(GRAY_TICKS[::2], fontsize=FS_TICK)
    ax.set_xlabel('Gray level $i$', fontsize=FS_LABEL)
    ax.set_ylabel(r'$s_i\,/\,N_{vp}$', fontsize=FS_LABEL)
    ax.set_title(title, fontsize=FS_TITLE)
    ax.set_ylim(0, ymax)

# ─── Device & target ──────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

img = Image.open(IMG_PATH).convert('L').resize((IMG_SIZE, IMG_SIZE))
ref_img_np   = np.array(img, dtype=np.float32) / 255.0
target_image = torch.from_numpy(ref_img_np).to(device).unsqueeze(0).unsqueeze(0)

module = DiffNGTDM(
    low_bound=0, high_bound=1, Ng=Ng,
    window_size=3, alpha=ALPHA, differentiable=True
).to(device)

module_hard = DiffNGTDM(
    low_bound=0, high_bound=1, Ng=Ng,
    window_size=3, alpha=ALPHA, differentiable=False
).to(device)

with torch.no_grad():
    target_si, target_ni, target_feat = module(target_image)
    target_si_h, target_ni_h, target_feat_h = module_hard(target_image)

target_si_norm = normalize_si(target_si, target_ni)
tgt_si_np      = normalize_si(target_si_h, target_ni_h)[0].cpu().numpy()
ymax           = tgt_si_np.max() * 1.25

_tgt_n  = target_feat_h[0].cpu().numpy()
_tgt_n  = _tgt_n / (np.abs(_tgt_n) + 1.0)
_margin = 0.2 * max(abs(_tgt_n.max()), abs(_tgt_n.min()))
feat_ymin = _tgt_n.min() - _margin
feat_ymax = _tgt_n.max() + _margin

# ─── Compute initial features (before any optimisation) ──────────────────────
param     = torch.randn(1, 1, IMG_SIZE, IMG_SIZE, device=device, requires_grad=True)
with torch.no_grad():
    init_si_h, init_ni_h, init_feat_h = module_hard(torch.sigmoid(param))
init_si_np = normalize_si(init_si_h, init_ni_h)[0].cpu().numpy()
init_feat_np = init_feat_h[0].cpu().numpy()
init_feat_n  = init_feat_np / (np.abs(target_feat_h[0].cpu().numpy()) + 1.0)


# ─── Capture initial image ───────────────────────────────────────────────────
init_img_np = torch.sigmoid(param).detach()[0, 0].cpu().numpy()


# ─── Render helper ────────────────────────────────────────────────────────────
#  Layout (GridSpec 2 rows x 5 cols, width_ratios [1, 1, 1, 0.6, 1.3]):
#    Row 0: [Reference]  [Current]  [Initial]  [Features ── spans cols 3-4]
#    Row 1: [Target s_i] [Cur s_i]  [Init s_i] [Loss curve] [Diff s_i    ]

from matplotlib.gridspec import GridSpec

def render_frame(step, x_img, cur_feat, tgt_feat, cur_si_np, loss_val,
                 loss_history):
    cur   = cur_feat[0].cpu().numpy()
    tgt   = tgt_feat[0].cpu().numpy()
    scale = np.abs(tgt) + 1.0
    cur_n = cur / scale
    tgt_n = tgt / scale

    n_feat = len(FEATURE_NAMES)
    x_pos  = np.arange(n_feat)
    width  = 0.24
    diff   = np.abs(cur_si_np - tgt_si_np)

    fig = plt.figure(figsize=(18, 7.5))
    gs = GridSpec(2, 5, figure=fig, hspace=0.35, wspace=0.35,
                  width_ratios=[1, 1, 1, 0.6, 1.3])

    fig.suptitle(f'NGTDM  -  step {step:04d}  |  loss {loss_val:.4e}',
                 fontsize=FS_SUPTITLE, fontweight='bold', y=0.97)

    # ── (0,0) Reference image ──
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(ref_img_np, cmap='gray', vmin=0, vmax=1)
    ax.set_title('Reference image', fontsize=FS_TITLE)
    ax.axis('off')

    # ── (0,1) Current image ──
    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(x_img[0, 0].cpu().numpy(), cmap='gray', vmin=0, vmax=1)
    ax.set_title('Current image', fontsize=FS_TITLE)
    ax.axis('off')

    # ── (0,2) Initial image ──
    ax = fig.add_subplot(gs[0, 2])
    ax.imshow(init_img_np, cmap='gray', vmin=0, vmax=1)
    ax.set_title('Initial image', fontsize=FS_TITLE)
    ax.axis('off')

    # ── (0,3:5) Feature bar chart spanning cols 3-4 ──
    ax = fig.add_subplot(gs[0, 3:5])
    ax.bar(x_pos - width, init_feat_n, width, label='Initial',
           color=C_INIT, alpha=0.85, linewidth=0)
    ax.bar(x_pos,         cur_n,       width, label='Current',
           color=C_CURRENT, alpha=0.85, linewidth=0)
    ax.bar(x_pos + width, tgt_n,       width, label='Target',
           color=C_TARGET, alpha=0.85, linewidth=0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(FEATURE_NAMES, rotation=25, ha='right', fontsize=FS_FEAT)
    ax.set_ylabel('val / (|target| + 1)', fontsize=FS_LABEL)
    ax.set_title('Features (normalised)', fontsize=FS_TITLE)
    ax.legend(fontsize=FS_LEGEND, loc='upper right', frameon=False,
              handlelength=0.8, handletextpad=0.3)
    ax.axhline(0, color='black', linewidth=0.5)
    ax.set_ylim(feat_ymin, feat_ymax)

    # ── (1,0) Target s_i ──
    plot_si(fig.add_subplot(gs[1, 0]), tgt_si_np, r'Target $s_i$', C_TARGET, ymax)

    # ── (1,1) Current s_i ──
    plot_si(fig.add_subplot(gs[1, 1]), cur_si_np, r'Current $s_i$', C_CURRENT, ymax)

    # ── (1,2) Initial s_i ──
    plot_si(fig.add_subplot(gs[1, 2]), init_si_np, r'Initial $s_i$', C_INIT, ymax)

    # ── (1,3) Loss curve ──
    ax = fig.add_subplot(gs[1, 3])
    ax.plot(loss_history, color='#1a2a3a', linewidth=0.9)
    ax.set_yscale('log')
    ax.set_ylim(1e-5, 1e-1)
    ax.yaxis.set_major_locator(ticker.FixedLocator([1e-5, 1e-4, 1e-3]))
    ax.yaxis.set_major_formatter(
        ticker.FuncFormatter(lambda v, _: r'$10^{%d}$' % int(round(np.log10(v))) if v > 0 else '')
    )
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.set_xlabel('Step', fontsize=FS_LABEL)
    ax.set_title('MSE loss', fontsize=FS_TITLE)
    ax.tick_params(labelsize=FS_TICK)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=3, integer=True))
    ax.grid(axis='y', linewidth=0.3, alpha=0.35, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # ── (1,4) Diff |cur - tgt| ──
    ax = fig.add_subplot(gs[1, 4])
    gi = np.arange(Ng)
    ax.bar(gi, diff, color='#E76F51', alpha=0.85)
    ax.set_xticks(gi[::2])
    ax.set_xticklabels(GRAY_TICKS[::2], fontsize=FS_TICK)
    ax.set_xlabel('Gray level $i$', fontsize=FS_LABEL)
    ax.set_ylabel(r'$|s_i^{cur} - s_i^{tgt}|$', fontsize=FS_LABEL)
    ax.set_title(r'Diff $|s_i^{cur} - s_i^{tgt}|$', fontsize=FS_TITLE)
    ax.set_ylim(0, ymax)

    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return np.array(Image.open(buf).convert('RGB'))


# ─── Optimisation ─────────────────────────────────────────────────────────────
optimizer    = torch.optim.Adam([param], lr=LR)
frames       = []
loss_history = []

print(f"Optimising random image -> NGTDM target  ({N_STEPS} steps, device={device})")
for step in range(N_STEPS + 1):
    optimizer.zero_grad()
    x = torch.sigmoid(param)
    cur_si, cur_ni, cur_feat = module(x)
    cur_si_norm = normalize_si(cur_si, cur_ni)
    loss = F.mse_loss(cur_si_norm, target_si_norm.detach())
    loss_history.append(loss.item())

    if step < N_STEPS:
        loss.backward()
        optimizer.step()

    if step % SAVE_EVERY == 0:
        with torch.no_grad():
            cur_si_h, cur_ni_h, cur_feat_hard = module_hard(x.detach())
        cur_si_np = normalize_si(cur_si_h, cur_ni_h)[0].cpu().numpy()
        frames.append(render_frame(
            step, x.detach(), cur_feat_hard, target_feat_h,
            cur_si_np, loss.item(), list(loss_history)
        ))
        print(f"  step {step:4d}  loss={loss.item():.6f}")

imageio.mimsave(GIF_PATH, frames, fps=5)
print(f"\nSaved -> {GIF_PATH}  ({len(frames)} frames)")
