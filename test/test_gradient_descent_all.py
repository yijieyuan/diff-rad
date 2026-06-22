"""
test_gradient_descent_all.py

Static figure showing gradient-descent optimization for all five DiffRad
feature families.

Layout:
  Rows 0-4  (one per family): [Target image] [Target matrix] [Initial matrix]
                               [Optimized matrix] [Feature comparison]
  Row 5     (loss curves)    : one loss subplot per family

One shared colorbar per row spans the three matrix columns (2D families).
Family name appears as a row label (ylabel) on the target image column.
Loss curves are collected in a compact bottom row with family titles.

Settings : IMG_SIZE=32, Ng=8, alpha=10
Output   : test/gifs/all_optimization.png
"""

import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from diffhist   import DiffHist
from diffglcm   import DiffGLCM
from diffglrlm  import DiffGLRLM
from diffgldm   import DiffGLDM
from diffngtdm  import DiffNGTDM

# ── Config ─────────────────────────────────────────────────────────────────────

IMG_SIZE = 32
Ng       = 8
ALPHA    = 10
N_STEPS  = 500
LR       = 0.2
SEED     = 0

IMG_PATH = os.path.join(os.path.dirname(__file__), '..', 'assets', 'cameraman.png')
OUT_PATH = os.path.join(os.path.dirname(__file__), 'gifs', 'all_optimization.png')
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)

img_pil    = Image.open(IMG_PATH).convert('L').resize((IMG_SIZE, IMG_SIZE))
ref_img_np = np.array(img_pil, dtype=np.float32) / 255.0
target_img = torch.from_numpy(ref_img_np).to(device).unsqueeze(0).unsqueeze(0)

# ── Feature name lists ─────────────────────────────────────────────────────────

HIST_NAMES = [
    'Energy', 'TotEng', 'Entropy', 'Min', 'P10', 'P90', 'Max',
    'Mean', 'Median', 'IQR', 'Range', 'MAD', 'RMAD', 'RMS',
    'Std', 'Skew', 'Kurt', 'Var', 'Unif',
]
GLCM_NAMES = [
    'AutoCorr', 'ClProm', 'ClShade', 'ClTend', 'Contrast', 'Corr',
    'DiffAvg', 'DiffEnt', 'DiffVar', 'ID', 'IDM', 'IDMN', 'IDN',
    'IMC1', 'IMC2', 'InvVar', 'JtAvg', 'JtEnrg', 'JtEnt', 'MCC',
    'MaxProb', 'SumAvg', 'SumEnt', 'SumSq',
]
GLRLM_NAMES = [
    'GLN', 'GLNN', 'GLV', 'HGLRE', 'LRE', 'LRHGLE', 'LRLGLE', 'LGLRE',
    'RE', 'RLN', 'RLNN', 'RP', 'RV', 'SRE', 'SRHGLE', 'SRLGLE',
]
GLDM_NAMES = [
    'SDE', 'LDE', 'GLN', 'DN', 'DNN', 'GLV', 'DV', 'DE',
    'LGLE', 'HGLE', 'SDLGLE', 'SDHGLE', 'LDLGLE', 'LDHGLE',
]
NGTDM_NAMES = ['Coarseness', 'Contrast', 'Busyness', 'Complexity', 'Strength']

# ── Visual style ───────────────────────────────────────────────────────────────

C_INIT   = '#AAAAAA'
C_TARGET = '#E07B39'
C_OPT    = '#1A8A76'
CMAP_MAT = 'inferno'

# Font sizes  (×1.5 from base; column titles ×2; feature-hist legend ×2)
FS_COL      = 14   # column header  (×2 × 3/4)
FS_ROW      = 13   # row family label
FS_LABEL    = 12   # axis labels
FS_TICK     = 10   # tick labels
FS_FEAT     = 9    # feature bar x-labels
FS_LEG      = 10   # general legend
FS_FEAT_LEG = 11   # features histogram legend  (×2 × 3/4)

OUTLINE = [pe.withStroke(linewidth=3.0, foreground='white')]

import matplotlib.font_manager as _fm
_font_dir = os.path.join(os.path.dirname(__file__), '..', 'assets', 'fonts', 'Outfit', 'static')
for _f in os.listdir(_font_dir):
    if _f.endswith('.ttf'):
        _fm.fontManager.addfont(os.path.join(_font_dir, _f))

plt.rcParams.update({
    'font.family':     'Outfit',
    'font.size':       12,
    'axes.linewidth':  0.5,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'xtick.major.size':  2.5,
    'ytick.major.size':  2.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'lines.linewidth': 1.0,
})

# ── Helpers ────────────────────────────────────────────────────────────────────

def norm_hist(h):
    return h / h.sum(dim=-1, keepdim=True).clamp(min=1e-10)

def norm_glrlm(m):
    return m / m.sum(dim=(1, 2, 3), keepdim=True).clamp(min=1e-10)

def norm_gldm(m):
    return m / m.sum(dim=(1, 2), keepdim=True).clamp(min=1e-10)

def norm_ngtdm(s, n):
    return s / n.sum(dim=1, keepdim=True).clamp(min=1e-10)

def apply_outline(artist):
    artist.set_path_effects(OUTLINE)

# ── Per-family runners ─────────────────────────────────────────────────────────

def run_hist():
    print("  [First-Order]")
    mod_d = DiffHist(image_size=IMG_SIZE, low_bound=0, high_bound=1,
                     Ng=Ng, alpha=ALPHA, differentiable=True).to(device)
    mod_h = DiffHist(image_size=IMG_SIZE, low_bound=0, high_bound=1,
                     Ng=Ng, alpha=ALPHA, differentiable=False).to(device)
    with torch.no_grad():
        tgt_soft, tgt_feat_t = mod_d(target_img)
        tgt_hard, _          = mod_h(target_img)
    tgt_loss  = norm_hist(tgt_soft)
    tgt_np    = norm_hist(tgt_hard)[0, 0].cpu().numpy()
    tgt_f     = tgt_feat_t[0, :, 0].cpu().numpy()

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    param = torch.randn(1, 1, IMG_SIZE, IMG_SIZE, device=device, requires_grad=True)
    with torch.no_grad():
        init_hard, init_feat_t = mod_h(torch.sigmoid(param))
    init_np = norm_hist(init_hard)[0, 0].cpu().numpy()
    init_f  = init_feat_t[0, :, 0].cpu().numpy()

    opt = torch.optim.Adam([param], lr=LR)
    losses = []
    for step in range(N_STEPS + 1):
        opt.zero_grad()
        x = torch.sigmoid(param)
        cur, _ = mod_d(x)
        loss = F.mse_loss(norm_hist(cur), tgt_loss.detach())
        losses.append(loss.item())
        if step < N_STEPS:
            loss.backward(); opt.step()

    with torch.no_grad():
        opt_hard, opt_feat_t = mod_h(torch.sigmoid(param))
    opt_np = norm_hist(opt_hard)[0, 0].detach().cpu().numpy()
    opt_f  = opt_feat_t[0, :, 0].cpu().numpy()
    opt_img_np = torch.sigmoid(param)[0, 0].detach().cpu().numpy()

    return dict(title='First-Order', mat_type='1d',
                xlabel='Gray level', ylabel='Probability',
                tgt=tgt_np, init=init_np, opt=opt_np, losses=losses,
                init_f=init_f, tgt_f=tgt_f, opt_f=opt_f, opt_img=opt_img_np, names=HIST_NAMES)


def run_glcm():
    print("  [GLCM]")
    OR, OC = 0, 1
    mod_d = DiffGLCM(image_size=IMG_SIZE, low_bound=0, high_bound=1,
                     Ng=Ng, alpha=ALPHA, differentiable=True).to(device)
    mod_h = DiffGLCM(image_size=IMG_SIZE, low_bound=0, high_bound=1,
                     Ng=Ng, alpha=ALPHA, differentiable=False).to(device)
    with torch.no_grad():
        tgt_soft, tgt_feat_t = mod_d(target_img, OR, OC)
        tgt_hard, _          = mod_h(target_img, OR, OC)
    tgt_np = tgt_hard[0, 0, :, :, 0].cpu().numpy()
    tgt_f  = tgt_feat_t[0, :, 0].cpu().numpy()

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    param = torch.randn(1, 1, IMG_SIZE, IMG_SIZE, device=device, requires_grad=True)
    with torch.no_grad():
        init_hard, init_feat_t = mod_h(torch.sigmoid(param), OR, OC)
    init_np = init_hard[0, 0, :, :, 0].cpu().numpy()
    init_f  = init_feat_t[0, :, 0].cpu().numpy()

    opt = torch.optim.Adam([param], lr=LR)
    losses = []
    for step in range(N_STEPS + 1):
        opt.zero_grad()
        x = torch.sigmoid(param)
        cur, _ = mod_d(x, OR, OC)
        loss = F.mse_loss(cur, tgt_soft.detach())
        losses.append(loss.item())
        if step < N_STEPS:
            loss.backward(); opt.step()

    with torch.no_grad():
        opt_hard, opt_feat_t = mod_h(torch.sigmoid(param), OR, OC)
    opt_np = opt_hard[0, 0, :, :, 0].cpu().numpy()
    opt_f  = opt_feat_t[0, :, 0].cpu().numpy()
    opt_img_np = torch.sigmoid(param)[0, 0].detach().cpu().numpy()

    return dict(title='GLCM', mat_type='2d',
                xlabel='Gray level j', ylabel='Gray level i',
                tgt=tgt_np, init=init_np, opt=opt_np, losses=losses,
                init_f=init_f, tgt_f=tgt_f, opt_f=opt_f, opt_img=opt_img_np, names=GLCM_NAMES)


def run_glrlm():
    print("  [GLRLM]")
    Nr = IMG_SIZE
    OR, OC = 0, 1
    mod_d = DiffGLRLM(low_bound=0, high_bound=1, Ng=Ng, Nr=Nr,
                      alpha1=ALPHA, alpha2=ALPHA, batch_size=1,
                      differentiable=True).to(device)
    mod_h = DiffGLRLM(low_bound=0, high_bound=1, Ng=Ng, Nr=Nr,
                      alpha1=ALPHA, alpha2=ALPHA, batch_size=1,
                      differentiable=False).to(device)
    with torch.no_grad():
        tgt_soft, tgt_feat_t = mod_d(target_img, OR, OC)
        tgt_hard, _          = mod_h(target_img, OR, OC)
    tgt_loss = norm_glrlm(tgt_soft)
    tgt_np   = norm_glrlm(tgt_hard)[0, :, :, 0].cpu().numpy()
    tgt_f    = tgt_feat_t[0, :, 0].cpu().numpy()

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    param = torch.randn(1, 1, IMG_SIZE, IMG_SIZE, device=device, requires_grad=True)
    with torch.no_grad():
        init_hard, init_feat_t = mod_h(torch.sigmoid(param), OR, OC)
    init_np = norm_glrlm(init_hard)[0, :, :, 0].cpu().numpy()
    init_f  = init_feat_t[0, :, 0].cpu().numpy()

    opt = torch.optim.AdamW([param], lr=LR)
    losses = []
    for step in range(N_STEPS + 1):
        opt.zero_grad()
        x = torch.sigmoid(param)
        cur, _ = mod_d(x, OR, OC)
        loss = F.mse_loss(norm_glrlm(cur), tgt_loss.detach())
        losses.append(loss.item())
        if step < N_STEPS:
            loss.backward(); opt.step()

    with torch.no_grad():
        opt_hard, opt_feat_t = mod_h(torch.sigmoid(param), OR, OC)
    opt_np = norm_glrlm(opt_hard)[0, :, :, 0].detach().cpu().numpy()
    opt_f  = opt_feat_t[0, :, 0].cpu().numpy()
    opt_img_np = torch.sigmoid(param)[0, 0].detach().cpu().numpy()

    return dict(title='GLRLM', mat_type='2d',
                xlabel='Run length r', ylabel='Gray level i',
                tgt=tgt_np, init=init_np, opt=opt_np, losses=losses,
                init_f=init_f, tgt_f=tgt_f, opt_f=opt_f, opt_img=opt_img_np, names=GLRLM_NAMES)


def run_gldm():
    print("  [GLDM]")
    mod_d = DiffGLDM(low_bound=0, high_bound=1, Ng=Ng, distance=1,
                     alpha_threshold=0, alpha1=ALPHA, alpha2=ALPHA, alpha3=ALPHA,
                     differentiable=True).to(device)
    mod_h = DiffGLDM(low_bound=0, high_bound=1, Ng=Ng, distance=1,
                     alpha_threshold=0, alpha1=ALPHA, alpha2=ALPHA, alpha3=ALPHA,
                     differentiable=False).to(device)
    with torch.no_grad():
        tgt_soft, tgt_feat_t = mod_d(target_img)
        tgt_hard, _          = mod_h(target_img)
    tgt_loss = norm_gldm(tgt_soft)
    tgt_np   = norm_gldm(tgt_hard)[0].cpu().numpy()
    tgt_f    = tgt_feat_t[0].cpu().numpy()

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    param = torch.randn(1, 1, IMG_SIZE, IMG_SIZE, device=device, requires_grad=True)
    with torch.no_grad():
        init_hard, init_feat_t = mod_h(torch.sigmoid(param))
    init_np = norm_gldm(init_hard)[0].cpu().numpy()
    init_f  = init_feat_t[0].cpu().numpy()

    opt = torch.optim.AdamW([param], lr=LR)
    losses = []
    for step in range(N_STEPS + 1):
        opt.zero_grad()
        x = torch.sigmoid(param)
        cur, _ = mod_d(x)
        loss = F.mse_loss(norm_gldm(cur), tgt_loss.detach())
        losses.append(loss.item())
        if step < N_STEPS:
            loss.backward(); opt.step()

    with torch.no_grad():
        opt_hard, opt_feat_t = mod_h(torch.sigmoid(param))
    opt_np = norm_gldm(opt_hard)[0].detach().cpu().numpy()
    opt_f  = opt_feat_t[0].cpu().numpy()
    opt_img_np = torch.sigmoid(param)[0, 0].detach().cpu().numpy()

    return dict(title='GLDM', mat_type='2d',
                xlabel='Dependency count j', ylabel='Gray level i',
                tgt=tgt_np, init=init_np, opt=opt_np, losses=losses,
                init_f=init_f, tgt_f=tgt_f, opt_f=opt_f, opt_img=opt_img_np, names=GLDM_NAMES)


def run_ngtdm():
    print("  [NGTDM]")
    mod_d = DiffNGTDM(low_bound=0, high_bound=1, Ng=Ng,
                      window_size=3, alpha=ALPHA, differentiable=True).to(device)
    mod_h = DiffNGTDM(low_bound=0, high_bound=1, Ng=Ng,
                      window_size=3, alpha=ALPHA, differentiable=False).to(device)
    with torch.no_grad():
        ts, tn, tgt_feat_t = mod_d(target_img)
        hs, hn, _          = mod_h(target_img)
    tgt_loss = norm_ngtdm(ts, tn)
    tgt_np   = norm_ngtdm(hs, hn)[0].cpu().numpy()
    tgt_f    = tgt_feat_t[0].cpu().numpy()

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    param = torch.randn(1, 1, IMG_SIZE, IMG_SIZE, device=device, requires_grad=True)
    with torch.no_grad():
        is_, in_, init_feat_t = mod_h(torch.sigmoid(param))
    init_np = norm_ngtdm(is_, in_)[0].cpu().numpy()
    init_f  = init_feat_t[0].cpu().numpy()

    opt = torch.optim.Adam([param], lr=LR)
    losses = []
    for step in range(N_STEPS + 1):
        opt.zero_grad()
        x = torch.sigmoid(param)
        cs, cn, _ = mod_d(x)
        loss = F.mse_loss(norm_ngtdm(cs, cn), tgt_loss.detach())
        losses.append(loss.item())
        if step < N_STEPS:
            loss.backward(); opt.step()

    with torch.no_grad():
        os_, on_, opt_feat_t = mod_h(torch.sigmoid(param))
    opt_np = norm_ngtdm(os_, on_)[0].detach().cpu().numpy()
    opt_f  = opt_feat_t[0].cpu().numpy()
    opt_img_np = torch.sigmoid(param)[0, 0].detach().cpu().numpy()

    return dict(title='NGTDM', mat_type='1d',
                xlabel='Gray level i', ylabel='Norm. s(i)',
                tgt=tgt_np, init=init_np, opt=opt_np, losses=losses,
                init_f=init_f, tgt_f=tgt_f, opt_f=opt_f, opt_img=opt_img_np, names=NGTDM_NAMES)


# ── Run ────────────────────────────────────────────────────────────────────────

print(f"Device: {device}  |  IMG_SIZE={IMG_SIZE}, Ng={Ng}, alpha={ALPHA}, steps={N_STEPS}")
results = []
for runner in [run_hist, run_glcm, run_glrlm, run_gldm, run_ngtdm]:
    res = runner()
    results.append(res)
    print(f"    final loss: {res['losses'][-1]:.10f}")

# ── Plot ───────────────────────────────────────────────────────────────────────
# Layout: 5 rows × 4 columns
#   Col 0 (narrow) : target image — family name as ylabel
#   Col 1 (wide)   : combined matrix [Target | Initial | Optimized], no text labels
#   Col 2 (narrow) : loss curve (log scale, ylabel on top)
#   Col 3 (wide)   : feature comparison bar chart (ylabel on top)

import matplotlib.ticker as ticker

COL_TITLES = ['Target', 'Output', 'Initial  /  Optimized  /  Target', 'Loss', 'Features']


def clean_ax(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def top_ylabel(ax, text):
    """Place y-axis label as horizontal text above the axis (no space taken)."""
    ax.set_ylabel('')
    ax.text(0, 1.02, text, transform=ax.transAxes,
            fontsize=FS_LABEL, ha='left', va='bottom', rotation=0)


# Figure dimensions: image panel (col 0) and each of the 3 matrix sub-panels (col 1)
# are all the same square size (_sq × _sq in physical inches).
# COL_W[1] = 3 × _sq  so each sub-panel == image in width and height.
# Constraint: _sq = ROW_H × FIG_H / FIG_W
FIG_W, FIG_H = 15.5, 11.0
fig = plt.figure(figsize=(FIG_W, FIG_H))

# ── Manual per-column and per-row gap control ──────────────────────────────────
L_MARGIN = 0.10
B_MARGIN = 0.10
T_MARGIN = 0.10

N_ROWS    = 5
_gap_mult = 0.65   # ROW_GAP = _gap_mult * ROW_H
ROW_H     = 0.80 / (N_ROWS + (N_ROWS - 1) * _gap_mult)
ROW_GAP   = _gap_mult * ROW_H

# _sq: one square cell side in figure-x fraction  (same physical size for image and each sub-panel)
# Physical: _sq × FIG_W = ROW_H × FIG_H  →  each sub-panel is square and == image
_sq       = ROW_H * FIG_H / FIG_W
COL_GAP   = [0.018, 0.025, 0.035, 0.035]   # gap right of cols 0, 1, 2, 3
_loss_w   = 0.085                           # loss column width (wider, not squeezed)
_fixed    = L_MARGIN + _sq + COL_GAP[0] + _sq + COL_GAP[1] + 3*_sq + COL_GAP[2] + _loss_w + COL_GAP[3]
COL_W     = [_sq, _sq, 3.5*_sq, _loss_w, 1.0 - _fixed - 0.02]  # col 4 gets remaining space

# Compute left edges of each column
col_lefts = [L_MARGIN]
for w, g in zip(COL_W[:-1], COL_GAP):
    col_lefts.append(col_lefts[-1] + w + g)

# Compute bottom edges of each row (row 0 = top)
row_bottoms = [(1 - T_MARGIN) - (r + 1) * ROW_H - r * ROW_GAP for r in range(N_ROWS)]

def make_axes(col, rows=range(5)):
    return [fig.add_axes([col_lefts[col], row_bottoms[r], COL_W[col], ROW_H])
            for r in rows]

axes_img  = make_axes(0)
axes_out  = make_axes(1)
axes_mat  = make_axes(2)
axes_loss = make_axes(3)
axes_feat = make_axes(4)

# Column headers on row 0 only
for ax, hdr in zip([axes_img[0], axes_out[0], axes_mat[0], axes_loss[0], axes_feat[0]], COL_TITLES):
    t = ax.set_title(hdr, fontsize=FS_COL, fontweight='bold', pad=24)
    apply_outline(t)

for row, res in enumerate(results):
    tgt      = res['tgt']
    init     = res['init']
    opt      = res['opt']
    mat_type = res['mat_type']
    xlabel   = res['xlabel']
    ylabel   = res['ylabel']
    title    = res['title']
    names    = res['names']
    init_f   = res['init_f']
    tgt_f    = res['tgt_f']
    opt_f    = res['opt_f']
    opt_img  = res['opt_img']
    losses   = res['losses']

    vmax = max(tgt.max(), init.max(), opt.max()) * 1.05

    # ── Col 0: Target image — family name as ylabel ───────────────────────────
    ax = axes_img[row]
    ax.imshow(ref_img_np, cmap='gray', vmin=0, vmax=1, aspect='equal')
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    lbl = ax.set_ylabel(title, fontsize=FS_ROW, fontweight='bold', labelpad=16,
                        rotation=90, va='center')
    apply_outline(lbl)

    # ── Col 1: Optimized output image ─────────────────────────────────────────
    ax = axes_out[row]
    ax.imshow(opt_img, cmap='gray', vmin=0, vmax=1, aspect='equal')
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)

    # ── Col 2: Combined matrix panel (no in-panel text labels) ───────────────
    ax = axes_mat[row]
    if mat_type == '2d':
        h  = tgt.shape[0]          # rows = Ng (always 8)
        nc = min(tgt.shape[1], h)  # crop columns to Ng so every panel is h×h (square)
        t_ = tgt[:, :nc];  i_ = init[:, :nc];  o_ = opt[:, :nc]
        sep = np.full((h, 1), np.nan)
        composite = np.hstack([i_, sep, o_, sep, t_])
        im = ax.imshow(composite, aspect='auto', cmap=CMAP_MAT,
                       vmin=0, vmax=vmax, origin='lower', interpolation='nearest')
        # x-ticks on first sub-panel, 1-indexed
        xtick_pos = np.linspace(0, nc - 1, min(5, nc), dtype=int)
        ax.set_xticks(xtick_pos)
        ax.set_xticklabels([str(v + 1) for v in xtick_pos], fontsize=FS_TICK)
        # y-ticks: gray level i, 1-indexed
        ytick_pos = np.linspace(0, h - 1, min(4, h), dtype=int)
        ax.set_yticks(ytick_pos)
        ax.set_yticklabels([str(v + 1) for v in ytick_pos], fontsize=FS_TICK)
        ax.tick_params(labelsize=FS_TICK, axis='x', pad=1)
        ax.set_xlabel(xlabel, fontsize=FS_LABEL, labelpad=2)
        top_ylabel(ax, ylabel)
        # Horizontal colorbar above the last (target) sub-panel, same width
        total_cols = 3 * nc + 2
        cbar_left  = (2 * nc + 2) / total_cols
        cbar_width = nc / total_cols
        cax = ax.inset_axes([cbar_left, 1.02, cbar_width, 0.06])
        cb  = fig.colorbar(im, cax=cax, orientation='horizontal')
        cb.ax.xaxis.set_ticks_position('top')
        cb.ax.tick_params(labelsize=FS_TICK - 1, pad=1, length=2, width=0.4)
        cb.outline.set_linewidth(0.4)
        cb.locator = ticker.MaxNLocator(nbins=3)
        cb.update_ticks()
    else:
        Ng_local = len(tgt)
        x_pos = np.arange(Ng_local)
        w = 0.26
        ax.bar(x_pos - w, init, w, color=C_INIT,   alpha=0.85, label='Initial',   linewidth=0)
        ax.bar(x_pos,     opt,  w, color=C_OPT,    alpha=0.85, label='Optimized', linewidth=0)
        ax.bar(x_pos + w, tgt,  w, color=C_TARGET, alpha=0.85, label='Target',    linewidth=0)
        ax.set_xlim(-0.6, Ng_local - 0.4)
        ax.set_ylim(0, vmax * 1.15)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_pos, fontsize=FS_TICK)
        ax.tick_params(labelsize=FS_TICK)
        ax.set_xlabel(xlabel, fontsize=FS_LABEL)
        top_ylabel(ax, ylabel)
        if row == 0:
            ax.legend(fontsize=FS_LEG, loc='upper right', frameon=False,
                      handlelength=0.9, handletextpad=0.3, labelspacing=0.2,
                      borderpad=0)
    clean_ax(ax)

    # ── Col 2: Loss curve ─────────────────────────────────────────────────────
    ax = axes_loss[row]
    ax.plot(losses, color='#1a2a3a', linewidth=0.9)
    ax.set_yscale('log')
    ax.set_xlabel('Step', fontsize=FS_LABEL)
    if row == 0:
        top_ylabel(ax, 'MSE loss')
    ax.tick_params(labelsize=FS_TICK)
    if row == 3:   # GLDM: show only 10^-3 and 10^-4
        ax.yaxis.set_major_locator(ticker.FixedLocator([1e-4, 1e-3]))
    else:
        ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1.0,), numticks=6))
    # Clean 10^n labels only — suppresses "5×10^n" style entries
    ax.yaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, _: f'$10^{{{int(round(np.log10(x)))}}}$' if x > 0 else '')
    )
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.grid(axis='y', linewidth=0.3, alpha=0.35, linestyle='--')
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=3, integer=True))
    clean_ax(ax)

    # ── Col 3: Feature comparison ─────────────────────────────────────────────
    ax = axes_feat[row]
    scale  = np.abs(tgt_f) + 1e-6
    i_norm = np.clip(init_f / scale, -2, 2)
    t_norm = np.sign(tgt_f)
    o_norm = np.clip(opt_f  / scale, -2, 2)
    x_pos  = np.arange(len(names))
    w      = 0.24
    ax.bar(x_pos - w, i_norm, w, label='Initial',   color=C_INIT,   alpha=0.85, linewidth=0)
    ax.bar(x_pos,     o_norm, w, label='Optimized', color=C_OPT,    alpha=0.85, linewidth=0)
    ax.bar(x_pos + w, t_norm, w, label='Target',    color=C_TARGET, alpha=0.85, linewidth=0)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(names, rotation=60, ha='right',
                       fontsize=FS_FEAT, rotation_mode='anchor')
    if row == 0:
        top_ylabel(ax, 'Norm. value')
        ax.legend(fontsize=FS_FEAT_LEG, loc='upper right', frameon=False,
                  ncol=3, handlelength=0.8, handletextpad=0.3,
                  columnspacing=0.5, borderpad=0)
    ax.axhline(0, color='#444444', linewidth=0.4)
    ax.tick_params(axis='y', labelsize=FS_TICK)
    ax.tick_params(axis='x', pad=1)
    clean_ax(ax)

fig.savefig(OUT_PATH, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"\nSaved: {OUT_PATH}")
