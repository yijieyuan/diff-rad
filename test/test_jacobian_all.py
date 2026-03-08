"""
test_jacobian_all.py

Combined Jacobian comparison for all five DiffRad feature families.
Layout : 5 rows (one per family) x 6 cols (3 best features x [Autograd | Numerical]).
Best 3 features selected per row by lowest MSE between autograd and numerical Jacobians.
Image  : cameraman 32x32, Ng=8, alpha=10, delta=1/Ng.
Output : test/vs_numerical/all_jacobian.png
"""

import os
import sys
import torch
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from mpl_toolkits.axes_grid1 import make_axes_locatable

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from diffhist   import DiffHist
from diffglcm   import DiffGLCM
from diffglrlm  import DiffGLRLM
from diffgldm   import DiffGLDM
from diffngtdm  import DiffNGTDM

# --Config ────────────────────────────────────────────────────────────────────

IMG_SIZE = 32
Ng       = 16
ALPHA    = 10
DELTA    = 1.0 / Ng     # 0.125  (one gray-level interval)
CHUNK    = 256           # 32x32=1024 = 4x256, divides evenly
N_SHOW   = 3            # features per row (lowest MSE)
CMAP     = 'RdBu_r'
OUTLINE  = [pe.withStroke(linewidth=3, foreground='white')]

device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

IMG_PATH = os.path.join(os.path.dirname(__file__), '..', 'assets', 'cameraman.png')
OUT_DIR  = os.path.join(os.path.dirname(__file__), 'vs_numerical')
os.makedirs(OUT_DIR, exist_ok=True)

img_pil = Image.open(IMG_PATH).convert('L').resize((IMG_SIZE, IMG_SIZE))
img_np  = np.array(img_pil, dtype=np.float32) / 255.0
img_dev = torch.from_numpy(img_np).to(device).unsqueeze(0).unsqueeze(0)
img_cpu = torch.from_numpy(img_np).unsqueeze(0).unsqueeze(0)

H, W     = IMG_SIZE, IMG_SIZE
n_pixels = H * W

# --Helpers ───────────────────────────────────────────────────────────────────

def build_perturbed():
    pix_idx  = torch.arange(n_pixels)
    rows_idx = pix_idx // W
    cols_idx = pix_idx % W
    orig_v   = img_cpu[0, 0, rows_idx, cols_idx]
    ip = img_cpu.expand(n_pixels, -1, -1, -1).clone()
    im = img_cpu.expand(n_pixels, -1, -1, -1).clone()
    ip[pix_idx, 0, rows_idx, cols_idx] = (orig_v + DELTA).clamp(0.0, 1.0)
    im[pix_idx, 0, rows_idx, cols_idx] = (orig_v - DELTA).clamp(0.0, 1.0)
    return ip, im


def numerical_jacobian(fwd_fn, imgs_p, imgs_m, N_FEAT, base_np):
    """fwd_fn(batch_on_device) -> np array [batch, N_FEAT]"""
    fp = np.zeros((n_pixels, N_FEAT), dtype=np.float32)
    fm = np.zeros((n_pixels, N_FEAT), dtype=np.float32)
    for s in range(0, n_pixels, CHUNK):
        e = min(s + CHUNK, n_pixels)
        fp[s:e] = fwd_fn(imgs_p[s:e].to(device))
        fm[s:e] = fwd_fn(imgs_m[s:e].to(device))
    gray_lv  = np.clip(np.floor(img_np.flatten() * Ng).astype(int) + 1, 1, Ng)
    num_flat = (fp - fm) / (2.0 * DELTA)
    num_flat[gray_lv <= 1] = (fp[gray_lv <= 1] - base_np) / DELTA
    num_flat[gray_lv >= Ng] = (base_np - fm[gray_lv >= Ng]) / DELTA
    return num_flat.T.reshape(N_FEAT, H, W)


imgs_p, imgs_m = build_perturbed()
family_results  = []

# --First-Order ───────────────────────────────────────────────────────────────

print("--First-Order --")
fo_names = [
    'Energy', 'TotalEnergy', 'Entropy', 'Minimum', 'Pct10', 'Pct90',
    'Maximum', 'Mean', 'Median', 'IQR', 'Range', 'MAD',
    'RMAD', 'RMS', 'StdDev', 'Skewness', 'Kurtosis', 'Variance', 'Uniformity',
]
N_FO  = len(fo_names)
m_fo  = DiffHist(image_size=IMG_SIZE, low_bound=0, high_bound=1,
                 Ng=Ng, alpha=ALPHA, differentiable=True).to(device)
ag_fo = np.zeros((N_FO, H, W), dtype=np.float32)
for f in range(N_FO):
    x = img_dev.clone().requires_grad_(True)
    _, feats = m_fo(x)
    feats[0, f, 0].backward()
    if x.grad is not None:
        ag_fo[f] = x.grad[0, 0].detach().cpu().numpy()
with torch.no_grad():
    _, base = m_fo(img_dev)
base_fo = base[0, :, 0].cpu().numpy()

def fwd_fo(b):
    with torch.no_grad():
        _, f = m_fo(b)
    return f[:, :, 0].cpu().numpy()

num_fo = numerical_jacobian(fwd_fo, imgs_p, imgs_m, N_FO, base_fo)
family_results.append(('First-Order', fo_names, ag_fo, num_fo))

# --GLCM ──────────────────────────────────────────────────────────────────────

print("--GLCM --")
glcm_names = [
    'Autocorrelation', 'ClusterProminence', 'ClusterShade', 'ClusterTendency',
    'Contrast', 'Correlation', 'DifferenceAvg', 'DifferenceEntropy',
    'DifferenceVar', 'Id', 'Idm', 'Idmn', 'Idn', 'Imc1', 'Imc2',
    'InverseVariance', 'JointAverage', 'JointEnergy', 'JointEntropy',
    'MCC', 'MaxProbability', 'SumAverage', 'SumEntropy', 'SumSquares',
]
N_GLCM  = len(glcm_names)
m_glcm  = DiffGLCM(image_size=IMG_SIZE, low_bound=0, high_bound=1,
                   Ng=Ng, alpha=ALPHA, differentiable=True).to(device)
ag_glcm = np.zeros((N_GLCM, H, W), dtype=np.float32)
for f in range(N_GLCM):
    x = img_dev.clone().requires_grad_(True)
    _, feats = m_glcm(x, offset_r=0, offset_c=1)
    feats[0, f, 0].backward()
    if x.grad is not None:
        ag_glcm[f] = x.grad[0, 0].detach().cpu().numpy()
with torch.no_grad():
    _, base = m_glcm(img_dev, offset_r=0, offset_c=1)
base_glcm = base[0, :, 0].cpu().numpy()

def fwd_glcm(b):
    with torch.no_grad():
        _, f = m_glcm(b, offset_r=0, offset_c=1)
    return f[:, :, 0].cpu().numpy()

num_glcm = numerical_jacobian(fwd_glcm, imgs_p, imgs_m, N_GLCM, base_glcm)
family_results.append(('GLCM', glcm_names, ag_glcm, num_glcm))

# --GLRLM ─────────────────────────────────────────────────────────────────────

print("--GLRLM --")
glrlm_names = [
    'GLN', 'GLNN', 'GLV', 'HGLRE', 'LRE', 'LRHGLE',
    'LRLGLE', 'LGLRE', 'RunEntropy', 'RLN', 'RLNN',
    'RunPct', 'RunVar', 'SRE', 'SRHGLE', 'SRLGLE',
]
N_GLRLM    = len(glrlm_names)
m_rl_auto  = DiffGLRLM(low_bound=0, high_bound=1, Ng=Ng, Nr=IMG_SIZE,
                       alpha1=ALPHA, alpha2=ALPHA, batch_size=1,
                       differentiable=True).to(device)
m_rl_num   = DiffGLRLM(low_bound=0, high_bound=1, Ng=Ng, Nr=IMG_SIZE,
                       alpha1=ALPHA, alpha2=ALPHA, batch_size=CHUNK,
                       differentiable=True).to(device)
ag_glrlm   = np.zeros((N_GLRLM, H, W), dtype=np.float32)
for f in range(N_GLRLM):
    x = img_dev.clone().requires_grad_(True)
    _, feats = m_rl_auto(x, offset_r=0, offset_c=1)
    feats[0, f, 0].backward()
    if x.grad is not None:
        ag_glrlm[f] = x.grad[0, 0].detach().cpu().numpy()
with torch.no_grad():
    _, base = m_rl_auto(img_dev, offset_r=0, offset_c=1)
base_glrlm = base[0, :, 0].cpu().numpy()

def fwd_glrlm(b):
    with torch.no_grad():
        _, f = m_rl_num(b, offset_r=0, offset_c=1)
    return f[:, :, 0].cpu().numpy()

num_glrlm = numerical_jacobian(fwd_glrlm, imgs_p, imgs_m, N_GLRLM, base_glrlm)
family_results.append(('GLRLM', glrlm_names, ag_glrlm, num_glrlm))

# --GLDM ──────────────────────────────────────────────────────────────────────

print("--GLDM --")
gldm_names = [
    'SDE', 'LDE', 'GLN', 'DN', 'DNN', 'GLV',
    'DV', 'DE', 'LGLE', 'HGLE', 'SDLGLE', 'SDHGLE', 'LDLGLE', 'LDHGLE',
]
N_GLDM  = len(gldm_names)
m_gldm  = DiffGLDM(low_bound=0, high_bound=1, Ng=Ng,
                   alpha1=ALPHA, alpha2=ALPHA, alpha3=ALPHA,
                   differentiable=True).to(device)
ag_gldm = np.zeros((N_GLDM, H, W), dtype=np.float32)
for f in range(N_GLDM):
    x = img_dev.clone().requires_grad_(True)
    _, feats = m_gldm(x)
    feats[0, f].backward()
    if x.grad is not None:
        ag_gldm[f] = x.grad[0, 0].detach().cpu().numpy()
with torch.no_grad():
    _, base = m_gldm(img_dev)
base_gldm = base[0, :].cpu().numpy()

def fwd_gldm(b):
    with torch.no_grad():
        _, f = m_gldm(b)
    return f.cpu().numpy()

num_gldm = numerical_jacobian(fwd_gldm, imgs_p, imgs_m, N_GLDM, base_gldm)
family_results.append(('GLDM', gldm_names, ag_gldm, num_gldm))

# --NGTDM ─────────────────────────────────────────────────────────────────────

print("--NGTDM --")
ngtdm_names = ['Coarseness', 'Contrast', 'Busyness', 'Complexity', 'Strength']
N_NGTDM  = len(ngtdm_names)
m_ngtdm  = DiffNGTDM(low_bound=0, high_bound=1, Ng=Ng,
                     window_size=3, alpha=ALPHA, differentiable=True).to(device)
ag_ngtdm = np.zeros((N_NGTDM, H, W), dtype=np.float32)
for f in range(N_NGTDM):
    x = img_dev.clone().requires_grad_(True)
    _, _, feats = m_ngtdm(x)
    feats[0, f].backward()
    if x.grad is not None:
        ag_ngtdm[f] = x.grad[0, 0].detach().cpu().numpy()
with torch.no_grad():
    _, _, base = m_ngtdm(img_dev)
base_ngtdm = base[0, :].cpu().numpy()

def fwd_ngtdm(b):
    with torch.no_grad():
        _, _, f = m_ngtdm(b)
    return f.cpu().numpy()

num_ngtdm = numerical_jacobian(fwd_ngtdm, imgs_p, imgs_m, N_NGTDM, base_ngtdm)
family_results.append(('NGTDM', ngtdm_names, ag_ngtdm, num_ngtdm))

# --Feature selection per family ──────────────────────────────────────────────

def pick_features(family_name, feat_names, ag, num):
    mse = np.mean((ag - num) ** 2, axis=(1, 2))
    if family_name == 'First-Order':
        return [feat_names.index(n) for n in ('RMS', 'Variance', 'Maximum')]
    if family_name == 'GLCM':
        return [feat_names.index(n) for n in ('ClusterTendency', 'Correlation', 'Imc1')]
    if family_name == 'GLRLM':
        return [feat_names.index(n) for n in ('LRLGLE', 'SRLGLE', 'GLNN')]
    if family_name == 'GLDM':
        return [feat_names.index(n) for n in ('SDE', 'GLN', 'LGLE')]
    if family_name == 'NGTDM':
        return [feat_names.index(n) for n in ('Coarseness', 'Complexity', 'Strength')]

# --Plot ──────────────────────────────────────────────────────────────────────

print("\nRendering figure ...")

import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from mpl_toolkits.axes_grid1 import make_axes_locatable

import matplotlib.font_manager as _fm
_font_dir = os.path.join(os.path.dirname(__file__), '..', 'assets', 'fonts', 'Outfit', 'static')
for _f in os.listdir(_font_dir):
    if _f.endswith('.ttf'):
        _fm.fontManager.addfont(os.path.join(_font_dir, _f))

plt.rcParams.update({
    'font.family': 'Outfit',
    'font.size':   11,
    'axes.linewidth': 0.8,
})

fig = plt.figure(figsize=(15, 12))
outer = GridSpec(5, 3, figure=fig,
                 wspace=0.22, hspace=0.096,
                 left=0.07, right=0.99, top=0.94, bottom=0.02)

# Single global label — moved left so it stays on one row
lbl = fig.text(0.07, 0.983, 'Left: Autograd  |  Right: Numerical',
               ha='left', va='top', fontsize=13, color='#333333',
               style='italic', fontweight='normal')
lbl.set_path_effects(OUTLINE)

for row_idx, (family_name, feat_names, ag, num) in enumerate(family_results):
    top3 = pick_features(family_name, feat_names, ag, num)

    for group_idx, feat_idx in enumerate(top3):
        inner = GridSpecFromSubplotSpec(
            1, 2, subplot_spec=outer[row_idx, group_idx],
            width_ratios=[1, 1], wspace=0.0
        )
        ax_a = fig.add_subplot(inner[0, 0])
        ax_n = fig.add_subplot(inner[0, 1])

        ag_map  = ag[feat_idx]
        num_map = num[feat_idx]
        vmax = max(float(np.abs(ag_map).max()), float(np.abs(num_map).max()), 1e-10)
        kw   = dict(cmap=CMAP, vmin=-vmax, vmax=vmax,
                    interpolation='nearest', aspect='equal')

        ax_a.imshow(ag_map,  **kw)
        im = ax_n.imshow(num_map, **kw)
        ax_a.set_axis_off()
        ax_n.set_axis_off()

        # Dashed black vertical separator at the shared boundary between the two images
        ax_n.axvline(-0.5, color='black', linewidth=0.8, linestyle=(0, (3, 3)))

        # Colorbar as a simple inset in axes-fraction coords: [left, bottom, w, h].
        # left=1.04 places it 4% of ax_n's width to the right of ax_n's right edge.
        # Does NOT steal space from ax_n — both images keep equal full width.
        cax  = ax_n.inset_axes([1.04, 0.0, 0.08, 1.0])
        cbar = fig.colorbar(im, cax=cax)
        fmt    = mticker.ScalarFormatter(useMathText=True)
        fmt.set_powerlimits((0, 0))
        cbar.ax.yaxis.set_major_formatter(fmt)
        cbar.update_ticks()
        cbar.ax.tick_params(labelsize=9)
        cbar.ax.yaxis.get_offset_text().set_fontsize(9)

        # Feature name centered above the pair.
        # Use inner subplot positions to find true center of image pair,
        # excluding the colorbar that extends past ax_n's right edge.
        fname  = feat_names[feat_idx]
        pos_a  = inner[0, 0].get_position(fig)
        pos_n  = inner[0, 1].get_position(fig)
        # Colorbar takes ~10% from ax_n's right, so shift center left by half that
        # Both images now have full equal width — center is simply the midpoint
        cx = (pos_a.x0 + pos_n.x1) / 2
        # Just above the image top — proportional to the enlarged hspace gap
        ty = pos_a.y1 + 0.000
        t = fig.text(cx, ty, fname,
                     ha='center', va='bottom', fontsize=14,
                     transform=fig.transFigure)
        t.set_path_effects(OUTLINE)

        # Family name, rotated, close to leftmost image
        if group_idx == 0:
            ann = ax_a.annotate(
                family_name,
                xy=(0, 0.5), xycoords='axes fraction',
                xytext=(-30, 0), textcoords='offset points',
                fontsize=13, fontweight='bold',
                va='center', ha='center', rotation=90,
                annotation_clip=False,
            )
            ann.set_path_effects(OUTLINE)

out_path = os.path.join(OUT_DIR, 'all_jacobian.png')
fig.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"Saved: {out_path}")
plt.close(fig)
