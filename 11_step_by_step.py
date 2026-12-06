"""Step 11: see EVERY step of whiten-split-recolour on one slice (no training, a few seconds, no GPU).

Saves one picture per step in <outputs>/steps/ and one overview sheet:
  step01_input            the noisy slice
  step02_body_mask        how the body mask is built (4 small pictures + the final mask)
  step03_flat_patches     the 64x64 flat patches used to measure the noise
  step04_nps              the measured noise power spectrum (NPS)
  step05_filter           the whitening filter G(f)
  step06_whitened         the whitened slice next to the original (zoomed)
  step07_split            the two sub-images made by the 2x2 split (zoomed)
  step08_recolour         the two sub-images after recolouring (zoomed)
  step09_correlation      noise correlation between the two sub-images, before and after
  overview                all of the above on one sheet

Usage (from the code folder; the cache from step 1 must exist):
  python 11_step_by_step.py --kernel B30 --patient L096
  python 11_step_by_step.py --kernel B30 --patient L096 --slice 300
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import Rectangle
from scipy import ndimage as ndi
import torch

import config as C
from data_io import load_patient, select_slices
from nps_whitening import (estimate_gain_zero_shot, make_view_fn, flat_patches, radial_nps, low_freq_index, chosen_eps)
from f2n_import import Downsampler

ap = argparse.ArgumentParser()
ap.add_argument("--kernel", default="B30", choices=list(C.KERNEL_DIRS))
ap.add_argument("--patient", default="L096")
ap.add_argument("--slice", type=int, default=None)
ap.add_argument("--eps", type=float, default=None)
ap.add_argument("--out", default=None)
a = ap.parse_args()
dst = Path(a.out) if a.out else C.OUT / "steps"
dst.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9})
LO, HI = C.SSIM_WINDOW

fd, qd, meta = load_patient(a.kernel, a.patient)
idx = select_slices(meta["n_slices"])
s = a.slice if a.slice is not None else idx[len(idx) // 2]
F_, Q_ = fd[s], qd[s]
N_ = Q_ - F_
H, W = Q_.shape
files = []

def save(fig, name):
    p = dst / f"{name}.png"
    fig.savefig(p, dpi=170, bbox_inches="tight"); fig.savefig(dst / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig); files.append(p); print("saved", p.name)

def auto(img):
    """display window centred on the picture itself (whitening removes the slow brightness, so a fixed HU window shows black)"""
    c, w = float(np.median(img)), 3.0 * float(np.std(img))
    return c - w, c + w

def gray(ax, img, title, lo=LO, hi=HI):
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi); ax.set_title(title, fontsize=9); ax.axis("off")

# ---------------------------------------------------------------- step 1: input
fig, ax = plt.subplots(figsize=(4.6, 4.6)); gray(ax, Q_, f"Step 1: noisy input slice\n({a.kernel}, {a.patient}, slice {s}, quarter dose)")
save(fig, "step01_input")

# ---------------------------------------------------------------- step 2: body mask (same recipe as nps_whitening.body_mask)
thr, erode = -500.0, 10
m1 = ndi.gaussian_filter(Q_, 2) > thr
lab, n = ndi.label(m1)
m2 = lab == (np.argmax(ndi.sum(m1, lab, range(1, n + 1))) + 1)
m3 = ndi.binary_fill_holes(m2)
m4 = ndi.binary_erosion(m3, iterations=erode)
fig, ax = plt.subplots(1, 5, figsize=(14, 3.2))
for a_, im, t in zip(ax, (m1, m2, m3, m4),
                     ("a) blur, then keep pixels\nabove -500 HU", "b) keep only the\nbiggest white region",
                      "c) fill the holes\n(lungs, gas)", "d) shrink by 10 pixels\n= the body mask")):
    a_.imshow(im, cmap="gray"); a_.set_title(t, fontsize=9); a_.axis("off")
ov = np.dstack([np.clip((Q_ - LO) / (HI - LO), 0, 1)] * 3); ov[m4] = 0.55 * ov[m4] + 0.45 * np.array([1.0, 0.1, 0.1])
ax[4].imshow(ov); ax[4].set_title("e) mask (red) on the slice", fontsize=9); ax[4].axis("off")
fig.suptitle("Step 2: find the body (we measure noise only inside the red area)", y=1.04)
save(fig, "step02_body_mask")
mask = m4

# ---------------------------------------------------------------- step 3: flat patches
eps = a.eps if a.eps is not None else chosen_eps(a.kernel)
est = estimate_gain_zero_shot(Q_, eps=eps)
corners = flat_patches(Q_, mask)
if len(corners) < 3:
    corners = flat_patches(Q_, mask, step=C.NPS_PATCH // 4, keep=1.0)
P = C.NPS_PATCH
fig, ax = plt.subplots(figsize=(5.2, 5.2)); gray(ax, Q_, f"Step 3: {len(corners)} flat patches ({P}x{P} pixels)\nsoft tissue only, flattest 40%")
for k, (i, j) in enumerate(corners):
    ax.add_patch(Rectangle((j, i), P, P, fill=False, ec="#ffcc00", lw=1.4)); ax.text(j + 3, i + 12, str(k + 1), color="#ffcc00", fontsize=7)
save(fig, "step03_flat_patches")

# ---------------------------------------------------------------- step 4: NPS
fc, prof = radial_nps(Q_, corners, detrend_sigma=C.NPS_DETREND_SIGMA)
fig, ax = plt.subplots(figsize=(5.2, 3.8)); ax.semilogy(fc, prof, color="#d62728", lw=2)
ax.set_xlabel("spatial frequency (cycles per pixel):  low = slow changes, high = fine grain"); ax.set_ylabel("noise power")
ax.set_title("Step 4: noise power spectrum (NPS) measured from the patches\nnot flat = the noise is correlated between neighbouring pixels")
save(fig, "step04_nps")

# ---------------------------------------------------------------- step 5: filter
G = est["G"]
fx = np.fft.fftshift(np.fft.fftfreq(W)); gx = np.fft.fftshift(G[0, :])
fig, ax = plt.subplots(figsize=(5.2, 3.8)); ax.semilogy(fx, gx, color="#1f77b4", lw=2)
ax.axhline(1, color="#8c8c8c", ls=":"); ax.set_xlabel("spatial frequency (cycles per pixel)"); ax.set_ylabel("filter gain G")
ax.set_title(f"Step 5: whitening filter  G = 1 / sqrt(NPS + {eps})\nweak where the noise is strong, strong where the noise is weak")
save(fig, "step05_filter")

# ---------------------------------------------------------------- steps 6-8: whiten, split, recolour (same maths as make_view_fn)
y = torch.from_numpy(Q_.astype(np.float32))[None, None]
Gt = torch.from_numpy(G)
ir, ic = low_freq_index(H), low_freq_index(W)
Ginv_half = torch.from_numpy((1.0 / G[np.ix_(ir, ic)]).astype(np.float32))
mu = y.mean(dim=(-2, -1), keepdim=True)
z = torch.fft.ifft2(torch.fft.fft2(y - mu) * Gt).real + mu
g1, g2 = Downsampler(z)
recol = []
for g in (g1, g2):
    mg = g.mean(dim=(-2, -1), keepdim=True)
    recol.append(torch.fft.ifft2(torch.fft.fft2(g - mg) * Ginv_half).real + mg)
# sanity check: the explicit steps must equal the function the real method uses
yn = torch.from_numpy(((Q_ - C.HU_MIN) / (C.HU_MAX - C.HU_MIN)).astype(np.float32))[None, None]
ref1, _ = make_view_fn(G, "cpu")(yn)
mine1 = (recol[0] - C.HU_MIN) / (C.HU_MAX - C.HU_MIN)
assert torch.allclose(ref1, mine1, atol=1e-4), "step-by-step result differs from make_view_fn"

# zoom window: 128x128 around the first flat patch
ci, cj = corners[0]; z0, z1 = max(0, ci - 32), max(0, cj - 32); zs = 128
def crop(x, f=1):
    return x[z0 // f:(z0 + zs) // f, z1 // f:(z1 + zs) // f]

fig, ax = plt.subplots(1, 2, figsize=(8, 4.2))
zw = crop(z.squeeze().numpy()); gray(ax[0], crop(Q_), "original (zoom)")
gray(ax[1], zw, "whitened (zoom)\nbrightness re-centred for display; slow changes are suppressed", *auto(zw))
fig.suptitle("Step 6: whiten (multiply the spectrum by G)", y=1.0); save(fig, "step06_whitened")

fig, ax = plt.subplots(1, 2, figsize=(8, 4.2))
s1, s2 = crop(g1.squeeze().numpy(), 2), crop(g2.squeeze().numpy(), 2)
gray(ax[0], s1, "sub-image 1 (brightness re-centred)", *auto(s1)); gray(ax[1], s2, "sub-image 2 (brightness re-centred)", *auto(s2))
fig.suptitle("Step 7: split the whitened slice (every 2x2 block feeds the two sub-images, half size)", y=1.0); save(fig, "step07_split")

fig, ax = plt.subplots(1, 2, figsize=(8, 4.2))
gray(ax[0], crop(recol[0].squeeze().numpy(), 2), "sub-image 1, recoloured"); gray(ax[1], crop(recol[1].squeeze().numpy(), 2), "sub-image 2, recoloured")
fig.suptitle("Step 8: recolour (divide by G): the image looks natural again, the noise stays uncorrelated", y=1.0); save(fig, "step08_recolour")

# ---------------------------------------------------------------- step 9: correlation before / after (noise = QD - FD)
mh = mask[::2, ::2]
nt = torch.from_numpy((N_ / (C.HU_MAX - C.HU_MIN)).astype(np.float32))[None, None]
def pair(v1, v2):
    x, y_ = v1.squeeze().numpy()[mh], v2.squeeze().numpy()[mh]
    return float(np.corrcoef(x, y_)[0, 1]), x, y_
rb, xb, yb = pair(*Downsampler(nt))
ra, xa, ya = pair(*make_view_fn(G, "cpu")(nt))
lim = float(np.percentile(np.abs(np.concatenate([xb, yb, xa, ya])), 99.5)); rng = np.random.default_rng(0)
fig, ax = plt.subplots(1, 2, figsize=(8.4, 4.2))
for a_, x, y_, r, t in ((ax[0], xb, yb, rb, "plain split"), (ax[1], xa, ya, ra, "whiten, split, recolour")):
    k = rng.choice(len(x), size=min(6000, len(x)), replace=False)
    a_.scatter(x[k], y_[k], s=2, alpha=0.25, color="#1f77b4"); a_.set_xlim(-lim, lim); a_.set_ylim(-lim, lim); a_.set_aspect("equal")
    a_.set_xlabel("noise in sub-image 1"); a_.set_ylabel("noise in sub-image 2"); a_.set_title(f"{t}\ncorrelation r = {r:.3f}")
fig.suptitle("Step 9: are the noises of the two sub-images independent? (noise = quarter dose - full dose)", y=1.02)
save(fig, "step09_correlation")

# ---------------------------------------------------------------- overview sheet
fig, ax = plt.subplots(3, 3, figsize=(17, 17))
for a_, p in zip(ax.ravel(), files):
    a_.imshow(mpimg.imread(p)); a_.axis("off")
fig.tight_layout(); fig.savefig(dst / "overview.png", dpi=110, bbox_inches="tight"); plt.close(fig)
(dst / "numbers.json").write_text(json.dumps(dict(kernel=a.kernel, patient=a.patient, slice=int(s), eps=eps,
        n_flat_patches=len(corners), corr_plain_split=rb, corr_whitened=ra), indent=2))
print(f"correlation: plain split r = {rb:.3f}  ->  whitened r = {ra:.3f}\nall pictures are in {dst}")
