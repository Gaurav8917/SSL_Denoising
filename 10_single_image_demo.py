"""Step 10: show the noise decorrelation on ONE slice (no training, runs in a few seconds, no GPU needed).

  1. take one noisy (quarter-dose) slice
  2. split it into the two training sub-images and measure how correlated their NOISE is   (before)
  3. estimate the noise power spectrum (NPS) from the slice itself (zero-shot) and build the whitening filter
  4. whiten -> split -> recolour, and measure the correlation again                            (after)

Output: one figure (PDF + PNG) and a small JSON with the numbers, in <outputs>/demo/.

The "noise" used for the plots is  n = QD - FD  (the noise inserted by the low-dose scan).
The full-dose scan FD is used ONLY to get this noise for the plots. The whitening filter is estimated from the
noisy slice alone.

Usage (from the code folder; the cache from step 1 must exist):
  python 10_single_image_demo.py                                  # B30, patient L096, middle slice
  python 10_single_image_demo.py --kernel D45 --patient L109 --slice 150
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import config as C
from data_io import load_patient, select_slices
from nps_whitening import estimate_gain_zero_shot, make_view_fn, body_mask, chosen_eps
from f2n_import import Downsampler

ap = argparse.ArgumentParser()
ap.add_argument("--kernel", default="B30", choices=list(C.KERNEL_DIRS))
ap.add_argument("--patient", default="L096")
ap.add_argument("--slice", type=int, default=None, help="slice index in the volume (default: middle of the selected slices)")
ap.add_argument("--eps", type=float, default=None, help="whitening strength (default: value chosen in step 2, else config)")
ap.add_argument("--out", default=None, help="output folder (default: <outputs>/demo)")
a = ap.parse_args()

dst = Path(a.out) if a.out else C.OUT / "demo"
dst.mkdir(parents=True, exist_ok=True)

# ---- 1. one noisy slice
fd, qd, meta = load_patient(a.kernel, a.patient)
idx = select_slices(meta["n_slices"])
s = a.slice if a.slice is not None else idx[len(idx) // 2]
F_, Q_ = fd[s], qd[s]
N_ = Q_ - F_                                           # inserted noise (only used for the plots)
mask = body_mask(F_)
mh = mask[::2, ::2]                                    # the sub-images have half the resolution
print(f"[1] {a.kernel} {a.patient} slice {s}: noise std in the body = {N_[mask].std():.1f} HU")

def noise_t(n_hu):
    return torch.from_numpy((n_hu / (C.HU_MAX - C.HU_MIN)).astype(np.float32))[None, None]

def corr(v1, v2):
    x, y = v1.squeeze().numpy()[mh], v2.squeeze().numpy()[mh]
    return float(np.corrcoef(x, y)[0, 1]), x, y

# ---- 2. correlation BEFORE (plain split into two sub-images)
n1, n2 = Downsampler(noise_t(N_))
r_before, xb, yb = corr(n1, n2)
print(f"[2] plain split: correlation between the noise of the two sub-images  r = {r_before:.3f}")

# ---- 3. zero-shot NPS and whitening filter (from the noisy slice only)
eps = a.eps if a.eps is not None else chosen_eps(a.kernel)
est = estimate_gain_zero_shot(Q_, eps=eps)
print(f"[3] NPS estimated from {est['n_patches']} flat patches of the noisy slice; whitening strength eps = {eps}")

# ---- 4. correlation AFTER (whiten -> split -> recolour)
w1, w2 = make_view_fn(est["G"], "cpu")(noise_t(N_))
r_after, xa, ya = corr(w1, w2)
print(f"[4] whitened views: correlation between the noise of the two sub-images  r = {r_after:.3f}")

# ---- figure
plt.rcParams.update({"font.size": 9})
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.8))
lo, hi = C.SSIM_WINDOW
ax[0].imshow(Q_, cmap="gray", vmin=lo, vmax=hi); ax[0].axis("off"); ax[0].set_title("Noisy input (quarter dose)")

lim = float(np.percentile(np.abs(np.concatenate([xb, yb, xa, ya])), 99.5))
rng = np.random.default_rng(0)
for a_, x, y, r, t in ((ax[1], xb, yb, r_before, "Before: plain split"),
                       (ax[2], xa, ya, r_after, "After: whiten, split, recolour")):
    k = rng.choice(len(x), size=min(6000, len(x)), replace=False)
    a_.scatter(x[k], y[k], s=2, alpha=0.25, color="#1f77b4")
    a_.set_xlim(-lim, lim); a_.set_ylim(-lim, lim); a_.set_aspect("equal")
    a_.set_xlabel("noise in sub-image 1"); a_.set_ylabel("noise in sub-image 2")
    a_.set_title(f"{t}\ncorrelation r = {r:.3f}")

fig.tight_layout()

stem = f"demo_{a.kernel}_{a.patient}_s{s}"
fig.savefig(dst / f"{stem}.pdf", bbox_inches="tight"); fig.savefig(dst / f"{stem}.png", dpi=200, bbox_inches="tight")
(dst / f"{stem}.json").write_text(json.dumps(dict(kernel=a.kernel, patient=a.patient, slice=int(s), eps=eps,
        n_flat_patches=int(est["n_patches"]), corr_plain_split=r_before, corr_whitened=r_after), indent=2))
print(f"[5] saved {dst / (stem + '.png')} (+ .pdf, .json)")
