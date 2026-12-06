"""Step 10: complete process for ONE slice, for a talk or demo.

  1. take one noisy (quarter-dose) slice
  2. split it into the two training sub-images and measure how correlated their NOISE is  (before)
  3. estimate the noise power spectrum (NPS) from the slice itself (zero-shot) and build the whitening filter
  4. whiten -> split -> recolour, and measure the correlation again                           (after)
  5. train the denoiser on the whitened views (our method) and denoise the slice
  6. compare the noise left in the output with the noise in the input

Output: one figure (PDF + PNG) and a small JSON with all numbers, in <out>/demo/.

The "noise" used for the correlation plots is  n = QD - FD  (the noise that was inserted by the low-dose scan).
The full-dose scan FD is used ONLY for these plots and for the scores. The method itself never sees it.

Usage (from the code folder, same environment as steps 0-9; the cache from step 1 must exist):
  python 10_single_image_demo.py                                  # B30, patient L096, middle slice, 500 epochs
  python 10_single_image_demo.py --kernel D45 --patient L109 --slice 150
  python 10_single_image_demo.py --epochs 100                      # quick check
  python 10_single_image_demo.py --no_train                        # only the correlation before / after (no GPU needed)
"""
import argparse, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
import torch

import config as C
from data_io import load_patient, select_slices, to01
from nps_whitening import (estimate_gain_zero_shot, make_view_fn, body_mask, flat_patches, radial_nps, chosen_eps)
from f2n_import import Downsampler

ap = argparse.ArgumentParser()
ap.add_argument("--kernel", default="B30", choices=list(C.KERNEL_DIRS))
ap.add_argument("--patient", default="L096")
ap.add_argument("--slice", type=int, default=None, help="slice index inside the volume (default: middle of the selected slices)")
ap.add_argument("--epochs", type=int, default=C.F2N_EPOCHS)
ap.add_argument("--eps", type=float, default=None, help="whitening strength (default: value chosen in step 2, else config)")
ap.add_argument("--lam", type=float, default=None, help="lambda (default: value from lambda.json, else config)")
ap.add_argument("--no_train", action="store_true")
ap.add_argument("--device", default=None)
ap.add_argument("--out", default=None, help="output folder (default: <outputs>/demo)")
a = ap.parse_args()

dst = __import__("pathlib").Path(a.out) if a.out else C.OUT / "demo"
dst.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ step 1: one noisy slice
fd, qd, meta = load_patient(a.kernel, a.patient)
idx = select_slices(meta["n_slices"])
s = a.slice if a.slice is not None else idx[len(idx) // 2]
F_, Q_ = fd[s], qd[s]
N_ = Q_ - F_                                           # inserted noise (only used for plots)
mask = body_mask(F_)
print(f"[1] {a.kernel} {a.patient} slice {s}: {Q_.shape}, noise std in body = {N_[mask].std():.1f} HU")

def to_t(x_hu):
    return torch.from_numpy(((x_hu - C.HU_MIN) / (C.HU_MAX - C.HU_MIN)).astype(np.float32))[None, None]

def noise_t(n_hu):                                      # noise scaled like the image, no offset
    return torch.from_numpy((n_hu / (C.HU_MAX - C.HU_MIN)).astype(np.float32))[None, None]

mh = mask[::2, ::2]                                     # views are half resolution

def view_corr(v1, v2):
    """Pearson correlation between the two sub-images' noise over the body, and the two arrays for a scatter plot."""
    x, y = v1.squeeze().numpy()[mh], v2.squeeze().numpy()[mh]
    return float(np.corrcoef(x, y)[0, 1]), x, y

# ------------------------------------------------------------------ step 2: correlation BEFORE (plain split)
n1, n2 = Downsampler(noise_t(N_))
r_before, xb, yb = view_corr(n1, n2)
print(f"[2] noise correlation between the two sub-images, plain split:  r = {r_before:.3f}")

# ------------------------------------------------------------------ step 3: zero-shot NPS and whitening filter
eps = a.eps if a.eps is not None else chosen_eps(a.kernel)
est = estimate_gain_zero_shot(Q_, eps=eps)
print(f"[3] NPS estimated from {est['n_patches']} flat patches of the noisy slice itself (no full-dose used); whitening strength eps = {eps}")

# ------------------------------------------------------------------ step 4: correlation AFTER (whiten -> split -> recolour)
view_fn = make_view_fn(est["G"], "cpu")
w1, w2 = view_fn(noise_t(N_))
r_after, xa, ya = view_corr(w1, w2)
print(f"[4] noise correlation between the two sub-images, whitened views: r = {r_after:.3f}")

res = dict(kernel=a.kernel, patient=a.patient, slice=int(s), eps=eps, n_flat_patches=int(est["n_patches"]),
           corr_plain_split=r_before, corr_whitened=r_after)

# ------------------------------------------------------------------ step 5: train on the whitened views and denoise
out = None
if not a.no_train:
    from methods import run_f2n
    from metrics import eval_context, evaluate
    lam = a.lam
    if lam is None:
        lf = C.RESULTS / "lambda.json"
        lam = json.loads(lf.read_text()).get(f"{a.kernel}_OURS", C.F2N_LAMBDA) if lf.exists() else C.F2N_LAMBDA
    print(f"[5] training the denoiser on the whitened views: {a.epochs} epochs, lambda = {lam} ...")
    out, secs = run_f2n(Q_, "whiten", lam=lam, epochs=a.epochs, G=est["G"], device=a.device)
    ctx = eval_context(F_, Q_)
    m_in, m_out = evaluate(Q_, F_, Q_, ctx), evaluate(out, F_, Q_, ctx)
    res.update(lam=lam, epochs=a.epochs, train_seconds=secs,
               psnr_W400_input=m_in["psnr_W400"], psnr_W400_output=m_out["psnr_W400"],
               ssim_input=m_in["ssim"], ssim_output=m_out["ssim"], noise_retention=m_out["noise_retention"])
    print(f"    done in {secs:.0f} s.  PSNR(W=400)  input {m_in['psnr_W400']:.2f} -> output {m_out['psnr_W400']:.2f} dB;  "
          f"SSIM {m_in['ssim']:.3f} -> {m_out['ssim']:.3f};  retained noise {m_out['noise_retention']:.3f}")

# ------------------------------------------------------------------ step 6: figure
plt.rcParams.update({"font.size": 9})
rows = 2 if out is not None else 1
fig, ax = plt.subplots(rows, 3, figsize=(11.5, 3.9 * rows), squeeze=False)
lo, hi = C.SSIM_WINDOW

def show(a_, img, title):
    a_.imshow(img, cmap="gray", vmin=lo, vmax=hi); a_.set_title(title); a_.axis("off")

def scatter(a_, x, y, r, title):
    k = np.random.default_rng(0).choice(len(x), size=min(6000, len(x)), replace=False)
    a_.scatter(x[k], y[k], s=2, alpha=0.25, color="#1f77b4")
    lim = np.percentile(np.abs(np.concatenate([x, y])), 99.5)
    a_.set_xlim(-lim, lim); a_.set_ylim(-lim, lim); a_.set_aspect("equal")
    a_.set_xlabel("noise in sub-image 1"); a_.set_ylabel("noise in sub-image 2")
    a_.set_title(f"{title}\ncorrelation r = {r:.3f}")

show(ax[0, 0], Q_, "1. Noisy input (quarter dose)")
scatter(ax[0, 1], xb, yb, r_before, "2. Plain split: noise of the two sub-images")
scatter(ax[0, 2], xa, ya, r_after, "4. After whiten-split-recolour")

if out is not None:
    show(ax[1, 0], out, f"5. Denoised (ours)   PSNR {res['psnr_W400_input']:.2f} -> {res['psnr_W400_output']:.2f} dB")
    corners = flat_patches(F_, mask)
    if len(corners) < 3:
        corners = flat_patches(F_, mask, step=C.NPS_PATCH // 4, keep=1.0)
    f_in, p_in = radial_nps(Q_ - F_, corners, detrend_sigma=0)          # noise left in the input
    f_out, p_out = radial_nps(out - F_, corners, detrend_sigma=0)       # noise left in the output
    ax[1, 1].semilogy(f_in, p_in, color="#8c8c8c", label="input noise (QD - FD)")
    ax[1, 1].semilogy(f_out, p_out, color="#d62728", label="output noise (out - FD)")
    ax[1, 1].set_xlabel("spatial frequency (cycles / pixel)"); ax[1, 1].set_ylabel("noise power")
    ax[1, 1].set_title("6. Noise power spectrum before and after"); ax[1, 1].legend(frameon=False)
    show(ax[1, 2], F_, "Full-dose reference (used only for scoring)")
fig.tight_layout()
stem = f"demo_{a.kernel}_{a.patient}_s{s}"
fig.savefig(dst / f"{stem}.pdf", bbox_inches="tight"); fig.savefig(dst / f"{stem}.png", dpi=200, bbox_inches="tight")
(dst / f"{stem}.json").write_text(json.dumps(res, indent=2))
print(f"[6] saved {dst / (stem + '.png')} (+ .pdf, .json)")
