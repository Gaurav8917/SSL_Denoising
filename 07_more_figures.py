"""Step 7: additional reviewer-oriented figures, built only from saved results (+ cached slices for spectra).
G1  per-slice paired scatter OURS vs F2N (PSNR, SSIM) with win counts
G2  box plots of every metric, all methods, per kernel
G3  per-patient PSNR gain over F2N (generalisation across patients)
G4  zero-shot vs oracle noise spectrum and the resulting whitening gain (estimator validity)
G5  2D autocorrelation of the view noise: split only vs whitened (mechanism, one B30 slice)
G6  edge line profiles: FD, QD, F2N, OURS (edge preservation)
G7  lambda sensitivity (validation patient) for F2N and OURS
G8  runtime per slice by method (efficiency)
G9  distance to the PSNR ceiling per method
G10 output NPS relative to the input NPS (frequency-wise noise removal)"""
import json, warnings
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
import config as C
from nps_whitening import body_mask, flat_patches, radial_nps, estimate_gain_zero_shot, estimate_gain_oracle, chosen_eps
warnings.filterwarnings("ignore")
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6, "figure.dpi": 150})
W = 12.2 / 2.54
COL = {"QD": "#7f7f7f", "BM3D_WHITE": "#bcbd22", "BM3D_PSD": "#8c564b", "F2N": "#1f77b4", "F2N_NODECOR": "#aec7e8",
       "OURS": "#d62728", "OURS_ELS": "#ff9896", "OURS_ORACLE": "#9467bd", "FD": "#000000"}
ORDER = ["QD", "BM3D_WHITE", "BM3D_PSD", "F2N", "F2N_NODECOR", "OURS", "OURS_ELS", "OURS_ORACLE"]
def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(C.FIGURES / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig); print("saved", name)

df = pd.read_csv(C.RESULTS / "metrics.csv").drop_duplicates(["kernel", "patient", "slice", "method"], keep="last")
ks = sorted(df.kernel.unique())
meths = [m for m in ORDER if m in df.method.unique()]

# G1 paired scatter
for metric, lab in (("psnr_W400", "PSNR$_{400}$ (dB)"), ("ssim", "SSIM")):
    fig, ax = plt.subplots(1, len(ks), figsize=(W, W * 0.45), squeeze=False)
    for i, k in enumerate(ks):
        p = df[df.kernel == k].pivot_table(index=["patient", "slice"], columns="method", values=metric)
        if not {"F2N", "OURS"} <= set(p.columns):
            continue
        p = p[["F2N", "OURS"]].dropna(); a = ax[0, i]
        for pid, g in p.groupby(level=0):
            a.scatter(g["F2N"], g["OURS"], s=8, label=pid)
        lo, hi = p.values.min(), p.values.max(); a.plot([lo, hi], [lo, hi], "k--", lw=0.6)
        wins = int((p["OURS"] > p["F2N"]).sum())
        a.set_title(f"{k}: OURS better on {wins}/{len(p)} slices"); a.set_xlabel(f"F2N {lab}"); a.set_ylabel(f"OURS {lab}")
    ax[0, -1].legend(frameon=False)
    save(fig, f"G1_paired_{metric}")

# G2 box plots
mets = [("psnr_W400", "PSNR$_{400}$ (dB)"), ("ssim", "SSIM"), ("noise_retention", "retained inserted noise"),
        ("resid_lag1_corr", "residual lag-1 corr."), ("hu_bias", "HU bias"), ("out_noise_std", "output noise std (HU)")]
for k in ks:
    d = df[df.kernel == k]
    fig, axs = plt.subplots(2, 3, figsize=(W * 1.3, W * 0.8)); axs = axs.ravel()
    for a, (m, lab) in zip(axs, mets):
        data = [d[d.method == x][m].dropna().values for x in meths]
        bp = a.boxplot(data, patch_artist=True, widths=0.6, showfliers=False)
        for patch, x in zip(bp["boxes"], meths):
            patch.set_facecolor(COL[x]); patch.set_alpha(0.7)
        a.set_xticks(range(1, len(meths) + 1)); a.set_xticklabels(meths, rotation=60, ha="right", fontsize=5); a.set_title(lab)
        if m == "psnr_W400":
            a.axhline(d[d.method == "QD"].ceiling_W400.mean(), ls="--", color="k", lw=0.6)
    fig.suptitle(f"{k} (n={d[d.method == 'QD'].shape[0]} slices)"); fig.tight_layout()
    save(fig, f"G2_boxplots_{k}")

# G3 per-patient gain
fig, ax = plt.subplots(1, len(ks), figsize=(W, W * 0.4), squeeze=False)
for i, k in enumerate(ks):
    p = df[df.kernel == k].pivot_table(index=["patient", "slice"], columns="method", values="psnr_W400")
    if not {"F2N", "OURS"} <= set(p.columns):
        continue
    g = (p["OURS"] - p["F2N"]).groupby(level=0)
    ax[0, i].bar(g.mean().index, g.mean().values, yerr=g.std().values, color=COL["OURS"])
    ax[0, i].axhline(0, color="k", lw=0.5); ax[0, i].set_title(k); ax[0, i].set_ylabel(r"$\Delta$PSNR$_{400}$ OURS$-$F2N (dB)")
save(fig, "G3_gain_per_patient")

# G4 spectra and whitening gain (one representative slice per kernel, test patient)
try:
    from data_io import load_patient, select_slices
    fig, ax = plt.subplots(1, len(ks), figsize=(W, W * 0.4), squeeze=False)
    for i, k in enumerate(ks):
        fd, qd, meta = load_patient(k, C.TEST_PATIENTS[0]); s = select_slices(meta["n_slices"])[len(select_slices(meta["n_slices"])) // 2]
        z = estimate_gain_zero_shot(qd[s], eps=chosen_eps(k)); o = estimate_gain_oracle(qd[s], fd[s], eps=chosen_eps(k))
        a = ax[0, i]; a.semilogy(z["fc"], z["prof"] / z["prof"].mean(), color=COL["OURS"], label="zero-shot (QD)")
        a.semilogy(o["fc"], o["prof"] / o["prof"].mean(), "--", color=COL["OURS_ORACLE"], label="oracle (QD$-$FD)")
        f = np.fft.fftfreq(z["G"].shape[1]); half = f >= 0
        a2 = a.twinx(); a2.plot(f[half], z["G"][0, half], color="0.4", lw=0.8, label="whitening gain"); a2.set_ylabel("gain G(f)")
        a.set_title(f"{k}, eps={chosen_eps(k)}"); a.set_xlabel("cycles/pixel"); a.set_ylabel("normalised NPS"); a.legend(frameon=False, loc="lower left")
    fig.tight_layout(); save(fig, "G4_spectrum_and_gain")
except Exception as e:
    print("[skip G4]", e)

# G5 autocorrelation of view noise (B30 if available)
try:
    import torch
    from data_io import load_patient, select_slices, to01
    from nps_whitening import make_view_fn
    from f2n_import import Downsampler, ELS
    k = "B30" if "B30" in ks else ks[0]
    fd, qd, meta = load_patient(k, C.TEST_PATIENTS[0]); s = select_slices(meta["n_slices"])[len(select_slices(meta["n_slices"])) // 2]
    n = torch.from_numpy(((qd[s] - fd[s]) / (C.HU_MAX - C.HU_MIN)).astype(np.float32))[None, None]
    G = estimate_gain_zero_shot(qd[s], eps=chosen_eps(k))["G"]
    views = {"split only": Downsampler(n)[0], "whitened (ours)": make_view_fn(G, "cpu")(n)[0]}
    def acf(x, r=6):
        x = x.squeeze().numpy(); c = x.shape[0] // 2; x = x[c - 64:c + 64, c - 64:c + 64]; x = x - x.mean()
        a = np.real(np.fft.ifft2(np.abs(np.fft.fft2(x)) ** 2)); a = np.fft.fftshift(a / a.flat[0]); m = a.shape[0] // 2
        return a[m - r:m + r + 1, m - r:m + r + 1]
    fig, ax = plt.subplots(1, len(views), figsize=(W * 0.7, W * 0.33))
    for a, (name, v) in zip(ax, views.items()):
        im = a.imshow(acf(v), cmap="RdBu_r", vmin=-0.5, vmax=1); a.set_title(name); a.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.03); fig.suptitle(f"{k}: autocorrelation of one training view's noise", fontsize=7)
    save(fig, "G5_view_noise_acf")
except Exception as e:
    print("[skip G5]", e)

# G6 edge line profiles through the body centre (horizontal line, liver/fat region)
for k in ks:
    files = sorted((C.RESULTS / "denoised").glob(f"{k}_*.npz"))
    if not files:
        continue
    d = dict(np.load(files[len(files) // 2])); F_ = d["FD"].astype(np.float32)
    m = body_mask(F_); ys, xs = np.where(m); cy = int(ys.mean()); x0, x1 = xs.min() + 5, xs.max() - 5
    fig, ax = plt.subplots(figsize=(W, W * 0.35))
    for name in [x for x in ["FD", "QD", "F2N", "OURS", "BM3D_PSD"] if x in d]:
        prof = ndi.uniform_filter1d(d[name].astype(np.float32)[cy - 1:cy + 2, x0:x1].mean(0), 1)
        ax.plot(np.arange(x0, x1), prof, color=COL[name], lw=0.8 if name != "FD" else 1.2, label=name)
    ax.set_ylim(-200, 300); ax.set_xlabel("x (pixels)"); ax.set_ylabel("HU"); ax.legend(frameon=False, ncol=5)
    ax.set_title(f"{k}: line profile at row {cy} ({files[len(files)//2].stem})")
    save(fig, f"G6_line_profile_{k}")

# G7 lambda sensitivity
lf = C.RESULTS / "lambda_search.json"
if lf.exists():
    L = json.loads(lf.read_text()); fig, ax = plt.subplots(figsize=(W * 0.55, W * 0.4))
    for key, sc in L.items():
        lam = sorted(float(x) for x in sc); ax.plot(lam, [sc[str(x)] if str(x) in sc else sc[f"{x}"] for x in lam], "o-", ms=3,
                                                    color=COL["OURS"] if "OURS" in key else COL["F2N"], ls="-" if "B30" in key else "--", label=key)
    ax.set_xlabel(r"$\lambda$"); ax.set_ylabel(f"PSNR$_{{400}}$ on {C.VAL_PATIENTS[0]} (dB)"); ax.legend(frameon=False)
    save(fig, "G7_lambda_sensitivity")

# G8 runtime
fig, ax = plt.subplots(figsize=(W * 0.55, W * 0.4))
rt = df[df.method != "QD"].groupby("method").seconds.agg(["mean", "std"]).reindex([m for m in meths if m != "QD"])
ax.bar(rt.index, rt["mean"], yerr=rt["std"], color=[COL[m] for m in rt.index]); ax.set_ylabel("seconds per slice")
ax.set_xticks(range(len(rt))); ax.set_xticklabels(rt.index, rotation=60, ha="right", fontsize=6)
save(fig, "G8_runtime")

# G9 distance to ceiling
fig, ax = plt.subplots(figsize=(W * 0.6, W * 0.4))
for j, k in enumerate(ks):
    d = df[df.kernel == k]; gap = [(d[d.method == m].ceiling_W400 - d[d.method == m].psnr_W400).mean() for m in meths]
    ax.bar(np.arange(len(meths)) + j * 0.4 - 0.2, gap, width=0.4, label=k, alpha=0.8)
ax.axhline(0, color="k", lw=0.5); ax.set_xticks(range(len(meths))); ax.set_xticklabels(meths, rotation=60, ha="right", fontsize=6)
ax.set_ylabel("ceiling $-$ PSNR$_{400}$ (dB)"); ax.legend(frameon=False)
save(fig, "G9_distance_to_ceiling")

# G10 output NPS relative to input NPS
for k in ks:
    files = sorted((C.RESULTS / "denoised").glob(f"{k}_*.npz"))
    if not files:
        continue
    acc = {}
    for fpath in files:
        d = dict(np.load(fpath)); F_ = d["FD"].astype(np.float32); m = body_mask(F_); corners = flat_patches(F_, m)
        if len(corners) < 3:
            continue
        fq, pq = radial_nps(d["QD"].astype(np.float32), corners)
        for name in [x for x in meths if x in d and x != "QD"]:
            fo, po = radial_nps(d[name].astype(np.float32), corners)
            acc.setdefault(name, []).append(po / pq)
    fig, ax = plt.subplots(figsize=(W * 0.6, W * 0.4))
    for name, v in acc.items():
        v = np.array(v); ax.semilogy(fq, v.mean(0), color=COL[name], label=name, lw=1)
    ax.axhline(1, color="k", lw=0.5); ax.set_xlabel("cycles/pixel"); ax.set_ylabel("NPS$_{out}$ / NPS$_{QD}$")
    ax.set_title(f"{k}, averaged over {len(files)} slices"); ax.legend(frameon=False, ncol=2)
    save(fig, f"G10_nps_ratio_{k}")
print("done")
