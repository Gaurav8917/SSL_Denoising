"""Step 6: figures from saved outputs and CSVs only."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
from nps_whitening import body_mask, flat_patches, radial_nps

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "figure.dpi": 150})
W = 12.2 / 2.54
COL = {"QD": "#7f7f7f", "BM3D_WHITE": "#bcbd22", "BM3D_PSD": "#8c564b", "F2N": "#1f77b4",
       "F2N_NODECOR": "#aec7e8", "OURS": "#d62728", "OURS_ELS": "#ff9896", "OURS_ORACLE": "#9467bd", "FD": "#000000"}
def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(C.FIGURES / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig); print("saved", name)

df = pd.read_csv(C.RESULTS / "metrics.csv").drop_duplicates(["kernel", "patient", "slice", "method"], keep="last")

# Fig A: decorrelation of the two training views (no training)
dc = C.RESULTS / "decorrelation.csv"
if dc.exists():
    z = pd.read_csv(dc); tags = ["none", "els", "whiten", "whiten_orac"]; lab = ["split", "+ELS", "whitened", "oracle"]
    fig, ax = plt.subplots(1, 2, figsize=(W, W * 0.38))
    for i, k in enumerate(sorted(z.kernel.unique())):
        zz = z[z.kernel == k]
        ax[i].bar(lab, [zz["corr_" + t].mean() for t in tags], yerr=[zz["corr_" + t].std() for t in tags],
                  color=["#7f7f7f", "#1f77b4", "#d62728", "#9467bd"])
        ax[i].axhline(0, color="k", lw=0.5); ax[i].set_title(f"{k} (n={len(zz)})"); ax[i].set_ylabel("view-noise corr.")
    save(fig, "figA_decorrelation")

# Fig B: PSNR gain over F2N per kernel (paired)
fig, ax = plt.subplots(figsize=(W * 0.55, W * 0.38))
ks = sorted(df.kernel.unique()); meths = [m for m in ["F2N_NODECOR", "OURS", "OURS_ELS", "OURS_ORACLE", "BM3D_PSD"] if m in df.method.unique()]
for j, m in enumerate(meths):
    g = []
    for k in ks:
        p = df[df.kernel == k].pivot_table(index=["patient", "slice"], columns="method", values="psnr_W400")
        g.append((p[m] - p["F2N"]).dropna().values if {"F2N", m} <= set(p.columns) else np.array([np.nan]))
    xs = np.arange(len(ks)) + (j - len(meths) / 2) * 0.15
    ax.bar(xs, [np.nanmean(v) for v in g], width=0.15, yerr=[np.nanstd(v) for v in g], color=COL[m], label=m)
ax.axhline(0, color="k", lw=0.5); ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks)
ax.set_ylabel(r"$\Delta$PSNR$_{400}$ vs F2N (dB)"); ax.legend(fontsize=6, frameon=False)
save(fig, "figB_gain_by_kernel")

# Fig C: qualitative crops + Fig D: output NPS, using the first saved slice of each kernel
for k in ks:
    files = sorted((C.RESULTS / "denoised").glob(f"{k}_*.npz"))
    if not files:
        continue
    d = dict(np.load(files[len(files) // 2])); F_ = d["FD"].astype(np.float32)
    show = [m for m in ["FD", "QD", "BM3D_PSD", "F2N", "OURS"] if m in d]
    m = body_mask(F_); ys, xs = np.where(m); cy, cx = int(ys.mean()), int(xs.mean()); h = 80
    fig, ax = plt.subplots(2, len(show), figsize=(W, W * 0.45))
    for i, name in enumerate(show):
        im = d[name].astype(np.float32)
        ax[0, i].imshow(im[cy - h:cy + h, cx - h:cx + h], cmap="gray", vmin=-160, vmax=240); ax[0, i].set_title(name)
        if name not in ("FD",):
            ax[1, i].imshow((d["QD"].astype(np.float32) - im)[cy - h:cy + h, cx - h:cx + h], cmap="gray", vmin=-60, vmax=60)
        for a in ax[:, i]:
            a.axis("off")
    fig.suptitle(f"{k}: {files[len(files)//2].stem} (top W400/L40; bottom QD - output, $\\pm$60 HU)", fontsize=7)
    save(fig, f"figC_qualitative_{k}")
    corners = flat_patches(F_, m)
    fig, ax = plt.subplots(figsize=(W * 0.55, W * 0.4))
    for name in show:
        fc, prof = radial_nps(d[name].astype(np.float32), corners)
        ax.semilogy(fc, prof, color=COL[name], label=name, lw=1)
    ax.set_xlabel("frequency (cycles/pixel)"); ax.set_ylabel("NPS (HU$^2$, detrended)"); ax.legend(fontsize=6, frameon=False)
    ax.set_title(f"{k}, n={len(corners)} flat patches")
    save(fig, f"figD_nps_{k}")

# Fig E: retained inserted noise vs PSNR (all methods)
fig, ax = plt.subplots(1, len(ks), figsize=(W, W * 0.38), squeeze=False)
for i, k in enumerate(ks):
    for meth, g in df[df.kernel == k].groupby("method"):
        ax[0, i].errorbar(g.noise_retention.mean(), g.psnr_W400.mean(), xerr=g.noise_retention.std(), yerr=g.psnr_W400.std(),
                          fmt="o", color=COL.get(meth, "k"), label=meth, ms=3)
    ax[0, i].axhline(df[(df.kernel == k) & (df.method == "QD")].ceiling_W400.mean(), ls="--", color="k", lw=0.6)
    ax[0, i].set_xlabel("retained fraction of inserted noise"); ax[0, i].set_ylabel("PSNR$_{400}$ (dB)"); ax[0, i].set_title(k)
ax[0, -1].legend(fontsize=5, frameon=False)
save(fig, "figE_retention_vs_psnr")

# Fig F: decorrelation / signal-mismatch trade-off across whitening strengths (step 2), ELS as reference point
if dc.exists():
    z = pd.read_csv(dc)
    fig, ax = plt.subplots(1, len(z.kernel.unique()), figsize=(W, W * 0.38), squeeze=False)
    for i, k in enumerate(sorted(z.kernel.unique())):
        zz = z[z.kernel == k]
        eps = [c[len("corr_whiten_"):] for c in zz.columns if c.startswith("corr_whiten_") and c[len("corr_whiten_"):] not in ("orac",)]
        ax[0, i].plot([zz[f"mis_whiten_{e}"].mean() for e in eps], [zz[f"corr_whiten_{e}"].mean() for e in eps],
                      "o-", color=COL["OURS"], ms=3, label="whitened (eps grid)")
        for e in eps:
            ax[0, i].annotate(e, (zz[f"mis_whiten_{e}"].mean(), zz[f"corr_whiten_{e}"].mean()), fontsize=5)
        ax[0, i].plot(zz.mis_els.mean(), zz.corr_els.mean(), "s", color=COL["F2N"], label="ELS")
        ax[0, i].plot(zz.mis_none.mean(), zz.corr_none.mean(), "^", color=COL["QD"], label="split only")
        ax[0, i].set_xlabel("edge mismatch / var(n)"); ax[0, i].set_ylabel("view-noise corr."); ax[0, i].set_title(f"{k} (n={len(zz)})")
    ax[0, -1].legend(fontsize=6, frameon=False)
    save(fig, "figF_tradeoff")
