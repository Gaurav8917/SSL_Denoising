"""Step 9: paper-ready figures and tables for HACER (LNCS, 12.2 cm text width).
Reads only saved results (metrics.csv, decorrelation.csv, denoised/*.npz). No training.
Usage:  python 09_paper_assets.py <outputs_dir> <dest_dir>
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

OUT = sys.argv[1] if len(sys.argv) > 1 else "outputs"
DST = sys.argv[2] if len(sys.argv) > 2 else "paper_assets"
os.makedirs(DST, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "font.family": "DejaVu Sans"})
W = 12.2 / 2.54  # LNCS text width in inches
C = {"split": "#8c8c8c", "ELS": "#1f77b4", "white": "#d62728", "orac": "#9467bd"}
PAT = {"L096": "#1f77b4", "L109": "#ff7f0e", "L506": "#2ca02c"}

m = pd.read_csv(os.path.join(OUT, "results", "metrics.csv"))
dc = pd.read_csv(os.path.join(OUT, "results", "decorrelation.csv"))


def save(fig, name):
    fig.savefig(os.path.join(DST, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(DST, name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# ---------- Fig: view-noise decorrelation (correlation and median edge mismatch) ----------
fig, ax = plt.subplots(1, 2, figsize=(W, 1.9))
keys = [("corr_none", "mis_none", "split", "split only"), ("corr_els", "mis_els", "ELS", "+ ELS"),
        ("corr_whiten", "mis_whiten", "white", "whitened (ours)")]
x = np.arange(2); w = 0.26
for i, (ck, mk, col, lab) in enumerate(keys):
    cm = [dc[dc.kernel == k][ck].mean() for k in ("B30", "D45")]
    cs = [dc[dc.kernel == k][ck].std() for k in ("B30", "D45")]
    mm = [dc[dc.kernel == k][mk].median() for k in ("B30", "D45")]
    ax[0].bar(x + (i - 1) * w, cm, w, yerr=cs, color=C[col], label=lab, capsize=2)
    ax[1].bar(x + (i - 1) * w, mm, w, color=C[col], label=lab)
for a, t in zip(ax, ("(a) noise correlation between views", "(b) edge mismatch / var$(n)$, median")):
    a.set_xticks(x); a.set_xticklabels(["B30", "D45"]); a.set_title(t); a.axhline(0, color="k", lw=0.5)
ax[0].set_ylabel("correlation"); ax[1].set_ylabel("ratio")
ax[0].legend(frameon=False, loc="upper right")
fig.tight_layout()
save(fig, "fig_decorrelation")

# ---------- Fig: paired PSNR scatter, OURS vs F2N ----------
fig, ax = plt.subplots(1, 2, figsize=(W, 2.6))
for a, k in zip(ax, ("B30", "D45")):
    s = m[m.kernel == k].pivot_table(index=["patient", "slice"], columns="method",
                                     values=["psnr_W400", "noise_retention"])
    f2n, ours = s["psnr_W400"]["F2N"], s["psnr_W400"]["OURS"]
    coll = (s["noise_retention"]["F2N"] < 0.4) & (k == "B30")
    for p in PAT:
        idx = f2n.index.get_level_values(0) == p
        a.scatter(f2n[idx & ~coll.values], ours[idx & ~coll.values], s=9, color=PAT[p], label=p)
        a.scatter(f2n[idx & coll.values], ours[idx & coll.values], s=12, marker="^",
                  facecolors="none", edgecolors=PAT[p])
    lo, hi = min(f2n.min(), ours.min()) - 0.3, max(f2n.max(), ours.max()) + 0.3
    a.plot([lo, hi], [lo, hi], "k--", lw=0.6); a.set_xlim(lo, hi); a.set_ylim(lo, hi)
    d = ours - f2n
    a.set_title(f"{k}: mean gain {d.mean():+.3f} dB\nOurs better on {(d > 0).sum()}/{len(d)} slices")
    a.set_xlabel("F2N PSNR$_{400}$ (dB)"); a.set_aspect("equal")
ax[0].set_ylabel("Ours PSNR$_{400}$ (dB)")
ax[0].scatter([], [], s=12, marker="^", facecolors="none", edgecolors="k", label="F2N collapse")
ax[0].legend(frameon=False, loc="lower right", handletextpad=0.2, fontsize=6)
fig.tight_layout()
save(fig, "fig_paired_psnr")

# ---------- Fig: failure case of F2N (B30, L506 slice 221) ----------
d = np.load(os.path.join(OUT, "results", "denoised", "B30_L506_0221.npz"))
a = {k: d[k].astype(np.float32) for k in d.files}
row = m[(m.kernel == "B30") & (m.patient == "L506") & (m.slice == 221)].set_index("method")
r0, r1, c0, c1 = 150, 410, 90, 420  # crop around the pelvis
cols = ["FD", "QD", "BM3D_WHITE", "F2N", "OURS"]
names = {"FD": "FD (reference)", "QD": "QD (input)", "BM3D_WHITE": "BM3D", "F2N": "F2N", "OURS": "Ours"}
fig, ax = plt.subplots(2, 5, figsize=(W, 2.05))
for j, k in enumerate(cols):
    im = a[k][r0:r1, c0:c1]
    ax[0, j].imshow(im, cmap="gray", vmin=-160, vmax=240)
    t = names[k] if k == "FD" else f"{names[k]}\n{row.loc[k, 'psnr_W400']:.2f} dB"
    ax[0, j].set_title(t, fontsize=7)
    if k != "FD":
        ax[1, j].imshow((a[k] - a["FD"])[r0:r1, c0:c1], cmap="gray", vmin=-80, vmax=80)
for x_ in ax.ravel():
    x_.set_xticks([]); x_.set_yticks([])
    for s_ in x_.spines.values(): s_.set_visible(False)
ax[1, 0].text(0.5, 0.5, "error\n(output $-$ FD)\n$\\pm$80 HU", ha="center", va="center",
              transform=ax[1, 0].transAxes, fontsize=7)
fig.subplots_adjust(wspace=0.03, hspace=0.05)
save(fig, "fig_failure_case_B30_L506_s221")

# ---------- Fig: retention vs PSNR (B30) ----------
fig, ax = plt.subplots(figsize=(W * 0.75, 2.1))
lab = {"QD": "QD", "BM3D_WHITE": "BM3D", "BM3D_PSD": "BM3D (NPS)", "F2N": "F2N", "OURS": "Ours",
       "OURS_ELS": "Ours + ELS", "OURS_ORACLE": "Ours, oracle NPS"}
col = {"QD": "#8c8c8c", "BM3D_WHITE": "#bcbd22", "BM3D_PSD": "#8c564b", "F2N": "#1f77b4",
       "OURS": "#d62728", "OURS_ELS": "#ff9896", "OURS_ORACLE": "#9467bd"}
b = m[m.kernel == "B30"]
for k in lab:
    s = b[b.method == k]
    ax.errorbar(s.noise_retention.mean(), s.psnr_W400.mean(), xerr=s.noise_retention.std(),
                yerr=s.psnr_W400.std(), fmt="o", ms=3, lw=0.8, color=col[k], label=lab[k])
ax.set_xlabel("retained fraction of inserted noise"); ax.set_ylabel("PSNR$_{400}$ (dB)")
ax.set_title("B30 ($n=60$)"); ax.legend(frameon=False, fontsize=6, loc="center left", bbox_to_anchor=(1.01, 0.5))
fig.tight_layout()
save(fig, "fig_retention_psnr_B30")


# ---------- Tables ----------
def ms(x, nd=2):
    return f"{x.mean():.{nd}f}$\\pm${x.std():.{nd}f}"


def pval(x, y):
    dd = (x - y).values
    if np.allclose(dd, 0): return "--"
    p = wilcoxon(x.values, y.values).pvalue
    return "$<$0.001" if p < 1e-3 else f"{p:.3f}"


rows = [("QD", "Quarter dose (input)"), ("BM3D_WHITE", "BM3D (white)"), ("BM3D_PSD", "BM3D (estimated NPS)"),
        ("F2N", "Filter2Noise (ELS)"), ("F2N_NODECOR", "Filter2Noise, no ELS"), ("OURS", "\\textbf{Ours} (whitened views)"),
        ("OURS_ELS", "Ours + ELS"), ("OURS_ORACLE", "Ours, oracle NPS$^\\dagger$")]
L = ["\\begin{tabular}{lcccccc}", "\\toprule",
     "Method & PSNR$_{400}$ (dB) & PSNR$_{1400}$ (dB) & SSIM & Retained $n$ & HU bias & $p$ vs F2N\\\\", "\\midrule"]
for k in ("B30", "D45"):
    s = m[m.kernel == k]
    ref = s[s.method == "QD"].ceiling_W400
    L.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{k} kernel}} ($n={len(ref)}$ slices; reference level "
             f"PSNR$_{{400}}$ {ref.mean():.2f}$\\pm${ref.std():.2f} dB)}}\\\\")
    f2n = s[s.method == "F2N"].set_index(["patient", "slice"]).psnr_W400
    for meth, name in rows:
        if k == "D45" and meth in ("F2N_NODECOR", "OURS_ELS", "OURS_ORACLE"):
            continue  # identical to OURS or F2N when whitening is off
        t = s[s.method == meth]
        tt = t.set_index(["patient", "slice"]).psnr_W400
        pv = "--" if meth in ("F2N", "QD") else pval(tt, f2n.loc[tt.index])
        if k == "D45" and meth == "OURS": name += "$^\\ddagger$"
        L.append(f"{name} & {ms(t.psnr_W400)} & {ms(t.psnr_W1400)} & {ms(t.ssim, 3)} & "
                 f"{ms(t.noise_retention, 2)} & {ms(t.hu_bias, 1)} & {pv}\\\\")
    if k == "B30": L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(DST, "table_main_paper.tex"), "w").write("\n".join(L) + "\n")
print("saved table_main_paper.tex")

L = ["\\begin{tabular}{lccc}", "\\toprule",
     "Kernel & Split only & + ELS & Whitened (ours)\\\\", "\\midrule"]
for k in ("B30", "D45"):
    s = dc[dc.kernel == k]
    L.append(f"{k} ($n={len(s)}$), correlation & {ms(s.corr_none, 3)} & {ms(s.corr_els, 3)} & {ms(s.corr_whiten, 3)}\\\\")
    L.append(f"\\quad edge mismatch, median & {s.mis_none.median():.2f} & {s.mis_els.median():.2f} & {s.mis_whiten.median():.2f}\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(DST, "table_decorrelation_paper.tex"), "w").write("\n".join(L) + "\n")
print("saved table_decorrelation_paper.tex")
