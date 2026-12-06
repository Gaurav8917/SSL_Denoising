"""Step 5: LaTeX tables from metrics.csv and decorrelation.csv (values only from these files)."""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import config as C

ORDER = ["QD", "BM3D_WHITE", "BM3D_PSD", "F2N", "F2N_NODECOR", "OURS", "OURS_ELS", "OURS_ORACLE"]
NAMES = {"QD": "Quarter dose (input)", "BM3D_WHITE": "BM3D (white)", "BM3D_PSD": "BM3D (estimated NPS)",
         "F2N": "Filter2Noise (official, ELS)", "F2N_NODECOR": "Filter2Noise, no ELS", "OURS": "Ours (whitened views)",
         "OURS_ELS": "Ours + ELS", "OURS_ORACLE": "Ours, oracle NPS$^\\dagger$"}
COLS = [("psnr_W400", "PSNR$_{400}$", 2), ("psnr_W1400", "PSNR$_{1400}$", 2), ("ssim", "SSIM", 4),
        ("noise_retention", "Retained $n$", 3), ("resid_lag1_corr", "Resid. $\\rho_1$", 3), ("hu_bias", "HU bias", 2)]

df = pd.read_csv(C.RESULTS / "metrics.csv").drop_duplicates(["kernel", "patient", "slice", "method"], keep="last")
lines = []
for k in sorted(df.kernel.unique()):
    d = df[df.kernel == k]
    nsl = d[d.method == "QD"].shape[0]
    ceil = d[d.method == "QD"]["ceiling_W400"]
    lines.append(f"\\multicolumn{{{len(COLS) + 1}}}{{l}}{{\\textit{{{k} kernel}} ($n={nsl}$ slices; PSNR$_{{400}}$ ceiling "
                 f"{ceil.mean():.2f}$\\pm${ceil.std():.2f} dB)}}\\\\")
    ref = d[d.method == "F2N"].set_index(["patient", "slice"])
    for m in ORDER:
        dm = d[d.method == m]
        if dm.empty:
            continue
        cells = [f"{dm[c].mean():.{p}f}$\\pm${dm[c].std():.{p}f}" for c, _, p in COLS]
        star = ""
        if m.startswith("OURS") and not ref.empty:
            j = dm.set_index(["patient", "slice"]).join(ref["psnr_W400"], rsuffix="_ref", how="inner")
            if len(j) >= 6:
                p = wilcoxon(j["psnr_W400"], j["psnr_W400_ref"]).pvalue
                star = f" ({'p<0.001' if p < 1e-3 else f'p={p:.3f}'})"
        lines.append(f"{NAMES[m]}{star} & " + " & ".join(cells) + "\\\\")
    lines.append("\\midrule")
lines[-1] = "\\bottomrule"
head = ("\\begin{tabular}{l" + "c" * len(COLS) + "}\n\\toprule\nMethod & " + " & ".join(h for _, h, _ in COLS) + "\\\\\n\\midrule\n")
tex = head + "\n".join(lines) + "\n\\end{tabular}\n"
(C.TABLES / "table_main.tex").write_text(tex)
print(tex)

# Mean gain of OURS over F2N per kernel (paired), for the text
for k in sorted(df.kernel.unique()):
    d = df[df.kernel == k].pivot_table(index=["patient", "slice"], columns="method", values="psnr_W400")
    if {"OURS", "F2N"} <= set(d.columns):
        g = (d["OURS"] - d["F2N"]).dropna()
        print(f"{k}: OURS - F2N PSNR400 = {g.mean():.3f} +- {g.std():.3f} dB (n={len(g)})")

dc = C.RESULTS / "decorrelation.csv"
if dc.exists():
    z = pd.read_csv(dc)
    rows = []
    for k in sorted(z.kernel.unique()):
        zz = z[z.kernel == k]
        cells = [f"{zz['corr_' + t].mean():.3f}$\\pm${zz['corr_' + t].std():.3f}" for t in ("none", "els", "whiten", "whiten_orac")]
        mis = [f"{zz['mis_' + t].mean():.3f}" for t in ("none", "els", "whiten", "whiten_orac")]
        rows.append(f"{k} ($n={len(zz)}$) & " + " & ".join(cells) + "\\\\")
        rows.append(f"\\quad edge mismatch / var$(n)$ & " + " & ".join(mis) + "\\\\")
    t2 = ("\\begin{tabular}{lcccc}\n\\toprule\nKernel & Split only & + ELS & Whitened (ours) & Whitened, oracle$^\\dagger$\\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    (C.TABLES / "table_decorrelation.tex").write_text(t2)
    print(t2)
print("saved tables in", C.TABLES)
