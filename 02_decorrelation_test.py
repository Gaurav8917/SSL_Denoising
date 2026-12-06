"""Step 2 (no training). How well does each strategy decorrelate the noise of the two training views,
and how much clean-signal mismatch does it introduce?
Noise proxy: n = QD - FD (inserted noise); signal proxy: FD. Each strategy applies to n and FD the SAME
operation it would apply to the QD image:
  none   : ZS-N2N split only            els : split + ELS (swap indices computed on the QD views)
  whiten : ours, zero-shot NPS from QD   orac: ours with the NPS of n (analysis bound, not zero-shot)
(a) Validation patient: screen whitening strengths eps (None = no whitening); choose, per kernel, the eps with the
    smallest ABSOLUTE view-noise correlation whose edge mismatch does not exceed that of ELS.
    Saved to outputs/results/whiten.json (read by steps 3-4).
(b) Test patients: report all strategies at the chosen eps, plus the full strength sweep for the trade-off figure."""
import json
import numpy as np, pandas as pd, torch
from scipy import ndimage as ndi
import config as C
from data_io import load_patient, select_slices, to01
from nps_whitening import estimate_gain_zero_shot, estimate_gain_oracle, make_view_fn, body_mask, whitening_gain
from f2n_import import Downsampler

def els_index(img):
    """ELS swap indices (same rule as the official ELS) so the swap can be replayed on another image."""
    Cc = img.shape[1]
    b = img.unfold(2, 2, 2).unfold(3, 2, 2).permute(0, 2, 3, 1, 4, 5).reshape(-1, Cc, 2, 2).permute(0, 2, 3, 1).reshape(-1, 4, Cc)
    d = ((b.unsqueeze(2) - b.unsqueeze(1)) ** 2).sum(-1).masked_fill(torch.eye(4, dtype=bool).unsqueeze(0), float("inf"))
    k = torch.argmin(d.view(d.shape[0], -1), 1)
    return k // 4, k % 4

def apply_swap(img, p, q):
    B, Cc, H, W = img.shape
    b = img.unfold(2, 2, 2).unfold(3, 2, 2).permute(0, 2, 3, 1, 4, 5).reshape(-1, Cc, 2, 2).permute(0, 2, 3, 1).reshape(-1, 4, Cc).clone()
    i = torch.arange(b.shape[0]); t = b[i, p].clone(); b[i, p] = b[i, q]; b[i, q] = t
    x = b.view(-1, 2, 2, Cc).permute(0, 3, 1, 2).view(B, H // 2, W // 2, Cc, 2, 2).permute(0, 3, 1, 4, 2, 5)
    return x.contiguous().view(B, Cc, H, W)

def slice_stats(F_, Q_, eps_list):
    N_ = Q_ - F_
    tq = torch.from_numpy(to01(Q_))[None, None]; tf = torch.from_numpy(to01(F_))[None, None]
    tn = torch.from_numpy((N_ / (C.HU_MAX - C.HU_MIN)).astype(np.float32))[None, None]
    mh = body_mask(F_, erode=20)[::2, ::2]
    g = ndi.gaussian_gradient_magnitude(ndi.gaussian_filter(F_, 1.5), 1.0)[::2, ::2]
    edge = mh & (g > np.percentile(g[mh], 90))
    def pair_stats(nv, fv):
        a, b = [t.squeeze().numpy() for t in nv]; c, d = [t.squeeze().numpy() for t in fv]
        return float(np.corrcoef(a[mh], b[mh])[0, 1]), float(np.mean((c - d)[edge] ** 2) / np.var(a[mh]))
    out = {}
    out["corr_none"], out["mis_none"] = pair_stats(Downsampler(tn), Downsampler(tf))
    q1, q2 = Downsampler(tq); (p1, r1), (p2, r2) = els_index(q1), els_index(q2)
    n1, n2 = Downsampler(tn); f1, f2 = Downsampler(tf)
    out["corr_els"], out["mis_els"] = pair_stats((apply_swap(n1, p1, r1), apply_swap(n2, p2, r2)),
                                                 (apply_swap(f1, p1, r1), apply_swap(f2, p2, r2)))
    zs = estimate_gain_zero_shot(Q_); orc = estimate_gain_oracle(Q_, F_)
    for e in eps_list:
        vf = make_view_fn(whitening_gain(zs["S"], e, C.WHITEN_GMAX), "cpu")
        out[f"corr_whiten_{e}"], out[f"mis_whiten_{e}"] = pair_stats(vf(tn), vf(tf))
        vo = make_view_fn(whitening_gain(orc["S"], e, C.WHITEN_GMAX), "cpu")
        out[f"corr_orac_{e}"], out[f"mis_orac_{e}"] = pair_stats(vo(tn), vo(tf))
    return out

# (a) select eps on the validation patient
chosen = {}
for k in C.KERNEL_DIRS:
    fd, qd, meta = load_patient(k, C.VAL_PATIENTS[0])
    rows = [slice_stats(fd[s], qd[s], C.WHITEN_EPS_GRID) for s in select_slices(meta["n_slices"], k=6)]
    v = pd.DataFrame(rows).mean()
    ok = [e for e in C.WHITEN_EPS_GRID if v[f"mis_whiten_{e}"] <= v["mis_els"]]
    pick = min(ok, key=lambda e: abs(v[f"corr_whiten_{e}"])) if ok else None
    chosen[k] = pick
    print(f"[validation {C.VAL_PATIENTS[0]}] {k}: ELS corr={v['corr_els']:.3f} mis={v['mis_els']:.3f} | "
          + " ".join(f"eps{e}: corr={v[f'corr_whiten_{e}']:.3f} mis={v[f'mis_whiten_{e}']:.3f}" for e in C.WHITEN_EPS_GRID)
          + f" -> chosen eps={pick}" + ("" if ok else "  [no eps met the ELS mismatch bound; whitening off]"))
(C.RESULTS / "whiten.json").write_text(json.dumps(chosen, indent=2))

# (b) test patients
rows = []
for k in C.KERNEL_DIRS:
    for pid in C.TEST_PATIENTS:
        fd, qd, meta = load_patient(k, pid)
        for s in select_slices(meta["n_slices"]):
            r = slice_stats(fd[s], qd[s], C.WHITEN_EPS_GRID)
            e = chosen[k]
            r.update(kernel=k, patient=pid, slice=s, eps=e, corr_whiten=r[f"corr_whiten_{e}"], mis_whiten=r[f"mis_whiten_{e}"],
                     corr_whiten_orac=r[f"corr_orac_{e}"], mis_whiten_orac=r[f"mis_orac_{e}"])
            rows.append(r)
            print(f"{k} {pid} s{s}: corr none={r['corr_none']:.3f} els={r['corr_els']:.3f} whiten={r['corr_whiten']:.3f} "
                  f"| mis none={r['mis_none']:.3f} els={r['mis_els']:.3f} whiten={r['mis_whiten']:.3f}")
df = pd.DataFrame(rows); df.to_csv(C.RESULTS / "decorrelation.csv", index=False)
print(df.drop(columns=["patient", "slice"]).groupby("kernel")[["corr_none", "corr_els", "corr_whiten", "corr_whiten_orac",
      "mis_none", "mis_els", "mis_whiten", "mis_whiten_orac"]].agg(["mean", "std"]).round(3).T)
print("saved", C.RESULTS / "decorrelation.csv", "and whiten.json:", chosen)
