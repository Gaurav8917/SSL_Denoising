"""Evaluation metrics. All in HU unless stated. Reference = FD (itself noisy; see PSNR ceiling)."""
import numpy as np
from scipy import ndimage as ndi
from skimage.metrics import structural_similarity
import config as C
from nps_whitening import body_mask, flat_patches, radial_nps

def eval_context(fd, qd):
    m = body_mask(fd)
    corners = flat_patches(fd, m)
    if len(corners) < 3:
        corners = flat_patches(fd, m, step=C.NPS_PATCH // 4, keep=1.0)
    n = qd - fd
    s_body = float(np.std(n[m]) / np.sqrt(3))            # sigma_FD estimate (pre-registered ceiling definition)
    ceil = {f"ceiling_W{int(w)}": float(20 * np.log10(w / s_body)) for w in C.PSNR_WIDTHS}
    return dict(mask=m, corners=corners, n=n, ceiling=ceil)

def psnr_body(x, ref, mask, width):
    return float(20 * np.log10(width / np.sqrt(np.mean((x[mask] - ref[mask]) ** 2))))

def ssim_win(x, ref):
    lo, hi = C.SSIM_WINDOW
    a = np.clip((x - lo) / (hi - lo), 0, 1); b = np.clip((ref - lo) / (hi - lo), 0, 1)
    return float(structural_similarity(a, b, data_range=1.0))

def evaluate(out, fd, qd, ctx, size=C.NPS_PATCH):
    m, corners, n = ctx["mask"], ctx["corners"], ctx["n"]
    res = {f"psnr_W{int(w)}": psnr_body(out, fd, m, w) for w in C.PSNR_WIDTHS}
    res.update(ctx["ceiling"])
    res["ssim"] = ssim_win(out, fd)
    P = lambda img: [img[i:i + size, j:j + size] for i, j in corners]
    r = qd - out
    res["resid_lag1_corr"] = float(np.mean([np.corrcoef(p[:, :-1].ravel(), p[:, 1:].ravel())[0, 1] for p in P(r)]))
    res["hu_bias"] = float(np.mean([o.mean() - f.mean() for o, f in zip(P(out), P(fd))]))
    # Retained fraction of the inserted noise: slope of (out - FD) on n = QD - FD in flat patches (QD -> 1, ideal -> 0)
    e = np.concatenate([p.ravel() for p in P(out - fd)]); nn = np.concatenate([p.ravel() for p in P(n)])
    res["noise_retention"] = float(np.cov(e, nn)[0, 1] / np.var(nn))
    fc, prof = radial_nps(out, corners, detrend_sigma=C.NPS_DETREND_SIGMA)
    res["out_noise_std"] = float(np.mean([np.std(p - ndi.gaussian_filter(p, C.NPS_DETREND_SIGMA)) for p in P(out)]))
    res["out_nps_centroid"] = float(np.sum(fc * prof) / np.sum(prof))
    return res
