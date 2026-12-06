"""Extra baselines for the HACER paper: ZS-N2N (single image, trained per slice), tuned BM3D, non-local means.
Put this file next to methods.py. ZS-N2N follows Mansour & Heckel (CVPR 2023); please compare it with the
official code before you report numbers (see the notes at the end of run_zsn2n)."""
import time
import numpy as np
import config as C
from data_io import to01, from01

# ---------------------------------------------------------------- BM3D with a tuned noise level
def run_bm3d_scaled(qd_hu, sigma_hu, scale):
    """BM3D with the estimated noise level multiplied by `scale` (tuned once per kernel on the validation patient)."""
    np.trapz = getattr(np, "trapz", np.trapezoid)
    import bm3d
    z = to01(qd_hu); sc = C.HU_MAX - C.HU_MIN
    return from01(bm3d.bm3d(z, sigma_psd=scale * sigma_hu / sc))

# ---------------------------------------------------------------- non-local means (CPU)
def run_nlm(qd_hu, sigma_hu, h_scale=0.8):
    from skimage.restoration import denoise_nl_means
    z = to01(qd_hu); s = sigma_hu / (C.HU_MAX - C.HU_MIN)
    out = denoise_nl_means(z, h=h_scale * s, sigma=s, patch_size=5, patch_distance=6, fast_mode=True)
    return from01(out)

# ---------------------------------------------------------------- ZS-N2N
def run_zsn2n(qd_hu, iters=3000, lr=1e-3, width=48, device=None, seed=C.SEED):
    """Zero-Shot Noise2Noise: a tiny 3-layer CNN trained on the two diagonal sub-images of ONE noisy image.
    Network: conv3x3(1->48) - LeakyReLU(0.2) - conv3x3(48->48) - LeakyReLU(0.2) - conv1x1(48->1); the output is the
    estimated noise, so the denoised image is  noisy - net(noisy).  Loss = residual loss + consistency loss.
    Adam, lr 1e-3, StepLR(1000, 0.5), 3000 iterations (settings of the original paper)."""
    import torch, torch.nn as nn, torch.nn.functional as F
    from f2n_import import Downsampler           # same diagonal 2x2 pair downsampler as ZS-N2N
    from methods import _set_seed
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    _set_seed(seed)
    net = nn.Sequential(nn.Conv2d(1, width, 3, padding=1), nn.LeakyReLU(0.2, inplace=True),
                        nn.Conv2d(width, width, 3, padding=1), nn.LeakyReLU(0.2, inplace=True),
                        nn.Conv2d(width, 1, 1)).to(device)
    y = torch.from_numpy(to01(qd_hu))[None, None].to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=1000, gamma=0.5)
    t0 = time.time()
    for _ in range(iters):
        n1, n2 = Downsampler(y)
        p1, p2 = n1 - net(n1), n2 - net(n2)
        l_res = 0.5 * (F.mse_loss(n1, p2) + F.mse_loss(n2, p1))
        d1, d2 = Downsampler(y - net(y))
        l_cons = 0.5 * (F.mse_loss(p1, d1) + F.mse_loss(p2, d2))
        loss = l_res + l_cons
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
    with torch.no_grad():
        out = (y - net(y)).squeeze().cpu().numpy()
    return from01(out), time.time() - t0
    # NOTE: check the loss against the authors' code (github link in their paper). If the official code differs,
    # copy it here; only the loss and the network matter.


# ================================================================ more classical (non-learning) baselines
# All of them use the same white-noise level estimate as BM3D_WHITE, multiplied by a scale tuned on L143.
# ---------------------------------------------------------------- total variation (Chambolle 2004)
def run_tv(qd_hu, sigma_hu, scale=1.0):
    from skimage.restoration import denoise_tv_chambolle
    z = to01(qd_hu); s = sigma_hu / (C.HU_MAX - C.HU_MIN)
    return from01(denoise_tv_chambolle(z, weight=scale * s))

# ---------------------------------------------------------------- wavelet shrinkage, BayesShrink (Chang, Yu, Vetterli 2000)
def run_wavelet(qd_hu, sigma_hu, scale=1.0):
    """BayesShrink soft thresholding, sym4, 3 levels, averaged over 16 image shifts (cycle spinning) to avoid blocky artefacts."""
    from skimage.restoration import denoise_wavelet, cycle_spin
    z = to01(qd_hu); s = scale * sigma_hu / (C.HU_MAX - C.HU_MIN)
    f = lambda im: denoise_wavelet(im, sigma=s, method="BayesShrink", mode="soft", wavelet="sym4",
                                   wavelet_levels=3, rescale_sigma=False)
    return from01(cycle_spin(z, func=f, max_shifts=3, workers=1))

# ---------------------------------------------------------------- Perona-Malik anisotropic diffusion (1990)
def run_pm(qd_hu, sigma_hu, scale=2.0, iters=15, dt=0.2):
    """Exponential conductance g = exp(-(|grad|/K)^2), K = scale * sigma, 4-neighbour explicit scheme."""
    z = to01(qd_hu).astype(np.float64); K = scale * sigma_hu / (C.HU_MAX - C.HU_MIN)
    for _ in range(iters):
        p = np.pad(z, 1, mode="edge")
        dN, dS = p[:-2, 1:-1] - z, p[2:, 1:-1] - z
        dW, dE = p[1:-1, :-2] - z, p[1:-1, 2:] - z
        g = lambda d: np.exp(-(d / K) ** 2)
        z = z + dt * (g(dN) * dN + g(dS) * dS + g(dW) * dW + g(dE) * dE)
    return from01(z.astype(np.float32))

# ---------------------------------------------------------------- WNNM (Gu, Xie, Meng, Zuo, Zhang; IJCV 2017)
def _wnnm_rows(args):
    ypad, xpad, rows, cols, P, ps, win, nsp, sig2, c, delta_unused = args
    H, W = ypad.shape
    num = np.zeros_like(ypad); den = np.zeros_like(ypad)
    R = win // 2; npx = P.shape[0]; npy = P.shape[1]
    for i in rows:
        for j in cols:
            i0, i1 = max(i - R, 0), min(i + R + 1, npx)
            j0, j1 = max(j - R, 0), min(j + R + 1, npy)
            cand = P[i0:i1, j0:j1].reshape(-1, ps * ps)
            d = ((cand - P[i, j]) ** 2).sum(1)
            k = min(nsp, len(d))
            sel = np.argpartition(d, k - 1)[:k]
            Y = cand[sel].T                                   # (ps*ps, k): similar patches as columns
            m = Y.mean(1, keepdims=True); Yc = Y - m
            U, S, Vt = np.linalg.svd(Yc, full_matrices=False)
            Cc = c * np.sqrt(k) * 2 * sig2                    # weighted shrinkage, closed form of Gu et al. (eps -> 0)
            t = S ** 2 - 4 * Cc
            Sx = np.where(t > 0, (S + np.sqrt(np.maximum(t, 0))) / 2, 0.0)
            Xh = (U * Sx) @ Vt + m
            w = 1.0 / (1.0 + (Sx > 0).sum())
            ii, jj = np.unravel_index(sel, (i1 - i0, j1 - j0))
            for q in range(k):
                a, b = i0 + ii[q], j0 + jj[q]
                num[a:a + ps, b:b + ps] += w * Xh[:, q].reshape(ps, ps)
                den[a:a + ps, b:b + ps] += w
    return num, den

def run_wnnm(qd_hu, sigma_hu, scale=1.0, iters=3, ps=6, nsp=70, win=30, step=5, delta=0.3, lam=0.54, c=2 * np.sqrt(2), n_jobs=None):
    """Weighted nuclear norm minimisation, written from the paper: block matching on a 30x30 window, 70 similar 6x6 patches,
    weighted singular-value shrinkage with weights c*sqrt(n)/(sigma_i+eps), iterative noise re-injection (delta, lam).
    Uses `iters` passes (the authors use 8) so that it fits on a CPU; check it against the official MATLAB code before quoting numbers."""
    import os
    from concurrent.futures import ProcessPoolExecutor
    from numpy.lib.stride_tricks import sliding_window_view
    y = to01(qd_hu).astype(np.float64); sig = scale * sigma_hu / (C.HU_MAX - C.HU_MIN)
    n_jobs = n_jobs or os.cpu_count() or 1
    x = y.copy()
    for it in range(iters):
        yk = x + delta * (y - x)
        sk = lam * np.sqrt(abs(sig ** 2 - np.mean((y - yk) ** 2))) if it > 0 else sig
        sig2 = sk ** 2 if it > 0 else sig ** 2
        P = sliding_window_view(yk, (ps, ps)).reshape(yk.shape[0] - ps + 1, yk.shape[1] - ps + 1, ps * ps)
        rows = list(range(0, P.shape[0], step)); cols = list(range(0, P.shape[1], step))
        if rows[-1] != P.shape[0] - 1: rows.append(P.shape[0] - 1)
        if cols[-1] != P.shape[1] - 1: cols.append(P.shape[1] - 1)
        chunks = [rows[q::n_jobs] for q in range(n_jobs)]
        jobs = [(yk, x, ch, cols, P, ps, win, nsp, sig2, c, None) for ch in chunks if ch]
        if n_jobs == 1: res = [_wnnm_rows(j) for j in jobs]
        else:
            with ProcessPoolExecutor(n_jobs) as ex: res = list(ex.map(_wnnm_rows, jobs))
        num = sum(r[0] for r in res); den = sum(r[1] for r in res)
        x = np.where(den > 0, num / np.maximum(den, 1e-12), yk)
    return from01(x.astype(np.float32))
