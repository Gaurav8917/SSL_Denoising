"""Zero-shot NPS estimation and whiten-split-recolour view construction (our modification)."""
import numpy as np
from scipy import ndimage as ndi
import config as C

# ---------------------------------------------------------------- masks and flat patches
def body_mask(hu, thr=-500.0, erode=10):
    m = ndi.gaussian_filter(hu, 2) > thr
    lab, n = ndi.label(m)
    if n == 0:
        return m
    m = lab == (np.argmax(ndi.sum(m, lab, range(1, n + 1))) + 1)
    m = ndi.binary_fill_holes(m)
    return ndi.binary_erosion(m, iterations=erode) if erode > 0 else m

def flat_patches(hu_ref, mask, size=C.NPS_PATCH, step=None, hu_range=(-100, 200), keep=0.4, n_max=16):
    """Top-left corners of homogeneous soft-tissue patches, chosen on a smoothed reference image."""
    step = step or size // 2
    sm = ndi.gaussian_filter(hu_ref, 3)
    detr = hu_ref - ndi.gaussian_filter(hu_ref, 15)
    loc_std = np.sqrt(np.clip(ndi.uniform_filter(detr ** 2, size), 0, None))
    loc_mean = ndi.uniform_filter(sm, size)
    cand = []
    for i in range(0, hu_ref.shape[0] - size + 1, step):
        for j in range(0, hu_ref.shape[1] - size + 1, step):
            c = (i + size // 2, j + size // 2)
            if mask[i:i + size, j:j + size].all() and hu_range[0] <= loc_mean[c] <= hu_range[1]:
                cand.append((loc_std[c], i, j))
    if not cand:
        return []
    cand.sort()
    thr = np.quantile([c[0] for c in cand], keep)
    out, used = [], np.zeros(mask.shape, bool)
    for s, i, j in cand:
        if s <= thr and not used[i:i + size, j:j + size].any():
            out.append((i, j)); used[i:i + size, j:j + size] = True
            if len(out) >= n_max:
                break
    return out

# ---------------------------------------------------------------- NPS
def radial_nps(img, corners, size=C.NPS_PATCH, detrend_sigma=C.NPS_DETREND_SIGMA):
    """Radially averaged NPS (arbitrary units) from patches; returns (f in cycles/pixel, profile)."""
    w = np.outer(np.hanning(size), np.hanning(size)); w /= np.sqrt((w ** 2).mean())
    acc = np.zeros((size, size))
    for i, j in corners:
        p = img[i:i + size, j:j + size].astype(np.float64)
        if detrend_sigma:
            p = p - ndi.gaussian_filter(p, detrend_sigma)
        p = (p - p.mean()) * w
        acc += np.abs(np.fft.fft2(p)) ** 2
    nps = acc / max(len(corners), 1) / size ** 2
    f = np.fft.fftfreq(size)
    fy, fx = np.meshgrid(f, f, indexing="ij"); r = np.hypot(fx, fy)
    edges = np.linspace(0, 0.5 * np.sqrt(2), size // 2 + 1)
    idx = np.digitize(r.ravel(), edges) - 1
    prof = np.array([nps.ravel()[idx == k].mean() if np.any(idx == k) else np.nan for k in range(len(edges) - 1)])
    fc = 0.5 * (edges[1:] + edges[:-1])
    good = ~np.isnan(prof)
    fc, prof = fc[good], prof[good]
    if detrend_sigma:
        # undo the attenuation of the Gaussian high-pass used for detrending: |1 - exp(-2 pi^2 s^2 f^2)|^2
        h2 = (1.0 - np.exp(-2 * np.pi ** 2 * detrend_sigma ** 2 * fc ** 2)) ** 2
        ok = h2 >= 0.25
        if ok.any():
            prof = np.where(ok, prof / np.maximum(h2, 1e-6), prof[ok][0] / h2[ok][0])
    return fc, prof

def nps_on_grid(fc, prof, shape):
    """Interpolate a radial NPS onto the FFT grid of an image of the given shape (isotropic model)."""
    fy, fx = np.meshgrid(np.fft.fftfreq(shape[0]), np.fft.fftfreq(shape[1]), indexing="ij")
    r = np.hypot(fx, fy)
    S = np.interp(r, fc, prof, left=prof[0], right=prof[-1])
    return S / S.mean()

def whitening_gain(S_norm, eps=C.WHITEN_EPS, gmax=C.WHITEN_GMAX):
    if eps is None:                                   # "off": no whitening (identity)
        return np.ones_like(S_norm, dtype=np.float32)
    """Amplitude gain G(f) = (S + eps)^(-1/2), capped at gmax, with G(0) = 1 to keep the mean.
    eps sets the whitening strength: smaller eps = flatter noise spectrum but more boosted high-frequency signal."""
    G = 1.0 / np.sqrt(S_norm + eps)
    G = G / np.sqrt(np.mean(G ** 2 * S_norm))      # whitened noise keeps unit average power
    G = np.minimum(G, gmax)
    G[0, 0] = 1.0
    return G.astype(np.float32)

def estimate_gain_zero_shot(qd_hu, eps=C.WHITEN_EPS, gmax=C.WHITEN_GMAX):
    """Zero-shot: estimate the NPS from flat patches of the noisy image itself."""
    m = body_mask(qd_hu)
    corners = flat_patches(qd_hu, m)
    if len(corners) < 3:                                   # relax selection before giving up
        corners = flat_patches(qd_hu, m, step=C.NPS_PATCH // 4, keep=1.0)
    if len(corners) < 3:
        raise RuntimeError("fewer than 3 flat patches found for NPS estimation")
    fc, prof = radial_nps(qd_hu, corners, detrend_sigma=C.NPS_DETREND_SIGMA)
    S = nps_on_grid(fc, prof, qd_hu.shape)
    sigma = float(np.mean([np.std(qd_hu[i:i + C.NPS_PATCH, j:j + C.NPS_PATCH]
                           - ndi.gaussian_filter(qd_hu[i:i + C.NPS_PATCH, j:j + C.NPS_PATCH], C.NPS_DETREND_SIGMA))
                           for i, j in corners]))
    return dict(G=whitening_gain(S, eps, gmax), S=S.astype(np.float32), fc=fc, prof=prof, n_patches=len(corners), sigma_hu=sigma)

def estimate_gain_oracle(qd_hu, fd_hu, eps=C.WHITEN_EPS, gmax=C.WHITEN_GMAX):
    """Analysis only (not zero-shot): NPS of the inserted noise n = QD - FD."""
    m = body_mask(fd_hu)
    corners = flat_patches(fd_hu, m)
    if len(corners) < 3:
        corners = flat_patches(fd_hu, m, step=C.NPS_PATCH // 4, keep=1.0)
    fc, prof = radial_nps(qd_hu - fd_hu, corners, detrend_sigma=0)
    S = nps_on_grid(fc, prof, qd_hu.shape)
    return dict(G=whitening_gain(S, eps, gmax), S=S.astype(np.float32), fc=fc, prof=prof, n_patches=len(corners))

def low_freq_index(n):
    """Indices of the full-resolution FFT grid that correspond to the half-resolution grid."""
    q = n // 4
    return np.concatenate([np.arange(q), np.arange(n - q, n)])

# ---------------------------------------------------------------- torch view construction
def make_view_fn(G_full_np, device):
    """Return f(y) -> (v1, v2): whiten (full res), ZS-N2N split, recolour (half res).
    Both views receive the same linear recolouring, so their noise cross-covariance stays ~0."""
    import torch
    from f2n_import import Downsampler
    G = torch.from_numpy(G_full_np).to(device)
    H, W = G_full_np.shape
    ir, ic = low_freq_index(H), low_freq_index(W)
    Ginv_half = torch.from_numpy((1.0 / G_full_np[np.ix_(ir, ic)]).astype(np.float32)).to(device)

    def views(y):
        mu = y.mean(dim=(-2, -1), keepdim=True)
        z = torch.fft.ifft2(torch.fft.fft2(y - mu) * G).real + mu
        g1, g2 = Downsampler(z)
        out = []
        for g in (g1, g2):
            m = g.mean(dim=(-2, -1), keepdim=True)
            out.append(torch.fft.ifft2(torch.fft.fft2(g - m) * Ginv_half).real + m)
        return out[0], out[1]
    return views

def chosen_eps(kernel):
    """Whitening strength selected on the validation patient by 02_decorrelation_test.py (falls back to config)."""
    import json
    f = C.RESULTS / "whiten.json"
    if f.exists():
        d = json.loads(f.read_text())
        return d[kernel] if kernel in d else C.WHITEN_EPS
    return C.WHITEN_EPS
