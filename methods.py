"""Denoisers: BM3D (white / measured PSD), Filter2Noise (official) and our whitened variant."""
import time
import numpy as np
import config as C
from data_io import to01, from01

# ---------------------------------------------------------------- BM3D
def run_bm3d(qd_hu, mode, S=None, sigma_hu=None):
    """mode 'white': single sigma. mode 'psd': zero-shot NPS estimate S (normalised, mean 1) as PSD."""
    np.trapz = getattr(np, "trapz", np.trapezoid)
    import bm3d
    z = to01(qd_hu); sc = C.HU_MAX - C.HU_MIN
    s01 = sigma_hu / sc
    if mode == "white":
        out = bm3d.bm3d(z, sigma_psd=s01)
    else:
        P = S.astype(np.float64) / S.mean() * s01 ** 2 * z.size     # bm3d convention: mean(PSD) = var * N
        out = bm3d.bm3d(z, sigma_psd=P)
    return from01(out)

# ---------------------------------------------------------------- Filter2Noise family
def _set_seed(seed):
    import torch
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def make_loss(variant, device, lam, view_fn=None):
    """variant: 'els' (official F2N), 'none' (no decorrelation), 'whiten' (ours), 'whiten_els' (ours + ELS).
    The loss terms reproduce the official LossFunction.__call__ exactly; only the two scale-views change."""
    import torch.nn.functional as F
    from f2n_import import Downsampler, ELS, LossFunction
    base = LossFunction(device, lambda_=lam)               # official DoG kernel and weight
    if variant == "els":
        return base                                          # unmodified official loss

    def loss(noisy, model):
        dog = base.base_dog_kernel.repeat(noisy.shape[1], 1, 1, 1)
        if variant in ("whiten", "whiten_els"):
            s1, s2 = view_fn(noisy)
        else:
            s1, s2 = Downsampler(noisy)
        if variant == "whiten_els":
            s1, s2 = ELS(s1), ELS(s2)
        d1, d2 = model(s1), model(s2)
        l_res = (1.0 / 3.0) * F.l1_loss(d1, d2)
        full = model(noisy)
        f1, f2 = Downsampler(full)
        l_cross = (1.0 / 3.0) * (F.l1_loss(d1, f1) + F.l1_loss(d2, f2))
        l_den = (1.0 / 3.0) * F.l1_loss(f1, f2)
        e_n = F.conv2d(noisy, dog, padding=base.kernel_size // 2, groups=noisy.shape[1])
        e_d = F.conv2d(full, dog, padding=base.kernel_size // 2, groups=noisy.shape[1])
        l_edge = base.edge_loss_weight * F.l1_loss(e_n.abs(), e_d.abs())
        return l_res + l_cross + l_den + l_edge
    return loss

def run_f2n(qd_hu, variant, lam=C.F2N_LAMBDA, epochs=C.F2N_EPOCHS, G=None, device=None, seed=C.SEED):
    import torch
    from torch.optim.lr_scheduler import OneCycleLR
    from f2n_import import DenoisingPipeline
    from nps_whitening import make_view_fn
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    _set_seed(seed)
    y = torch.from_numpy(to01(qd_hu))[None, None].to(device)
    model = DenoisingPipeline(num_stages=C.F2N_STAGES, patch_size=C.F2N_PATCH).to(device)
    with torch.no_grad():
        model(y)                                              # initialise LazyLinear layers
    view_fn = make_view_fn(G, device) if variant.startswith("whiten") else None
    loss_fn = make_loss(variant, device, lam, view_fn)
    opt = torch.optim.AdamW(model.parameters(), lr=C.F2N_LR, weight_decay=0.01)
    sch = OneCycleLR(opt, max_lr=C.F2N_LR, epochs=epochs, steps_per_epoch=1)
    t0 = time.time(); model.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        l = loss_fn(y, model)
        l.backward(); opt.step(); sch.step()
    model.eval()
    with torch.no_grad():
        out = model(y).squeeze().cpu().numpy()
    return from01(out), time.time() - t0
