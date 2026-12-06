"""Step 3: run all methods on the selected test slices (both kernels), save outputs and per-slice metrics.
Resumable: rows already in metrics.csv are skipped. Usage:
  python 03_run_denoising.py                     # all methods, all test patients, both kernels
  python 03_run_denoising.py --methods F2N OURS  # subset
  python 03_run_denoising.py --kernels B30 --max_slices 5 --epochs 200   # quick trial"""
import argparse, json, time, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np, pandas as pd
import config as C
from data_io import load_patient, select_slices
from nps_whitening import estimate_gain_zero_shot, estimate_gain_oracle, chosen_eps
from methods import run_bm3d, run_f2n
from baselines import run_bm3d_scaled, run_nlm, run_zsn2n, run_tv, run_wavelet, run_pm, run_wnnm
from metrics import eval_context, evaluate

ALL = ["QD", "BM3D_WHITE", "BM3D_PSD", "F2N", "F2N_NODECOR", "OURS", "OURS_ELS", "OURS_ORACLE"]
EXTRA = ["BM3D_TUNED", "NLM", "ZSN2N", "TV", "WAVELET", "PM", "WNNM"]   # run with --methods BM3D_TUNED NLM ZSN2N
ap = argparse.ArgumentParser()
ap.add_argument("--methods", nargs="+", default=ALL)
ap.add_argument("--kernels", nargs="+", default=list(C.KERNEL_DIRS))
ap.add_argument("--patients", nargs="+", default=C.TEST_PATIENTS)
ap.add_argument("--max_slices", type=int, default=None)
ap.add_argument("--epochs", type=int, default=C.F2N_EPOCHS)
ap.add_argument("--device", default=None)
ap.add_argument("--seed", type=int, default=C.SEED)   # seed != default adds "@<seed>" to the method name
a = ap.parse_args()

lam_file = C.RESULTS / "lambda.json"
LAM = json.loads(lam_file.read_text()) if lam_file.exists() else {}
bf = C.RESULTS / "baselines.json"
BL = json.loads(bf.read_text()) if bf.exists() else {}
csv = C.RESULTS / "metrics.csv"
done = set()
if csv.exists():
    old = pd.read_csv(csv); done = set(zip(old.kernel, old.patient, old.slice, old.method))
outdir = C.RESULTS / "denoised"; outdir.mkdir(exist_ok=True)

for k in a.kernels:
    for pid in a.patients:
        fd, qd, meta = load_patient(k, pid)
        idx = select_slices(meta["n_slices"])[: a.max_slices]
        for s in idx:
            F_, Q_ = fd[s], qd[s]
            ctx = eval_context(F_, Q_)
            est = estimate_gain_zero_shot(Q_, eps=chosen_eps(k))
            npz = outdir / f"{k}_{pid}_{s:04d}.npz"
            saved = dict(np.load(npz)) if npz.exists() else {"FD": F_.astype(np.float16), "QD": Q_.astype(np.float16)}
            for meth in a.methods:
                label = meth if a.seed == C.SEED else f"{meth}@{a.seed}"
                if (k, pid, s, label) in done:
                    continue
                t0 = time.time(); secs = 0.0
                if meth == "QD":
                    out = Q_
                elif meth == "BM3D_WHITE":
                    out = run_bm3d(Q_, "white", sigma_hu=est["sigma_hu"])
                elif meth == "BM3D_PSD":
                    out = run_bm3d(Q_, "psd", S=est["S"], sigma_hu=est["sigma_hu"])
                elif meth == "F2N":
                    out, secs = run_f2n(Q_, "els", lam=LAM.get(f"{k}_F2N", C.F2N_LAMBDA), epochs=a.epochs, device=a.device, seed=a.seed)
                elif meth == "F2N_NODECOR":
                    out, secs = run_f2n(Q_, "none", lam=LAM.get(f"{k}_F2N", C.F2N_LAMBDA), epochs=a.epochs, device=a.device, seed=a.seed)
                elif meth == "OURS":
                    out, secs = run_f2n(Q_, "whiten", lam=LAM.get(f"{k}_OURS", C.F2N_LAMBDA), epochs=a.epochs, G=est["G"], device=a.device, seed=a.seed)
                elif meth == "OURS_ELS":
                    out, secs = run_f2n(Q_, "whiten_els", lam=LAM.get(f"{k}_OURS", C.F2N_LAMBDA), epochs=a.epochs, G=est["G"], device=a.device, seed=a.seed)
                elif meth == "OURS_ORACLE":
                    G = estimate_gain_oracle(Q_, F_, eps=chosen_eps(k))["G"]
                    out, secs = run_f2n(Q_, "whiten", lam=LAM.get(f"{k}_OURS", C.F2N_LAMBDA), epochs=a.epochs, G=G, device=a.device, seed=a.seed)
                elif meth == "BM3D_TUNED":
                    out = run_bm3d_scaled(Q_, est["sigma_hu"], BL.get(f"{k}_bm3d", 1.0))
                elif meth == "NLM":
                    out = run_nlm(Q_, est["sigma_hu"], BL.get(f"{k}_nlm", 0.8))
                elif meth == "TV":
                    out = run_tv(Q_, est["sigma_hu"], BL.get(f"{k}_tv", 1.0))
                elif meth == "WAVELET":
                    out = run_wavelet(Q_, est["sigma_hu"], BL.get(f"{k}_wavelet", 1.0))
                elif meth == "PM":
                    out = run_pm(Q_, est["sigma_hu"], BL.get(f"{k}_pm", 1.0))
                elif meth == "WNNM":
                    out = run_wnnm(Q_, est["sigma_hu"], BL.get(f"{k}_wnnm", 1.0))
                elif meth == "ZSN2N":
                    out, secs = run_zsn2n(Q_, device=a.device, seed=a.seed)
                else:
                    raise ValueError(meth)
                r = evaluate(out, F_, Q_, ctx)
                r.update(kernel=k, patient=pid, slice=int(s), method=label, seconds=round(secs or time.time() - t0, 2),
                         epochs=a.epochs if meth.startswith(("F2N", "OURS")) else (3000 if meth == "ZSN2N" else 0), nps_patches=est["n_patches"])
                pd.DataFrame([r]).to_csv(csv, mode="a", header=not csv.exists(), index=False)
                saved[label] = out.astype(np.float16)
                np.savez_compressed(npz, **saved)
                print(f"{k} {pid} s{s} {label:14s} PSNR400={r['psnr_W400']:.2f} (ceil {r['ceiling_W400']:.2f}) "
                      f"SSIM={r['ssim']:.4f} retain={r['noise_retention']:.3f} t={r['seconds']}s")
print("done ->", csv)
