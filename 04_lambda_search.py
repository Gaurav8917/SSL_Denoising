"""Step 4 (optional, before step 3): choose lambda on the validation patient (L143) for F2N and OURS separately,
using the same grid and slices for both (fair). Writes outputs/results/lambda.json, read by step 3."""
import argparse, json
import numpy as np
import config as C
from data_io import load_patient, select_slices
from nps_whitening import estimate_gain_zero_shot, chosen_eps
from methods import run_f2n
from metrics import eval_context, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--grid", nargs="+", type=float, default=[200, 300, 400, 500])
ap.add_argument("--slices", type=int, default=4)
ap.add_argument("--epochs", type=int, default=C.F2N_EPOCHS)
a = ap.parse_args()
res, best = {}, {}
for k in C.KERNEL_DIRS:
    fd, qd, meta = load_patient(k, C.VAL_PATIENTS[0])
    idx = select_slices(meta["n_slices"], k=a.slices)
    for meth, var in (("F2N", "els"), ("OURS", "whiten")):
        scores = {}
        for lam in a.grid:
            vals = []
            for s in idx:
                G = estimate_gain_zero_shot(qd[s], eps=chosen_eps(k))["G"] if var == "whiten" else None
                out, _ = run_f2n(qd[s], var, lam=lam, epochs=a.epochs, G=G)
                vals.append(evaluate(out, fd[s], qd[s], eval_context(fd[s], qd[s]))["psnr_W400"])
            scores[lam] = float(np.mean(vals)); print(k, meth, lam, round(scores[lam], 3))
        res[f"{k}_{meth}"] = scores; best[f"{k}_{meth}"] = max(scores, key=scores.get)
(C.RESULTS / "lambda_search.json").write_text(json.dumps(res, indent=2))
(C.RESULTS / "lambda.json").write_text(json.dumps(best, indent=2))
print("chosen:", best)
