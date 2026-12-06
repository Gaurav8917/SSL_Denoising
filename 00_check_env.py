"""Step 0: check packages, GPU, Filter2Noise repo and dataset folders."""
import importlib, sys
import config as C
for pkg in ["numpy", "scipy", "skimage", "matplotlib", "pydicom", "pandas", "bm3d", "torch", "loguru"]:
    try:
        mod = importlib.import_module(pkg); print(f"[ok] {pkg} {getattr(mod, '__version__', '')}")
    except Exception as e:
        print(f"[MISSING] {pkg}: {e}")
import torch
print("CUDA available:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
try:
    import f2n_import; print("[ok] official Filter2Noise found at", C.F2N_REPO)
except ImportError as e:
    print("[MISSING]", e)
from data_io import scan_kernel_dir
for k, d in C.KERNEL_DIRS.items():
    if not d.exists():
        print(f"[MISSING] {k}: {d}"); continue
    s = scan_kernel_dir(d)
    print(f"{k}: {len(s)} patients ->", {p: (len(v['FD']), len(v['QD'])) for p, v in sorted(s.items())})
    need = set(C.VAL_PATIENTS + C.TEST_PATIENTS) - set(s)
    if need:
        print(f"  [WARNING] patients not found for {k}: {sorted(need)}. Check folder names contain 'full'/'FD' and 'quarter'/'QD'.")
