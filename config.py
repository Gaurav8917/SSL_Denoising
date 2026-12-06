"""Central configuration. Edit paths here only."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("DENOISE_DATA", r"C:\Denoising"))                      # contains "1mm B30" and "1mm D45"
KERNEL_DIRS = {"B30": DATA_ROOT / "1mm B30", "D45": DATA_ROOT / "1mm D45"}
F2N_REPO = Path(os.environ.get("F2N_REPO", str(ROOT / "third_party" / "Filter2Noise")))       # git clone https://github.com/sypsyp97/Filter2Noise
OUT = Path(os.environ.get("DENOISE_OUT", str(ROOT / "outputs")))
CACHE = OUT / "cache"                     # paired HU slices as .npy
RESULTS = OUT / "results"
FIGURES = OUT / "figures"
TABLES = OUT / "tables"

# Patient split follows Filter2Noise (J. Med. Imaging 2026): validation L143, test L096, L109, L506.
VAL_PATIENTS = ["L143"]
TEST_PATIENTS = ["L096", "L109", "L506"]
SLICES_PER_PATIENT = 20
SEED = 77

# HU -> [0,1] mapping used for every method (fixed, not per-image min-max)
HU_MIN, HU_MAX = -1024.0, 3071.0

# Filter2Noise settings (official main(): 2 stages, patch 8, AdamW 1e-3, OneCycleLR, 500 epochs, lambda 400)
F2N_STAGES, F2N_PATCH, F2N_EPOCHS, F2N_LR, F2N_LAMBDA = 2, 8, 500, 1e-3, 400.0

# Whitening (our change)
WHITEN_EPS = 0.01        # default whitening strength (regulariser on the normalised NPS); step 2 selects it per kernel
WHITEN_GMAX = 1000.0     # safety cap on the amplitude gain (eps is the effective limit)
WHITEN_EPS_GRID = [None, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002]   # None = no whitening; screened in step 2
NPS_PATCH = 64           # flat-patch size for zero-shot NPS estimation
NPS_DETREND_SIGMA = 8.0  # Gaussian high-pass used before NPS estimation (pixels)

# Evaluation
PSNR_WIDTHS = (400.0, 1400.0)    # PSNR peak = window width; body mask; no clipping
SSIM_WINDOW = (-160.0, 240.0)

for p in (CACHE, RESULTS, FIGURES, TABLES):
    p.mkdir(parents=True, exist_ok=True)
