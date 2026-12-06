# SSL_Denoising: zero-shot low-dose CT denoising by whiten-split-recolour

Code for the HACER 2026 paper **"Enhancing Clinical Low-Dose CT Scans Through Zero-Shot Noise Decorrelation"** (Gaurav Kumar Singh et al.).

**Idea.** Filter2Noise (F2N) trains a 3.6k-parameter bilateral filter on a single noisy slice. It splits the slice into two
sub-images and uses a pixel swap (ELS) to weaken the noise correlation between them. CT noise is correlated, so the
swap does not remove it. We replace ELS by **whiten, split, recolour**: estimate the noise power spectrum (NPS) from flat
regions of the same slice (zero-shot), whiten the slice, split it, and apply the same inverse filter to both sub-images.
The denoiser, loss terms, optimiser and schedule are the official F2N ones. The full-dose scan is used only for scoring
and for the analysis plots, never by the method.

## Files
| file | what it does |
|---|---|
| `config.py` | all paths and settings (data folder, 20 slices per patient, seed, HU window, F2N and whitening settings) |
| `data_io.py` | find DICOMs, pair full-dose / quarter-dose by slice position, cache as `.npz` |
| `nps_whitening.py` | zero-shot NPS estimate, whitening gain, whiten-split-recolour views |
| `methods.py` | BM3D (white / estimated NPS), F2N (official ELS) and our variants |
| `baselines.py` | extra baselines: tuned BM3D, NLM, ZS-N2N, TV, wavelet (BayesShrink), Perona-Malik, WNNM |
| `metrics.py` | PSNR (body mask, no clipping), SSIM, retained noise, residual correlation |
| `00_check_env.py` ... `09_paper_assets.py` | the numbered steps (run in order) |
| `11_step_by_step.py` | one picture per step (body mask, flat patches, NPS, filter, whitened, split, recoloured, correlation) |
| `10_single_image_demo.py` | decorrelation on one slice: noise correlation before and after whitening (no training) |

## Setup
```bat
conda create -n hacer python=3.11 -y
conda activate hacer
:: install PyTorch (CUDA build for your GPU) from https://pytorch.org/get-started/locally/, then:
pip install -r requirements.txt
git clone https://github.com/sypsyp97/Filter2Noise third_party/Filter2Noise
```
The official Filter2Noise code (CC BY-NC 4.0) is imported unchanged and is **not** included here; please cite the F2N paper.
Data: the Mayo 2016 Low Dose CT Grand Challenge scans (1 mm, B30 and D45 kernels). Set the folder in
`config.py` (`DATA_ROOT`) or with the environment variable `DENOISE_DATA`.
Patient split (as in F2N): validation L143; test L096, L109, L506.

## Run order
```bat
python 00_check_env.py                    :: packages, GPU, F2N repo, patients found
python 01_prepare_data.py                 :: read DICOMs, pair FD/QD, cache
python 02_decorrelation_test.py           :: decorrelation test + choice of whitening strength on L143 (writes whiten.json)
python 04_lambda_search.py                :: lambda for F2N and ours on L143 (writes lambda.json)
python 03_run_denoising.py --methods QD BM3D_WHITE BM3D_PSD F2N OURS
python 03_run_denoising.py --methods F2N_NODECOR OURS_ELS OURS_ORACLE
python 03_run_denoising.py --methods BM3D_TUNED NLM TV WAVELET PM WNNM ZSN2N     :: extra baselines
python 05_make_tables.py
python 06_make_figures.py
python 07_more_figures.py
python 09_paper_assets.py outputs paper_assets
python 08_package_outputs.py
```
Every run is resumable (finished rows in `metrics.csv` are skipped).
`03_run_denoising.py` also reads an optional `outputs/results/baselines.json` with one scale per kernel and method
(keys such as `B30_bm3d`, `B30_tv`, `B30_pm`; missing keys use the defaults in the script). The scales used in the paper are
not stored in this repository, so write them down if you want exactly the same baseline numbers.

## Show the decorrelation on one slice (for a talk)
```bat
python 10_single_image_demo.py --kernel B30 --patient L096
```
No training and no GPU needed (a few seconds). It takes one noisy slice, plots the correlation between the noise of the
two sub-images for a plain split, builds the whitening filter from the slice itself, and plots the correlation again for the
whitened views. Use `--slice N` to pick a slice and `--kernel D45` for the other kernel.
Output: `outputs/demo/demo_<kernel>_<patient>_s<slice>.{png,pdf,json}`. The noise in the plots is quarter-dose minus full-dose;
the filter itself uses only the noisy slice.

![demo](docs/demo_B30_L109.png)

To see every step as its own picture (input, body mask, flat patches, noise spectrum, filter, whitened, split, recoloured, correlation):
```bat
python 11_step_by_step.py --kernel B30 --patient L096
```
Output: `outputs/steps/step01_...step09_*.png` and `overview.png`.

## Notes
- PSNR is computed inside the body mask without clipping, peak = window width (400 and 1400 HU), against the full-dose scan.
  The full-dose scan is itself noisy, so the table also prints a PSNR ceiling.
- "Retained noise" is the slope of (output - FD) on (QD - FD) in flat patches: 1 for the input, 0 if the added noise is fully removed.
- WNNM is written from the paper (3 passes, the authors use 8) and ZS-N2N follows Mansour and Heckel (CVPR 2023); check both against
  the official code before quoting numbers from other settings.
