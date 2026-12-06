"""Find, pair and cache Mayo 2016 FD/QD DICOM slices (HU)."""
import re, json
import numpy as np
from pathlib import Path
import config as C

QD_TOKENS = ("quarter", "qd", "_qd", "qd_")
FD_TOKENS = ("full", "fd", "_fd", "fd_")

def _dose_of(path: Path):
    parts = [p.lower() for p in path.parts]
    for p in reversed(parts):
        if any(t in p for t in ("quarter",)) or re.search(r"(^|[_\-\s])qd([_\-\s]|$)", p) or p.startswith("qd"):
            return "QD"
        if any(t in p for t in ("full",)) or re.search(r"(^|[_\-\s])fd([_\-\s]|$)", p) or p.startswith("fd"):
            return "FD"
    return None

def _patient_of(path: Path):
    m = re.findall(r"(L\d{3})", str(path))
    return m[-1] if m else None

def scan_kernel_dir(kdir: Path):
    """Return {patient: {"FD": [files], "QD": [files]}} by walking the folder once."""
    import pydicom
    out = {}
    for f in kdir.rglob("*"):
        if not f.is_file() or f.suffix.lower() in (".txt", ".pdf", ".xlsx", ".zip", ".json", ".npy"):
            continue
        dose, pid = _dose_of(f.parent), _patient_of(f)
        if dose is None or pid is None:
            continue
        out.setdefault(pid, {"FD": [], "QD": []})[dose].append(f)
    return out

def read_dicom(f):
    import pydicom
    d = pydicom.dcmread(str(f))
    z = float(d.ImagePositionPatient[2]) if "ImagePositionPatient" in d else float(d.SliceLocation)
    hu = d.pixel_array.astype(np.float32) * float(d.RescaleSlope) + float(d.RescaleIntercept)
    meta = dict(z=round(z, 2), px=float(d.PixelSpacing[0]), kernel=str(getattr(d, "ConvolutionKernel", "")),
                kvp=float(getattr(d, "KVP", np.nan)), thick=float(getattr(d, "SliceThickness", np.nan)))
    return hu, meta

def cache_patient(kernel, pid, files):
    """Read FD/QD series, pair by z, save stacked arrays. Returns metadata dict."""
    dst = C.CACHE / f"{kernel}_{pid}.npz"
    if dst.exists():
        return json.loads(str(np.load(dst, allow_pickle=True)["meta"]))
    series = {}
    for dose in ("FD", "QD"):
        s = {}
        for f in files[dose]:
            try:
                hu, m = read_dicom(f)
            except Exception:
                continue
            s[m["z"]] = (hu, m)
        series[dose] = s
    zs = sorted(set(series["FD"]) & set(series["QD"]))
    if not zs:
        raise RuntimeError(f"No paired slices for {kernel} {pid}")
    fd = np.stack([series["FD"][z][0] for z in zs]).astype(np.int16)
    qd = np.stack([series["QD"][z][0] for z in zs]).astype(np.int16)
    m0 = series["FD"][zs[0]][1]
    meta = dict(kernel=kernel, patient=pid, n_slices=len(zs), z=zs, px=m0["px"], dicom_kernel=m0["kernel"],
                kvp=m0["kvp"], thickness=m0["thick"], n_fd=len(series["FD"]), n_qd=len(series["QD"]))
    np.savez_compressed(dst, fd=fd, qd=qd, meta=json.dumps(meta))
    return meta

def load_patient(kernel, pid):
    d = np.load(C.CACHE / f"{kernel}_{pid}.npz", allow_pickle=True)
    return d["fd"].astype(np.float32), d["qd"].astype(np.float32), json.loads(str(d["meta"]))

def select_slices(n_total, k=C.SLICES_PER_PATIENT, lo=0.2, hi=0.8):
    """Evenly spaced indices over the central part of the volume (deterministic)."""
    a, b = int(lo * n_total), int(hi * n_total) - 1
    return sorted(set(np.linspace(a, b, k).round().astype(int).tolist()))

def to01(hu):
    return np.clip((hu - C.HU_MIN) / (C.HU_MAX - C.HU_MIN), 0, 1).astype(np.float32)

def from01(x):
    return x * (C.HU_MAX - C.HU_MIN) + C.HU_MIN
