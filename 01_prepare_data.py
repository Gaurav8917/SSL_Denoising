"""Step 1: read DICOMs, pair FD/QD by slice position, cache as .npz, report and check pairing."""
import json
import numpy as np
from scipy import ndimage as ndi
import config as C
from data_io import scan_kernel_dir, cache_patient, load_patient, select_slices

report = {}
for k, d in C.KERNEL_DIRS.items():
    scan = scan_kernel_dir(d)
    for pid in C.VAL_PATIENTS + C.TEST_PATIENTS:
        if pid not in scan:
            print(f"[skip] {k} {pid} not found"); continue
        meta = cache_patient(k, pid, scan[pid])
        fd, qd, _ = load_patient(k, pid)
        idx = select_slices(meta["n_slices"])
        corr = [float(np.corrcoef(ndi.uniform_filter(fd[i], 5).ravel(), ndi.uniform_filter(qd[i], 5).ravel())[0, 1]) for i in idx]
        report[f"{k}_{pid}"] = dict(n_slices=meta["n_slices"], n_fd=meta["n_fd"], n_qd=meta["n_qd"], px_mm=meta["px"],
                                    dicom_kernel=meta["dicom_kernel"], kvp=meta["kvp"], thickness=meta["thickness"],
                                    selected=idx, pairing_corr_min=min(corr))
        flag = "" if min(corr) > 0.99 else "   <-- PAIRING CHECK FAILED"
        print(f"{k} {pid}: {meta['n_slices']} paired slices, kernel={meta['dicom_kernel']}, "
              f"kVp={meta['kvp']}, selected={len(idx)}, min pairing corr={min(corr):.4f}{flag}")
(C.RESULTS / "data_report.json").write_text(json.dumps(report, indent=2))
print("saved", C.RESULTS / "data_report.json")
