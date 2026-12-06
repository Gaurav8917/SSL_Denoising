"""Step 8: put every output (results, denoised images, tables, figures, logs, code, config) into one zip."""
import shutil, zipfile, os, datetime
from pathlib import Path
import config as C
stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
dst = C.OUT.parent / f"ALL_OUTPUTS_{stamp}.zip"
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
    for sub in ("results", "tables", "figures"):
        for f in (C.OUT / sub).rglob("*"):
            if f.is_file():
                z.write(f, Path("outputs") / sub / f.relative_to(C.OUT / sub))
    for f in C.OUT.glob("*.txt"):
        z.write(f, Path("outputs") / f.name)
    for f in C.ROOT.glob("*.py"):
        z.write(f, Path("code") / f.name)
    for f in ("README.md", "requirements.txt"):
        if (C.ROOT / f).exists():
            z.write(C.ROOT / f, Path("code") / f)
print("saved", dst, f"({dst.stat().st_size / 1e6:.1f} MB)")
