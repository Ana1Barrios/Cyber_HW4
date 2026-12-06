"""HW5 Member 5: build the Moodle submission Papois_HW5.zip.

Packs every file that git tracks (plus new, not yet committed files that are
not ignored) into Papois_HW5/ inside the ZIP, like Papois_HW4.zip.
Left out on purpose:
  - trained models (*.keras): large and reproducible with the scripts,
  - the Homework 4 report and slides (not part of this homework),
  - macOS metadata (.DS_Store) and the ZIP itself.
Malware binaries are never in the repository, so they cannot end up here.

Run from the repository root:
    python member5_report/build_zip.py
Output: Papois_HW5.zip in the repository root (ignored by git via *.zip).
"""
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = ROOT / "Papois_HW5.zip"
TOP = "Papois_HW5"                                   # folder name inside the ZIP

EXCLUDE_SUFFIXES = {".keras", ".zip"}
EXCLUDE_NAMES = {".DS_Store", "Papois_HW4_Report.docx", "Papois_HW4_Presentation.pptx"}


def repo_files():
    """Tracked files + untracked files that .gitignore does not exclude."""
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, check=True, capture_output=True, text=True).stdout
    return sorted(set(out.splitlines()))


def main():
    files = [f for f in repo_files()
             if (ROOT / f).is_file()
             and Path(f).suffix not in EXCLUDE_SUFFIXES
             and Path(f).name not in EXCLUDE_NAMES]
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(ROOT / f, f"{TOP}/{f}")
    size_mb = ZIP_PATH.stat().st_size / 1e6
    print(f"wrote {ZIP_PATH.name}: {len(files)} files, {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
