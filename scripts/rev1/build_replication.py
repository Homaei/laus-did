"""
Build the Zenodo replication package dist/laus_did_replication_tvt-r1.zip.

Every versioned file comes from `git archive <tag>` of the project repository,
so the package is exactly the tagged tree.  The TRACKED list names paths of
that repository, some of which are not present in this public tree, so the
script runs only inside a checkout of the project repository.  Three things
are not versioned and are added from the working copy / environment:
  * results/rev1/prompts.sqlite   the memo store (git-ignored, 4.7 MB)
  * requirements/requirements-venv-py312.txt
  * requirements/requirements-vllm.txt   exact `pip freeze --path` of the two
    site-packages directories the runs used (venv-py312 and the vLLM venv,
    which a read-only .pth file adds to venv-py312)
rev1/replication/README.md and CITATION.cff go to the root of the zip, and a
SHA256SUMS file lists every file.  Entries are sorted and carry the tag's
commit time, so rebuilding from the same tag and store gives the same zip.

Usage: PYTHONDONTWRITEBYTECODE=1 venv-py312/bin/python scripts/rev1/build_replication.py [tag|commit] [--stage=<dir>]
  --stage=<dir>  write the staged tree to <dir> and stop (no zip)
"""
from __future__ import annotations

import datetime
import hashlib
import io
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARGS = [a for a in sys.argv[1:] if not a.startswith("--stage=")]
STAGE_ONLY = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--stage=")), None)
TAG = ARGS[0] if ARGS else "tvt-r1-replication"
NAME = "laus_did_replication_tvt-r1"
TRACKED = [
    "laus_did", "scripts", "configs", "tests",
    "scratch/psi_sweep.py", "scratch/task_knee_v2.py",          # producers of the Psi and knee tables
    "rev1/prereg/PHASE2.md",
    "results/rev1/calibration.json", "results/rev1/phase2", "results/rev1/phase2_v2",
    "results/rev1/phase2_extras", "results/rev1/audit",
    "revision_audit/REPORT.md", "revision_audit/PHASE2_NUMBERS.md", "revision_audit/PHASE2_NUMBERS_v2.md",
    "revision_audit/PHASE2_EXTRAS.md", "revision_audit/P1_NUMBERS.md", "revision_audit/FIXES_REPORT.md",
    "rev1/replication/README.md", "rev1/replication/CITATION.cff",
    # outputs of the first submission (tvt-v1), unmodified: used by the
    # reproducibility check and by tests/rev1/test_t8_regression.py
    "results/phase4/calibration.json", "results/phase4/grid.json",
    "results/phase4/clean_full_guard.json", "results/phase4/A2_L1_L2_guard.json",
    ".prompt_cache/prompts.sqlite",
]
EXCLUDE_PARTS = {"__pycache__"}
EXCLUDE_SUFFIX = (".pyc", ".safetensors", ".gguf", ".pt", ".pth", ".ckpt")


def git(*a) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *a], check=True, capture_output=True).stdout


def freeze(site: Path) -> str:
    py = ROOT / "venv-py312/bin/python"
    out = subprocess.run([str(py), "-m", "pip", "freeze", "--path", str(site)], check=True,
                         capture_output=True, text=True).stdout
    return out


def main():
    commit = git("rev-list", "-n", "1", TAG).decode().strip()
    ts = int(git("show", "-s", "--format=%ct", commit).decode().strip())
    date_time = datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).timetuple()[:6]
    tmp = Path(tempfile.mkdtemp())
    stage = tmp / NAME
    stage.mkdir()
    with tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", TAG, "--", *TRACKED))) as tf:
        tf.extractall(stage, filter="data")
    (stage / "rev1/replication/README.md").rename(stage / "README.md")
    (stage / "rev1/replication/CITATION.cff").rename(stage / "CITATION.cff")
    shutil.rmtree(stage / "rev1/replication")
    shutil.copyfile(ROOT / "results/rev1/prompts.sqlite", stage / "results/rev1/prompts.sqlite")
    req = stage / "requirements"
    req.mkdir()
    head = (f"# exact `pip freeze --path` at package build, tag {TAG} ({commit})\n"
            f"# interpreter: Python 3.12.3 (uv-managed CPython)\n")
    (req / "requirements-venv-py312.txt").write_text(
        head + "# site-packages: venv-py312 (CPU: tests, statistics, cache-only replay, figures)\n"
        + freeze(ROOT / "venv-py312/lib/python3.12/site-packages"))
    (req / "requirements-vllm.txt").write_text(
        head + "# site-packages: the vLLM venv, added read-only to venv-py312 via a .pth file\n"
               "# torch is the CUDA 13.0 build (torch.__version__ == 2.13.0+cu130); install it from\n"
               "#   --extra-index-url https://download.pytorch.org/whl/cu130\n"
        + freeze(ROOT / "venv/lib/python3.12/site-packages"))
    files = sorted(p for p in stage.rglob("*") if p.is_file()
                   and not (EXCLUDE_PARTS & set(p.relative_to(stage).parts[:-1]))
                   and not p.name.endswith(EXCLUDE_SUFFIX))
    sums = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(stage)}\n" for p in files)
    (stage / "SHA256SUMS").write_text(sums)
    files.append(stage / "SHA256SUMS")
    if STAGE_ONLY:                      # stage only (used for the pre-build content scan)
        shutil.copytree(stage, Path(STAGE_ONLY) / NAME)
        shutil.rmtree(tmp)
        print(f"staged {len(files)} files in {Path(STAGE_ONLY) / NAME}")
        return
    dst = ROOT / "dist" / f"{NAME}.zip"
    dst.parent.mkdir(exist_ok=True)
    if dst.exists():
        dst.rename(dst.with_suffix(".zip.prev"))
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(files, key=lambda q: str(q.relative_to(stage))):
            zi = zipfile.ZipInfo(f"{NAME}/{p.relative_to(stage)}", date_time=date_time)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, p.read_bytes(), compresslevel=9)
    shutil.rmtree(tmp)
    print(f"{dst}  tag {TAG} -> {commit}  files {len(files)}")


if __name__ == "__main__":
    main()
