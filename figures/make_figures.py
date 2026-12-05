"""
Regenerate Fig. 3 (detection curve of L2 against A2) and Fig. 4 (detection
versus response) from the statistics CSV files in results/rev1/phase2_v2/stats/.

The plotting code is the `figs` stage of scripts/rev1/phase2_extras.py; this
script runs it in a temporary directory, so that nothing under results/ is
rewritten, and copies the two PDFs into figures/.  Figs. 1 and 2 are diagrams
and are not generated from data.

Inputs:  results/rev1/phase2_v2/stats/fig3_kappa_sweep.csv,
         results/rev1/phase2_v2/stats/fig4_detection_vs_response.csv,
         results/rev1/phase2_v2/manifest.json (for the L1 band-rejection series)
Outputs: figures/fig3_detection_curve.pdf, figures/fig4_detection_vs_response.pdf
Usage:   PYTHONDONTWRITEBYTECODE=1 venv-py312/bin/python figures/make_figures.py
"""
import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/rev1"))


def main():
    spec = importlib.util.spec_from_file_location("phase2_extras", ROOT / "scripts/rev1/phase2_extras.py")
    extras = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extras)
    with tempfile.TemporaryDirectory() as tmp:
        extras.OUT = Path(tmp)
        extras.stage_figs()
        for name in ("fig3_detection_curve.pdf", "fig4_detection_vs_response.pdf"):
            shutil.copyfile(Path(tmp) / "figs" / name, ROOT / "figures" / name)
            print(f"wrote figures/{name}")


if __name__ == "__main__":
    main()
