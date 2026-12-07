"""Reconstruct the six main figures from archived CSVs and export four frozen tables."""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib

from plot_oem_direct_feature import build
from rebuild_figures import rebuild

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output.resolve()
    if output == ROOT or output.is_relative_to(ROOT / "figures"):
        parser.error("Choose a separate output folder")
    with matplotlib.rc_context():
        rebuild(output)
    with matplotlib.rc_context():
        build(output / "figures/figure6_oem_direct_comparisons.pdf")
    figures = sorted(p.name for p in (output / "figures").glob("*.pdf"))
    expected = sorted(p.name for p in (ROOT / "figures/main").glob("*.pdf"))
    if len(figures) != 6 or figures != expected:
        raise RuntimeError(f"Unexpected figure outputs: {figures}")
    tables = output / "tables"
    tables.mkdir(exist_ok=True)
    for name in ("datasets.tex", "baseline.tex", "k4_summary.tex", "synthesis.tex"):
        shutil.copyfile(ROOT / "tables" / name, tables / name)
    print(json.dumps({"figures": figures, "table_exports": 4}))


if __name__ == "__main__":
    main()
