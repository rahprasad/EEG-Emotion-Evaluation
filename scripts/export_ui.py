#!/usr/bin/env python
"""Write the JSON the report UI reads (ui/data/).

  python scripts/export_ui.py                 # results, split diagram, test status
  python scripts/export_ui.py --topo          # also scalp maps + replay (needs data/physionet)
  python scripts/export_ui.py --topo --subjects 1-20 --holdout 7

The UI never computes a result. ``report.json`` is read back from reports/,
``topo.json`` from the PhysioNet recordings. Loading all 109 subjects for
``--topo`` takes a few minutes.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

from eegeval.uiexport import build_report

ROOT = Path(__file__).resolve().parents[1]

# Subject 7 was the streaming example in the README before the replay existed.
# Any other --holdout is a choice made with results in hand, and the page
# then drops its "picked before any result was known" sentence.
PRESELECTED_HOLDOUT = 7


def run_pytest(xml: Path) -> None:
    """Run the suite for its junit file. A failing suite is still exported, as failing."""
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", f"--junitxml={xml}"],
                          cwd=ROOT, capture_output=True, text=True)
    print(proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else proc.stderr.strip())
    if not xml.exists():
        raise RuntimeError(f"pytest wrote no junit file:\n{proc.stderr}")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n")
    shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    print(f"wrote {shown} ({path.stat().st_size / 1024:.0f} kB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reports", default=str(ROOT / "reports"))
    ap.add_argument("--out", default=str(ROOT / "ui" / "data"))
    ap.add_argument("--skip-tests", action="store_true", help="do not run pytest for the test panel")
    ap.add_argument("--topo", action="store_true", help="export scalp maps and replay from PhysioNet")
    ap.add_argument("--subjects", default="1-109", help="PhysioNet subjects for --topo")
    ap.add_argument("--holdout", type=int, default=PRESELECTED_HOLDOUT,
                    help="subject to replay; never in the decoder's training set")
    ap.add_argument("--model", default="riemann", help="decoder for the replay")
    args = ap.parse_args()
    out = Path(args.out)

    with tempfile.TemporaryDirectory() as tmp:
        xml = None
        if not args.skip_tests:
            xml = Path(tmp) / "junit.xml"
            run_pytest(xml)
        report = build_report(Path(args.reports), xml, ROOT / "tests", generated=date.today().isoformat())
    write_json(out / "report.json", report)

    if args.topo:
        from eegeval.data import load_physionet_mi, parse_subjects
        from eegeval.topo import build_topo

        ds = load_physionet_mi(subjects=parse_subjects(args.subjects))
        print(ds.summary())
        write_json(out / "topo.json", build_topo(ds, holdout=args.holdout, model_name=args.model,
                                                 holdout_preselected=args.holdout == PRESELECTED_HOLDOUT))


if __name__ == "__main__":
    main()
