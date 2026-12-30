"""Who to call after discharge: train and compare readmission scorers, write results/readmission_report.md.

    python scripts/readmission.py --data-dir data
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from readmit.pipeline import run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data", help="folder with the UCI zip or diabetic_data.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=float, default=0.20, help="share of discharged patients the team can call")
    a = ap.parse_args()
    run(a.data_dir, a.out, a.seed, a.budget)
