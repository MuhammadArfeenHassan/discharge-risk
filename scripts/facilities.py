"""Nursing-facility scorecard from CMS Care Compare files, written to results/facility_report.md.

    python scripts/facilities.py --data-dir data
    python scripts/facilities.py --data-dir data --state OH --counties Franklin --area-name "Columbus area"
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from readmit.snf import INDY_COUNTIES, run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data", help="folder with NH_ProviderInfo_*.csv and NH_QualityMsr_Claims_*.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--state", default="IN")
    ap.add_argument("--counties", nargs="*", default=INDY_COUNTIES, help="county names; leave empty for the whole state")
    ap.add_argument("--area-name", default="Indianapolis area")
    a = ap.parse_args()
    run(a.data_dir, a.out, a.state, a.counties or None, a.area_name)
