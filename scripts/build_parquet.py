"""Convert a folder of HistData 1-minute CSVs to partitioned Parquet.

    python scripts/build_parquet.py --src data_raw/EURUSD --pair EURUSD
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qf.data import csv_to_parquet, DEFAULT_ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--pair", required=True)
ap.add_argument("--root", default=DEFAULT_ROOT)
a = ap.parse_args()
t0 = time.time()
n = csv_to_parquet(a.src, a.pair, a.root)
print(f"{a.pair}: {n:,} bars -> {a.root}/pair={a.pair}  ({time.time()-t0:.1f}s)")
