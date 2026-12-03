"""Data layer: HistData 1-minute CSVs -> partitioned Parquet (Polars), and a fast loader.

Layout:  data/parquet/pair=EURUSD/year=2001/part.parquet
Timestamps are stored in UTC. HistData stamps are EST with no daylight saving (fixed UTC-5).
"""
from __future__ import annotations
import glob
import os
import polars as pl
import pandas as pd

COLS = ["ts", "o", "h", "l", "c", "v"]
DEFAULT_ROOT = os.environ.get("QF_PARQUET_ROOT", "data/parquet")


def read_histdata_csv(path: str) -> pl.DataFrame:
    df = pl.read_csv(path, separator=";", has_header=False, new_columns=COLS,
                     schema_overrides={"ts": pl.Utf8})
    return (df.with_columns(
                (pl.col("ts").str.strptime(pl.Datetime("us"), "%Y%m%d %H%M%S")
                 + pl.duration(hours=5)).dt.replace_time_zone("UTC").alias("ts"))
              .select(["ts", "o", "h", "l", "c"]))


def csv_to_parquet(src_dir: str, pair: str, root: str = DEFAULT_ROOT) -> int:
    """Convert every *.csv in src_dir to Parquet partitioned by year. Returns rows written."""
    files = sorted(glob.glob(os.path.join(src_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"no CSV files in {src_dir}")
    df = (pl.concat([read_histdata_csv(f) for f in files])
            .unique(subset="ts", keep="first").sort("ts")
            .with_columns(pl.col("ts").dt.year().alias("year")))
    for (year,), part in df.group_by(["year"]):
        out = os.path.join(root, f"pair={pair}", f"year={year}")
        os.makedirs(out, exist_ok=True)
        part.drop("year").write_parquet(os.path.join(out, "part.parquet"), compression="zstd")
    return df.height


def scan(pair: str, root: str = DEFAULT_ROOT) -> pl.LazyFrame:
    return pl.scan_parquet(os.path.join(root, f"pair={pair}", "year=*", "*.parquet"))


def load_m1(pair: str, start: str | None = None, end: str | None = None,
            root: str = DEFAULT_ROOT) -> pd.DataFrame:
    """Load 1-minute bars as a pandas DataFrame indexed in New York time (same shape the
    research engine expects: columns o, h, l, c)."""
    lf = scan(pair, root)
    if start:
        lf = lf.filter(pl.col("ts") >= pd.Timestamp(start, tz="UTC").to_pydatetime())
    if end:
        lf = lf.filter(pl.col("ts") < pd.Timestamp(end, tz="UTC").to_pydatetime())
    df = lf.sort("ts").collect().to_pandas()
    df.index = pd.DatetimeIndex(df.pop("ts")).tz_convert("America/New_York")
    df = df[~df.index.duplicated()]
    return df[["o", "h", "l", "c"]]
