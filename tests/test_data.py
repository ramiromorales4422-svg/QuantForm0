import pandas as pd
from qf.data import csv_to_parquet, load_m1


def test_roundtrip(tmp_path):
    src = tmp_path / "csv"; src.mkdir()
    (src / "DAT_ASCII_EURUSD_M1_2024.csv").write_text(
        "20240102 170000;1.10000;1.10010;1.09990;1.10005;0\n"
        "20240102 170100;1.10005;1.10020;1.10000;1.10015;0\n"
        "20240102 170100;1.10005;1.10020;1.10000;1.10015;0\n")   # duplicate row
    n = csv_to_parquet(str(src), "EURUSD", root=str(tmp_path / "pq"))
    assert n == 2
    df = load_m1("EURUSD", root=str(tmp_path / "pq"))
    assert list(df.columns) == ["o", "h", "l", "c"]
    # 17:00 EST (fixed UTC-5) = 22:00 UTC = 17:00 New York in January
    assert df.index[0] == pd.Timestamp("2024-01-02 17:00", tz="America/New_York")
    assert df.c.iloc[-1] == 1.10015
