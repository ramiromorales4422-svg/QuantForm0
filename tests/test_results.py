"""Guards the README: if the trade file or the stats code changes, these numbers must still match."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import reproduce_tables as RT


def test_headline_numbers():
    A = RT.load()
    T = RT.tables(A)
    assert len(A) == 6242
    assert abs(T.loc["ALL", "avg_R"] - 0.084) < 0.001
    assert abs(T.loc["era:2000-07", "avg_R"] - 0.191) < 0.001
    assert abs(T.loc["era:2015-26", "avg_R"] - 0.030) < 0.001
    assert T.loc["ALL", "t_clustered"] < T.loc["ALL", "t_naive"]   # clustering must not flatter the result


def test_recent_era_not_significant():
    T = RT.tables(RT.load())
    assert abs(T.loc["era:2015-26", "t_clustered"]) < 2
