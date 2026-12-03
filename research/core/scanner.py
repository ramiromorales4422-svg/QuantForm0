"""Algorithm v0: anchor-leg STDV projections + HTF FVG confluence, Rules A (reversal) and B (continuation).
Usage: python scanner.py <csv_dir> <out_dir>
"""
import sys, glob, os
import numpy as np
import pandas as pd

PIP = 0.0001
SPREAD = 0.8 * PIP          # round-trip cost charged per trade
MAX_BREAK = 5               # candles allowed between peak and close through base
SIZE_MIN, SIZE_MAX = 0.5, 3.0   # anchor range in multiples of 15m ATR
FWD = 96                    # 15m candles (24h) to watch for zone after anchor
MAX_HOLD_MIN = 60 * 48      # trades closed after 48h if neither stop nor target hit


def load(csv_dir):
    frames = []
    for f in sorted(glob.glob(os.path.join(csv_dir, "*.csv"))):
        d = pd.read_csv(f, sep=";", header=None, names=["ts", "o", "h", "l", "c", "v"])
        frames.append(d)
    d = pd.concat(frames)
    # HistData timestamps are EST with no daylight saving (fixed UTC-5)
    t = pd.to_datetime(d["ts"], format="%Y%m%d %H%M%S").dt.tz_localize("Etc/GMT+5")
    d.index = t.dt.tz_convert("America/New_York")
    d = d[~d.index.duplicated()].sort_index()
    return d[["o", "h", "l", "c"]]


def segments(m1, gap_days=3):
    gaps = m1.index.to_series().diff() > pd.Timedelta(days=gap_days)
    return gaps.cumsum()


def resample(m1, rule, **kw):
    r = m1.resample(rule, **kw).agg({"o": "first", "h": "max", "l": "min", "c": "last"})
    return r.dropna()


def atr(df, n=14):
    pc = df["c"].shift()
    tr = pd.concat([df["h"] - df["l"], (df["h"] - pc).abs(), (df["l"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=3).mean()


def fvgs(df, min_frac=0.25):
    """Return list of FVGs: dict(kind, lo, hi, start(time active), end(time fully filled or None))."""
    a = atr(df)
    out = []
    H, L, idx = df["h"].values, df["l"].values, df.index
    for i in range(2, len(df)):
        if L[i] > H[i - 2] and (L[i] - H[i - 2]) >= min_frac * (a.iloc[i] if not np.isnan(a.iloc[i]) else 0):
            out.append(dict(kind="bull", lo=H[i - 2], hi=L[i], i=i))
        if H[i] < L[i - 2] and (L[i - 2] - H[i]) >= min_frac * (a.iloc[i] if not np.isnan(a.iloc[i]) else 0):
            out.append(dict(kind="bear", lo=H[i], hi=L[i - 2], i=i))
    for g in out:
        i = g["i"]
        g["start"] = idx[i + 1] if i + 1 < len(df) else None
        g["end"] = None
        for j in range(i + 1, len(df)):
            if (g["kind"] == "bull" and L[j] <= g["lo"]) or (g["kind"] == "bear" and H[j] >= g["hi"]):
                g["end"] = idx[j]
                break
    return [g for g in out if g["start"] is not None]


def htf_levels(m1):
    """Daily + weekly FVGs and prior-week equilibrium, built per contiguous data segment."""
    seg = segments(m1)
    levels = []
    for _, part in m1.groupby(seg):
        # forex day/week roll at 17:00 New York
        shifted = part.copy()
        shifted.index = shifted.index - pd.Timedelta(hours=17)
        D = resample(shifted, "1D")
        W = resample(shifted, "W-FRI")
        for tf, df in (("D", D), ("W", W)):
            for g in fvgs(df):
                g["tf"] = tf
                g["start"] = g["start"] + pd.Timedelta(hours=17) + (pd.Timedelta(days=1) if tf == "D" else pd.Timedelta(days=3))
                if g["end"] is not None:
                    g["end"] = g["end"] + pd.Timedelta(hours=17)
                levels.append(g)
        for k in range(1, len(W)):
            eq = (W["h"].iloc[k - 1] + W["l"].iloc[k - 1]) / 2
            st = W.index[k - 1] + pd.Timedelta(hours=17) + pd.Timedelta(days=2)  # Sunday 17:00 after that week
            en = W.index[k] + pd.Timedelta(hours=17) + pd.Timedelta(days=2)
            levels.append(dict(kind="eq", tf="W", lo=eq, hi=eq, start=st, end=en))
    return levels


def confluence(levels, t, zlo, zhi, direction):
    """Which HTF levels overlap the zone at time t. direction=-1 means price falling into zone (needs bull FVG support)."""
    hits = []
    for g in levels:
        if g["start"] > t or (g["end"] is not None and g["end"] <= t):
            continue
        if g["kind"] == "eq" or (direction == -1 and g["kind"] == "bull") or (direction == 1 and g["kind"] == "bear"):
            if g["hi"] >= zlo and g["lo"] <= zhi:
                hits.append(f'{g["tf"]}-{g["kind"]}')
    return hits


def session(t):
    h = t.hour + t.minute / 60
    if 2 <= h < 5: return "London"
    if 9.5 <= h < 11: return "NY AM"
    if 11 <= h < 16: return "NY PM"
    if 20 <= h or h < 2: return "Asia"
    return "Other"


def resolve(m1, t_entry, entry, stop, target, side):
    """Walk 1-minute bars after entry; stop checked first within a bar (conservative)."""
    path = m1.loc[t_entry + pd.Timedelta(minutes=1): t_entry + pd.Timedelta(minutes=MAX_HOLD_MIN)]
    risk = abs(entry - stop)
    for t, r in path.iterrows():
        if side == 1:
            if r.l <= stop: return t, -1.0 - SPREAD / risk, "stop"
            if r.h >= target: return t, (target - entry) / risk - SPREAD / risk, "target"
        else:
            if r.h >= stop: return t, -1.0 - SPREAD / risk, "stop"
            if r.l <= target: return t, (entry - target) / risk - SPREAD / risk, "target"
    if len(path) == 0:
        return None, np.nan, "nodata"
    last = path["c"].iloc[-1]
    return path.index[-1], (side * (last - entry) - SPREAD) / risk, "timeout"


def anchors(b, a):
    """Failed-push anchor legs on 15m. direction=-1: peak then close below base (bearish projections downward)."""
    H, L, C, idx = b["h"].values, b["l"].values, b["c"].values, b.index
    out = []
    n = len(b)
    for p in range(4, n - 2):
        for direction in (-1, 1):
            if direction == -1:
                if not (H[p] > H[p - 1] and H[p] > H[p - 2] and H[p] >= H[p + 1] and H[p] >= H[p + 2]):
                    continue
                base = L[p - 4:p + 1].min()          # where the push started
                extreme = H[p]
            else:
                if not (L[p] < L[p - 1] and L[p] < L[p - 2] and L[p] <= L[p + 1] and L[p] <= L[p + 2]):
                    continue
                base = H[p - 4:p + 1].max()
                extreme = L[p]
            rng = abs(extreme - base)
            if np.isnan(a[p]) or not (SIZE_MIN * a[p] <= rng <= SIZE_MAX * a[p]):
                continue
            brk = None
            for j in range(p + 1, min(p + 1 + MAX_BREAK, n)):
                if (direction == -1 and C[j] < base) or (direction == 1 and C[j] > base):
                    brk = j
                    break
            if brk is None:
                continue
            out.append(dict(p=p, brk=max(brk, p + 2), dir=direction, base=base, extreme=extreme, rng=rng,
                            t_peak=idx[p]))
    return out


def run(csv_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    m1 = load(csv_dir)
    levels = htf_levels(m1)
    seg = segments(m1)
    trades, anchor_rows = [], []
    for _, part in m1.groupby(seg):
        b = resample(part, "15min")
        a = atr(b).values
        H, L, C, idx = b["h"].values, b["l"].values, b["c"].values, b.index
        for an in anchors(b, a):
            d, base, rng = an["dir"], an["base"], an["rng"]
            lvl = {k: base + d * k * rng for k in (1, 2, 2.5, 4)}
            zone_lo, zone_hi = sorted([lvl[2], lvl[2.5]])
            touched = None
            ext_since = None
            outcome = "no_zone"
            for j in range(an["brk"] + 1, min(an["brk"] + 1 + FWD, len(b))):
                reach = (L[j] <= lvl[2]) if d == -1 else (H[j] >= lvl[2])
                if touched is None:
                    if (d == -1 and H[j] >= an["extreme"]) or (d == 1 and L[j] <= an["extreme"]):
                        outcome = "invalidated"
                        break
                    if reach:
                        touched = j
                        ext_since = L[j] if d == -1 else H[j]
                        conf = confluence(levels, idx[j], zone_lo, zone_hi, d)
                    else:
                        continue
                else:
                    ext_since = min(ext_since, L[j]) if d == -1 else max(ext_since, H[j])
                closed_through = (C[j] < lvl[2.5]) if d == -1 else (C[j] > lvl[2.5])
                closed_back = (C[j] > lvl[2]) if d == -1 else (C[j] < lvl[2])
                t_close = idx[j] + pd.Timedelta(minutes=14)   # last minute of the 15m candle
                if closed_through:
                    # Rule B: continuation toward -4
                    side = d
                    entry = C[j]
                    stop = lvl[2]  # stop beyond the -2 edge of the zone
                    target = lvl[4]
                    rule = "B"
                elif closed_back:
                    # Rule A: reversal back toward -1
                    side = -d
                    entry = C[j]
                    stop = ext_since + d * PIP  # 1 pip beyond the extreme reached in the zone
                    target = lvl[1]
                    rule = "A"
                else:
                    continue
                if (side == 1 and not (stop < entry < target)) or (side == -1 and not (target < entry < stop)):
                    outcome = "bad_geometry"
                    break
                t_exit, r, how = resolve(m1, t_close, entry, stop, target, side)
                trades.append(dict(rule=rule, anchor_dir=d, side=side, t_peak=an["t_peak"], t_entry=t_close,
                                   entry=entry, stop=stop, target=target, risk_pips=abs(entry - stop) / PIP,
                                   reward_pips=abs(target - entry) / PIP, R=r, exit=how, t_exit=t_exit,
                                   confluence="+".join(conf) if conf else "", has_htf=bool(conf),
                                   session=session(idx[touched]), base=base, rng_pips=rng / PIP))
                outcome = f"rule{rule}"
                break
            anchor_rows.append(dict(t_peak=an["t_peak"], dir=d, base=base, extreme=an["extreme"],
                                    rng_pips=rng / PIP, outcome=outcome))
    T = pd.DataFrame(trades)
    A = pd.DataFrame(anchor_rows)
    T.to_csv(os.path.join(out_dir, "trades.csv"), index=False)
    A.to_csv(os.path.join(out_dir, "anchors.csv"), index=False)
    pd.DataFrame([{k: v for k, v in g.items() if k != "i"} for g in levels]).to_csv(
        os.path.join(out_dir, "htf_levels.csv"), index=False)
    return m1, levels, A, T


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
