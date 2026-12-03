"""Every 1-minute FVG retest. Vectorised.
Bull FVG at bar i: L[i] > H[i-2]; gap = [H[i-2], L[i]]. First later bar that trades back down to L[i] = fill.
WITH: long at the gap top, stop 1 pip below the gap bottom, target 2R.  FADE: same entry, opposite side, same distances.
Bear FVGs mirrored. Stop checked first inside a bar (conservative). Max hold 240 minutes."""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as swv

HOLD = 240
CH = 20000


def gaps(H, L, seg):
    i = np.arange(2, len(H))
    same = (seg[i] == seg[i - 2])
    bull = (L[i] > H[i - 2]) & same
    bear = (H[i] < L[i - 2]) & same
    return i[bull], i[bear]


def first_touch(level, start, H, L, seg, side_bull, maxlook=1440):
    """First index >= start where the bar trades back to `level` (low <= level for bull gaps)."""
    out = np.full(len(level), -1)
    for k in range(len(level)):
        s = start[k]
        e = min(s + maxlook, len(H))
        if s >= e:
            continue
        w = L[s:e] <= level[k] if side_bull else H[s:e] >= level[k]
        if w.any():
            j = s + int(np.argmax(w))
            if seg[j] == seg[start[k] - 1]:
                out[k] = j
    return out


def evaluate(j, entry, side, risk, rr, H, L, C, spread, fill_bar=True, travel=None):
    """Outcome in R for positions entered at bar j at `entry` (filled intrabar), resolved on bars j..j+HOLD."""
    n = len(H)
    ok = j + HOLD < n
    j, entry, side, risk = j[ok], entry[ok], side[ok], risk[ok]
    rr_arr = None if np.ndim(rr) == 0 else np.asarray(rr)[ok]
    if travel is not None:
        travel = travel[ok]
    R = np.empty(len(j))
    Hw = swv(H, HOLD + 1)
    Lw = swv(L, HOLD + 1)
    for a in range(0, len(j), CH):
        jj = j[a:a + CH]
        hw, lw = Hw[jj], Lw[jj]
        e = entry[a:a + CH][:, None]
        s = side[a:a + CH][:, None]
        r = risk[a:a + CH][:, None]
        q = rr if rr_arr is None else rr_arr[a:a + CH][:, None]
        stop = e - s * r
        tgt = e + s * q * r
        hit_s = np.where(s == 1, lw <= stop, hw >= stop)
        hit_t = np.where(s == 1, hw >= tgt, lw <= tgt)
        if fill_bar:
            # on the fill bar only the side price was travelling toward can have been reached after the fill
            tv = travel[a:a + CH]
            hit_s[:, 0] &= (-s[:, 0] == tv)
            hit_t[:, 0] &= (s[:, 0] == tv)
        fs = np.where(hit_s.any(1), hit_s.argmax(1), 10**9)
        ft = np.where(hit_t.any(1), hit_t.argmax(1), 10**9)
        last = C[jj + HOLD]
        res = np.where(fs <= ft, -1.0, q if rr_arr is None else q[:, 0])
        none = (fs == 10**9) & (ft == 10**9)
        res = np.where(none, s[:, 0] * (last - e[:, 0]) / r[:, 0], res)
        R[a:a + CH] = res - spread / r[:, 0]
    return j, R


def run(m1, pip, spread, seed=0):
    H, L, C, O = m1.h.values, m1.l.values, m1.c.values, m1.o.values
    t = m1.index
    seg = (t.to_series().diff() > pd.Timedelta(minutes=30)).cumsum().values
    ib, ia = gaps(H, L, seg)
    rows = []
    for idx, bull in ((ib, True), (ia, False)):
        top = L[idx] if bull else H[idx]          # edge price returns to first
        far = H[idx - 2] if bull else L[idx - 2]  # far side of the gap
        j = first_touch(top, idx + 1, H, L, seg, bull)
        keep = j > 0
        idx, top, far, j = idx[keep], top[keep], far[keep], j[keep]
        entry = np.where(bull, np.minimum(top, O[j]), np.maximum(top, O[j]))  # gap-through fills at the open
        d = 1 if bull else -1
        stop = far - d * pip
        risk = (entry - stop) * d
        v = risk > 0.2 * pip                      # skip fills that opened beyond the stop
        idx, top, far, j, entry, stop, risk = idx[v], top[v], far[v], j[v], entry[v], stop[v], risk[v]
        gap_pips = np.abs(top - far) / pip
        for mode, side in (("WITH", d), ("FADE", -d)):
            sd = np.full(len(j), side)
            jj, R = evaluate(j, entry, sd, risk, 2.0, H, L, C, spread, travel=np.full(len(j), -d))
            m = np.isin(j, jj)
            rows.append(pd.DataFrame(dict(mode=mode, gap=("bull" if bull else "bear"), t=t[jj], R=R,
                                          risk_pips=risk[m] / pip, gap_pips=gap_pips[m])))
    T = pd.concat(rows, ignore_index=True)
    # random baseline: random bars, same side mix and risk distances, entry at the close
    rng = np.random.default_rng(seed)
    base = []
    for mode in ("WITH", "FADE"):
        X = T[T["mode"] == mode]
        k = min(len(X), 200000)
        Xs = X.sample(k, random_state=seed)
        jr = rng.integers(0, len(H) - HOLD - 1, k)
        sd = np.where(Xs.gap.values == "bull", 1, -1) * (1 if mode == "WITH" else -1)
        _, Rb = evaluate(jr + 1, C[jr], sd, Xs.risk_pips.values * pip, 2.0, H, L, C, spread, fill_bar=False)
        base.append(pd.DataFrame(dict(mode=mode, R=Rb)))
    return T, pd.concat(base)
