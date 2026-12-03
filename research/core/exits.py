"""Exit variants for fixed entries, resolved on 1-minute bars (same fill-bar rule as fvg1m.evaluate)."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv

HOLD = 7200
CH = 300


def first(mask):
    return np.where(mask.any(1), mask.argmax(1), 10**9)


def evaluate(j, entry, side, risk, travel, H, L, C, spread, mode, want_hold=False):
    n = len(H)
    ok = j + HOLD < n
    j, entry, side, risk, travel = j[ok], entry[ok], side[ok], risk[ok], travel[ok]
    out = np.empty(len(j)); hold = np.full(len(j), float(HOLD))
    Hw, Lw = swv(H, HOLD + 1), swv(L, HOLD + 1)
    for a in range(0, len(j), CH):
        jj = j[a:a + CH]
        hw, lw = Hw[jj], Lw[jj]
        e = entry[a:a + CH][:, None]; s = side[a:a + CH][:, None]; r = risk[a:a + CH][:, None]
        tv = travel[a:a + CH]
        fav = np.where(s == 1, hw - e, e - lw) / r            # best excursion in R within each bar
        adv = np.where(s == 1, e - lw, hw - e) / r            # worst excursion in R within each bar
        # fill bar: only the side price was travelling toward can have printed after the fill
        stop_side_ok = (-s[:, 0] == tv)
        adv[:, 0] = np.where(stop_side_ok, adv[:, 0], -np.inf)
        fav[:, 0] = np.where(~stop_side_ok, fav[:, 0], -np.inf)
        last = C[jj + HOLD]; mtm = s[:, 0] * (last - e[:, 0]) / r[:, 0]
        f_stop = first(adv >= 1)
        idx = np.arange(HOLD + 1)[None, :]
        if mode in ("A", "B", "F", "G"):
            tgt = {"A": 1.0, "B": 1.5, "F": 2.0, "G": 4.0}[mode]
            f_t = first(fav >= tgt)
            res = np.where(f_stop <= f_t, -1.0, tgt)
            res = np.where((f_stop == 10**9) & (f_t == 10**9), mtm, res)
        elif mode == "C":
            f_be = first(fav >= 0.5); f_t = first(fav >= 1.0)
            after = idx > f_be[:, None]
            f_be_stop = first(after & (adv >= 0))               # back to entry after breakeven armed
            res = np.full(len(jj), np.nan)
            lost = f_stop < np.minimum(f_be, f_t)
            res[lost] = -1.0
            armed = ~lost & (f_be < 10**9)
            win = armed & (f_t < 10**9) & (f_t <= f_be_stop)
            res[win] = 1.0
            scratch = armed & ~win & (f_be_stop < 10**9)
            res[scratch] = 0.0
            rest = np.isnan(res)
            res[rest] = np.where(f_stop[rest] < 10**9, -1.0, np.clip(mtm[rest], -1, None))
        elif mode == "D":
            f1 = first(fav >= 1.0); f2 = first(fav >= 2.0)
            after = idx > f1[:, None]
            f_be_stop = first(after & (adv >= 0))
            res = np.full(len(jj), np.nan)
            lost = f_stop < f1
            res[lost] = -1.0
            hit1 = ~lost & (f1 < 10**9)
            run2 = hit1 & (f2 < 10**9) & (f2 <= f_be_stop)
            res[run2] = 0.5 * 1.0 + 0.5 * 2.0
            be = hit1 & ~run2 & (f_be_stop < 10**9)
            res[be] = 0.5 * 1.0
            open_runner = hit1 & ~run2 & ~be
            res[open_runner] = 0.5 + 0.5 * np.clip(mtm[open_runner], 0, 2)
            rest = np.isnan(res)
            res[rest] = np.where(f_stop[rest] < 10**9, -1.0, mtm[rest])
            end = np.full(len(jj), float(HOLD))
            end[lost] = f_stop[lost]; end[run2] = f2[run2]; end[be] = f_be_stop[be]
            rs = rest & (f_stop < 10**9); end[rs] = f_stop[rs]
            hold[a:a + CH] = np.where(hit1, 0.5 * f1 + 0.5 * end, end)   # position-weighted minutes held
        out[a:a + CH] = res - spread / r[:, 0]
    return (ok, out, hold) if want_hold else (ok, out)
