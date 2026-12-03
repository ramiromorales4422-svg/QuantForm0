"""Higher-timeframe sweep into FVG: 1h swings, 1h/4h FVGs beyond them, ATR stops, strong weighted bias, session/vol filters."""
import numpy as np, pandas as pd, scanner as S, fvg1m as F, trend as TR


def minute_series(m1, b, values, step):
    """Map a bar-level series (known at bar close) onto every minute."""
    s = pd.Series(values, index=b.index + step)
    s = s[~s.index.duplicated()].sort_index()
    return s.reindex(m1.index, method="ffill").values


def run(m1, dirs, pip, spread, hold=7200, wait=240, through=0.0, offset=0.0, flip=False, raw=False, lbs=None, levels='swing', tf1='1h', tf2='4h', swing_look=60 * 24 * 20, align17=False):
    F.HOLD = hold; F.CH = 400
    H, L, C = m1.h.values, m1.l.values, m1.c.values
    t = m1.index; tv = t.values; n = len(H)
    segs = S.segments(m1).values
    piv, zones, a1, a4 = [], [], [], []
    for _, part in m1.groupby(segs):
        def rs(tf):                              # align17: cut bars like a NY-close (17:00) broker server
            if align17 and tf in ("1D", "D"): return S.resample(part, "24h", offset="17h")
            if align17 and tf in ("2h", "4h", "8h"): return S.resample(part, tf, offset="1h")
            return S.resample(part, tf)
        b1 = rs(tf1); b4 = rs(tf2)
        if len(b1) < 30: continue
        a1.append(pd.Series(S.atr(b1).values, index=b1.index + pd.Timedelta(tf1)))
        a4.append(pd.Series(S.atr(b4).values, index=b4.index + pd.Timedelta(tf2)))
        Hh, Lh = b1.h.values, b1.l.values
        if levels == 'swing':
            for i in range(2, len(b1) - 2):
                conf = b1.index[i + 2] + pd.Timedelta(tf1)
                if Hh[i] == Hh[i - 2:i + 3].max(): piv.append((conf, Hh[i], 1))
                if Lh[i] == Lh[i - 2:i + 3].min(): piv.append((conf, Lh[i], -1))
        elif levels == 'pdh':                      # previous trading day's high/low, live for the next day
            sh = part.copy(); sh.index = sh.index - pd.Timedelta(hours=17); Dd = S.resample(sh, "1D")
            for i in range(len(Dd)):
                conf = Dd.index[i] + pd.Timedelta(days=1) + pd.Timedelta(hours=17)
                piv.append((conf, Dd.h.iloc[i], 1)); piv.append((conf, Dd.l.iloc[i], -1))
        elif levels == 'asia':                     # 19:00-24:00 NY range, live from 00:00 to 12:00
            a = part[(part.index.hour >= 19)]
            g = a.groupby(a.index.normalize())
            for day, x in g:
                if len(x) < 120: continue
                conf = day + pd.Timedelta(days=1)
                piv.append((conf, x.h.max(), 1)); piv.append((conf, x.l.min(), -1))
        for tf, b in ((tf1, b1), (tf2, b4)):
            for g in S.fvgs(b, 0.0):
                zones.append((g["start"], g["end"], g["lo"], g["hi"], 1 if g["kind"] == "bull" else -1))
    def mins(lst):
        s = pd.concat(lst).sort_index(); s = s[~s.index.duplicated()]
        return s.reindex(t, method="ffill").values
    atr1, atr4 = mins(a1), mins(a4)
    P = pd.DataFrame(piv, columns=["conf", "price", "kind"]).drop_duplicates()
    P["ci"] = np.searchsorted(tv, P.conf.values); P = P[P.ci < n]
    Z = pd.DataFrame(zones, columns=["start", "end", "lo", "hi", "kind"])
    Z["si"] = np.searchsorted(tv, Z.start.values)
    Z["ei"] = np.where(Z.end.isna(), n, np.searchsorted(tv, pd.to_datetime(Z.end.fillna(t[-1])).values))
    Zb = Z[Z.kind == -1].sort_values("lo"); Zu = Z[Z.kind == 1].sort_values("hi")
    b_lo, b_si, b_ei = Zb.lo.values, Zb.si.values, Zb.ei.values
    u_hi, u_si, u_ei = Zu.hi.values, Zu.si.values, Zu.ei.values
    # daily closes / ATR for bias score and volatility regime
    px = TR.daily(dirs); px.index = px.index.tz_localize(None); pv = px.values; pi = px.index.values
    sh = m1.copy(); sh.index = sh.index - pd.Timedelta(hours=17); D = S.resample(sh, "1D")
    datr = S.atr(D); dmed = datr.rolling(100, min_periods=50).median()
    D_idx = D.index.tz_localize(None).values
    rows = []
    for kind in (1, -1):
        Pk = P[P.kind == kind]
        sw = F.first_touch(Pk.price.values + kind * 1e-9, Pk.ci.values, H, L, np.zeros(n, int), kind == -1, maxlook={'swing': swing_look, 'pdh': 1380, 'asia': 720}[levels])
        for level, k in zip(Pk.price.values, sw):
            if k <= 0 or k + wait + 2 >= n or np.isnan(atr1[k]): continue
            near = 0.5 * atr1[k]
            if kind == 1:
                a, b = np.searchsorted(b_lo, level), np.searchsorted(b_lo, level + near, "right")
                ok = (b_si[a:b] <= k) & (b_ei[a:b] > k)
                if not ok.any(): continue
                edge = b_lo[a:b][ok].min()
            else:
                a, b = np.searchsorted(u_hi, level - near), np.searchsorted(u_hi, level, "right")
                ok = (u_si[a:b] <= k) & (u_ei[a:b] > k)
                if not ok.any(): continue
                edge = u_hi[a:b][ok].max()
            edge = edge - kind * offset * pip              # place the limit `offset` pips in front of the FVG edge
            e_i = None
            for q in range(k, min(k + wait, n)):
                if (H[q] >= edge + through * pip) if kind == 1 else (L[q] <= edge - through * pip): e_i = q; break
            if e_i is None: continue
            rows.append((e_i, edge, kind if flip else -kind, kind, atr1[e_i], atr4[e_i], k))
    X = pd.DataFrame(rows, columns=["j", "entry", "side", "travel", "atr1", "atr4", "k"]).drop_duplicates("j").reset_index(drop=True)
    X["t"] = t[X.j.values]
    # bias score from closes before the trade day
    d = (X.t - pd.Timedelta(hours=17)).dt.tz_localize(None).dt.normalize().values
    kk = np.searchsorted(pi, d); v = kk >= 62; kk2 = np.where(v, kk, 62); last = pv[kk2 - 1]; sg = np.sign
    X["score"] = np.where(v, 4*sg(last-pv[kk2-61]) + 3*sg(last-pv[kk2-21]) + 2*sg(last-pv[kk2-6]) + sg(last-pv[kk2-2]), np.nan)
    di = np.searchsorted(D_idx, d) - 1
    X["hi_vol"] = (di >= 0) & (datr.values[np.clip(di, 0, None)] > dmed.values[np.clip(di, 0, None)])
    X["session"] = (X.t.dt.hour >= 2) & (X.t.dt.hour < 11)
    if isinstance(lbs, str) and lbs == 'none':
        pass                                                                  # no trend filter
    elif lbs is None:
        X = X[(X.score * X.side >= 7)].reset_index(drop=True)                 # strong bias only
    else:                                                                     # all listed lookback trends agree with the side
        need = max(lbs) + 2; v2 = kk >= need; k3 = np.where(v2, kk, need); last3 = pv[k3 - 1]
        agree = v2.copy()
        for Lb in lbs: agree &= (np.sign(last3 - pv[k3 - 1 - Lb]) == X.side.values)
        X = X[agree].reset_index(drop=True)
    if raw: return X
    res = []
    for stop_name in ("atr1", "atr4"):
        risk = X[stop_name].values
        ok = ~np.isnan(risk) & (risk > 3 * pip)
        Y = X[ok].reset_index(drop=True); r = risk[ok]
        for rr in (1.0, 2.0):
            jj, R = F.evaluate(Y.j.values, Y.entry.values, Y.side.values, r, rr, H, L, C, spread, fill_bar=True, travel=Y.travel.values)
            Z2 = Y[np.isin(Y.j.values, jj)].copy(); Z2["R"] = R; Z2["stop"] = stop_name; Z2["rr"] = rr
            Z2["risk_pips"] = r[np.isin(Y.j.values, jj)] / pip
            res.append(Z2)
    return pd.concat(res, ignore_index=True)
