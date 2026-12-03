import numpy as np, pandas as pd, scanner as S
def daily(dirs):
    # accepts a list of CSV folders, or an already-loaded 1-minute DataFrame
    if isinstance(dirs, pd.DataFrame): m=dirs
    else: m=pd.concat([S.load(d) for d in dirs]).sort_index(); m=m[~m.index.duplicated()]
    sh=m.c.copy(); sh.index=sh.index-pd.Timedelta(hours=17)
    d=sh.resample('1D').last().dropna(); cnt=sh.resample('1D').count(); d=d[cnt.reindex(d.index)>300]
    d=d[d.index.dayofweek<5]
    return d
def pair_pnl(px, N, spread_px, tgt_ann=0.10):
    seg=(px.index.to_series().diff()>pd.Timedelta(days=5)).cumsum()
    out=[]
    for _,p in px.groupby(seg):
        if len(p)<N+80: continue
        r=np.log(p).diff()
        sig=np.sign(np.log(p).shift(1)-np.log(p).shift(1+N))
        vol=r.shift(1).ewm(span=60,min_periods=40).std()
        w=(sig*(tgt_ann/np.sqrt(252))/vol).clip(-5,5)
        cost=w.diff().abs()*(spread_px/p)
        out.append((w*r-cost).dropna())
    return pd.concat(out) if out else pd.Series(dtype=float)
def portfolio(pnls, tgt_ann=0.08):
    D=pd.concat(pnls,axis=1)
    k=D.notna().sum(axis=1); P=D.mean(axis=1)[k>0]
    vol=P.shift(1).ewm(span=60,min_periods=40).std()
    lev=((tgt_ann/np.sqrt(252))/vol).clip(0,4)
    return (P*lev).dropna()
def stats(x):
    yrs=len(x)/252; ann=x.mean()*252; v=x.std()*np.sqrt(252); sr=ann/v
    eq=x.cumsum(); dd=(eq-eq.cummax()).min()
    return dict(years=round(yrs,1),ann_ret_pct=ann*100,vol_pct=v*100,sharpe=sr,t=sr*np.sqrt(yrs),maxDD_pct=dd*100)
def ftmo(x, target=10, dloss=3, trail=10):
    res=[]; idx=x.index
    starts=[i for i in range(len(x)) if i==0 or idx[i].month!=idx[i-1].month]
    for s0 in starts:
        bal=0.0; peak=0.0; days=[]; outcome='open'
        for j in range(s0,len(x)):
            r=x.iloc[j]*100; days.append(r)
            if r<=-dloss: outcome='fail'; break
            bal+=r; peak=max(peak,bal)
            if bal<=peak-trail: outcome='fail'; break
            pos=sum(d for d in days if d>0)
            if bal>=target and max(days)<=0.5*pos: outcome='pass'; break
        res.append((outcome,len(days)))
    R=pd.DataFrame(res,columns=['o','days']); done=R[R.o!='open']
    return dict(challenges=len(done),pass_pct=(done.o=='pass').mean()*100,median_days_to_pass=done[done.o=='pass'].days.median())
