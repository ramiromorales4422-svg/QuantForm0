import pandas as pd, numpy as np, trend as TR, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
src={'EUR':('./data_eurfresh',pd.read_pickle('fresh_eur.pkl')),
     'GBP':('./data_gbpfresh',(lambda g:g[g.robot!='RAM'])(pd.read_pickle('fresh_gbp.pkl'))),
     'NZD':('./data_nzdfresh',None),'AUD':('./data_audfresh',None),'CHF':('./data_chffresh',None)}
rows=[]
for p,(d,T) in src.items():
    if T is None: T=pd.concat([pd.read_pickle(f'fresh_{p.lower()}_{r}.pkl') for r in ('1h','2h','4h')])
    px=TR.daily([d]); px.index=px.index.tz_localize(None); r=np.log(px).diff()
    vol=r.rolling(20).std()
    volpct=vol.rolling(504,min_periods=250).apply(lambda s:(s[:-1]<s[-1]).mean(),raw=True)
    tstr=(np.log(px)-np.log(px).shift(60)).abs()/(vol*np.sqrt(60))
    er=(np.log(px)-np.log(px).shift(20)).abs()/r.abs().rolling(20).sum()
    F=pd.DataFrame({'volpct':volpct,'trend':tstr,'eff':er}).shift(1)   # known before the day
    t=pd.to_datetime(T.t).dt.tz_convert(None); day=(t-pd.Timedelta(hours=17)).dt.normalize()
    X=F.reindex(day.values).reset_index(drop=True); X['R']=T.R.values; X['year']=t.dt.year.values+t.dt.dayofyear.values/365; X['pair']=p
    rows.append(X)
A=pd.concat(rows).dropna(); print(len(A),'trades with regime data')
f=lambda x: f"n {len(x):5d} | avg {x.mean():+.3f}R | t {x.mean()/x.std()*np.sqrt(len(x)):+.1f}"
for c,lab in (('volpct','Volatility (vs last 2 yrs)'),('trend','Trend strength (60d)'),('eff','Choppiness (20d efficiency; low=choppy)')):
    A['q']=pd.qcut(A[c],3,labels=['low','mid','high']); print('\n'+lab)
    for q,g in A.groupby('q'): print(f"   {q:4s} {f(g.R)}")
    # does the mix of regimes differ by era?
A['era']=pd.cut(A.year,[1999,2008,2015,2027],labels=['2000-07','2008-14','2015-26'])
print('\nAverage regime values by era (are recent years a different regime?)')
print(A.groupby('era')[['volpct','trend','eff']].mean().round(2).to_string())
Z=A[['volpct','trend','eff','year']].copy(); Z=(Z-Z.mean())/Z.std(); Z=sm.add_constant(Z)
for cols,lab in ((['const','year'],'year only'),(['const','year','volpct','trend','eff'],'year + regimes')):
    m=sm.OLS(A.R.values,Z[cols]).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(pd.Series(A.year.values).astype(int).astype(str)+'-'+(((A.year.values%1)*12).astype(int)).astype(str))[0]})
    print(f"\n{lab}: "+' | '.join(f"{k} {m.params[k]:+.3f} (t {m.tvalues[k]:+.1f})" for k in cols if k!='const'))
