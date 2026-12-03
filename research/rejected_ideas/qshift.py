import pandas as pd, numpy as np, trend as TR, warnings; from scipy import stats; warnings.filterwarnings('ignore')
P={'EURUSD':['data_eurfresh'],'GBPUSD':['data_gbpfresh','data_gbp_old','data_gbp'],'AUDUSD':['data_aud','data_audfresh'],'NZDUSD':['data_nzdfresh'],
   'USDCHF':['data_chffresh'],'USDCAD':['data_cad'],'EURJPY':['data_eurjpy'],'GBPJPY':['data_gbpjpy']}
rows=[]; trades=[]
for p,ds in P.items():
    px=TR.daily(['./'+d for d in ds]); px.index=px.index.tz_localize(None); px=px[~px.index.duplicated()].sort_index()
    for off,lab in ((0,'calendar'),(1,'shift+1m'),(2,'shift+2m')):
        q=px.resample(f'QS-{["JAN","FEB","MAR"][off]}').agg(['first','last','count']); q=q[q['count']>45]
        r=np.log(q['last']/q['first'])
        # only consecutive quarters
        cons=(q.index.to_series().diff()<=pd.Timedelta(days=95)).values
        prev=r.shift(1); ok=cons&prev.notna().values
        flip=(np.sign(r)!=np.sign(prev))[ok]
        rows.append((p,lab,ok.sum(),flip.mean(),np.corrcoef(r[ok],prev[ok])[0,1]))
        if lab=='calendar': trades+=list((-np.sign(prev[ok])*r[ok]).values)
D=pd.DataFrame(rows,columns=['pair','split','n','flip','corr'])
print(D[D.split=='calendar'].round(3).to_string(index=False))
for s,g in D.groupby('split'):
    n=g.n.sum(); k=(g.flip*g.n).sum(); pv=stats.binomtest(int(round(k)),int(n),0.5,alternative='greater').pvalue
    print(f"{s:9s} pooled: {n} quarter pairs | flip {k/n*100:.1f}% (p={pv:.2f}) | pairs flipping >50%: {(g.flip>0.5).sum()}/8 | avg corr {g['corr'].mean():+.3f}")
t=np.array(trades)*100; print(f"fade-last-quarter trade: n {len(t)} | avg {t.mean():+.2f}% per quarter | t {t.mean()/t.std()*np.sqrt(len(t)):+.2f}")
