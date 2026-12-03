# iid daily simulation of FTMO 2-step using fresh-data trades only
import pandas as pd, numpy as np
D=[pd.read_pickle('fresh_eur.pkl')[['robot','R']], (lambda g:g[g.robot!='RAM'])(pd.read_pickle('fresh_gbp.pkl'))[['robot','R']]]
for p in ('nzd','aud','chf'): D+=[pd.read_pickle(f'fresh_{p}_{r}.pkl')[['robot','R']] for r in ('1h','2h','4h')]
A=pd.concat(D); PY=20+10+19+9+27   # pair-years of fresh data
rate={r:(A.robot==r).sum()/PY for r in ('1h','2h','4h')}   # trades per pair per year
pool={r:A.R[A.robot==r].values for r in rate}
rng=np.random.default_rng(7)
def sim(n_full, n_4honly, edge_scale=1.0, risk=0.005, N=4000, maxdays=252*3):
    lam={r:rate[r]*n_full/252 for r in rate}; lam['4h']+=rate['4h']*n_4honly/252
    out=[]
    for _ in range(N):
        bal=start=peak=1.0; phase=0; res=('timeout',maxdays)
        for d in range(maxdays):
            dstart=bal
            for r in ('1h','2h','4h'):
                for _ in range(rng.poisson(lam[r])):
                    R=rng.choice(pool[r]); R=R-(1-edge_scale)*pool[r].mean()
                    dd=bal/peak-1; s=1 if dd>-.03 else (.5 if dd>-.05 else .25)
                    bal*=1+risk*s*R; peak=max(peak,bal)
                    if bal/dstart-1<=-0.05 or bal<=0.90*start: res=('fail',d); break
                else: continue
                break
            if res[0]=='fail': break
            if phase==0 and bal>=1.10: phase=1; bal=start=peak=1.0
            elif phase==1 and bal>=1.05: res=('pass',d); break
        out.append(res)
    r=pd.DataFrame(out,columns=['r','d']); p=r[r.r=='pass']
    return f"pass {(r.r=='pass').mean()*100:3.0f}% | fail {(r.r=='fail').mean()*100:3.0f}% | timeout(3y) {(r.r=='timeout').mean()*100:3.0f}% | median {p.d.median()/21:4.1f} months"
print({k:round(v,1) for k,v in rate.items()}, 'trades/pair/yr; pooled avg', round(A.R.mean(),3))
for lab,nf,n4 in (('current: 6 majors + EURJPY/GBPJPY 4h',6,2),('+ USD/CHF (all robots)',7,2)):
    for es,el in ((1,'fresh edge'),(0.5,'half edge')):
        print(f"{lab:38s} {el:10s} {sim(nf,n4,es)}")
