import sys, numpy as np, pandas as pd, scanner as S, htfsweep as HS, exits as E, warnings; warnings.filterwarnings('ignore')
d, sp, lab, y0, y1, outp = sys.argv[1], float(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
dirs=[d]; pip=1e-4
m1=S.load(d); H,L,C=m1.h.values,m1.l.values,m1.c.values
t1,t2,k={'1h':('1h','4h',1),'2h':('2h','8h',2),'4h':('4h','1D',4)}[lab]
HOLD=int(7200*k)
X=HS.run(m1,dirs,pip,sp*pip,hold=HOLD,wait=int(240*k),raw=True,tf1=t1,tf2=t2,swing_look=int(60*24*20*k),align17=True)
X=X[~X.atr1.isna()&(X.atr1>3*pip)&X.hi_vol].reset_index(drop=True)
E.HOLD=HOLD; E.CH=max(2,int(300/k))
ok,R=E.evaluate(X.j.values,X.entry.values,X.side.values.astype(float),X.atr1.values,X.travel.values,H,L,C,sp*pip,'D')
Y=X[ok].copy(); Y['R']=R; Y['robot']=lab; Y=Y[(Y.t.dt.year>=y0)&(Y.t.dt.year<=y1)]
Y[['robot','t','R']].to_pickle(outp); print(lab,len(Y),'done')
