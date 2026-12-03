import numpy as np, pandas as pd, scanner as S, htfsweep as HS, exits as E, fvg1m as F, trend as TR, warnings; warnings.filterwarnings('ignore')
dirs=['./data_gbpfresh']; pip=1e-4; sp=1.0
m1=S.load(dirs[0]); H,L,C=m1.h.values,m1.l.values,m1.c.values; t=m1.index; n=len(H)
out=[]
for lab,t1,t2,k in (('1h','1h','4h',1),('2h','2h','8h',2),('4h','4h','1D',4)):
    HOLD=int(7200*k)
    X=HS.run(m1,dirs,pip,sp*pip,hold=HOLD,wait=int(240*k),raw=True,tf1=t1,tf2=t2,swing_look=int(60*24*20*k),align17=True)
    X=X[~X.atr1.isna()&(X.atr1>3*pip)&X.hi_vol].reset_index(drop=True)
    E.HOLD=HOLD; E.CH=max(2,int(300/k))
    ok,R=E.evaluate(X.j.values,X.entry.values,X.side.values.astype(float),X.atr1.values,X.travel.values,H,L,C,sp*pip,'D')
    Y=X[ok].copy(); Y['R']=R; Y['robot']=lab; out.append(Y[['robot','t','R']]); print(lab,len(Y),flush=True)
# RAM: two 4h swing highs/lows taken within 4h -> trade WITH the move, 1:4
E.HOLD=7200; E.CH=300; piv=[]; a1=[]
for _,part in m1.groupby(S.segments(m1).values):
    b1=S.resample(part,'1h')
    if len(b1)<30: continue
    a1.append(pd.Series(S.atr(b1).values,index=b1.index+pd.Timedelta('1h')))
    b=S.resample(part,'4h'); Hh,Lh=b.h.values,b.l.values
    for i in range(2,len(b)-2):
        conf=b.index[i+2]+pd.Timedelta('4h')
        if Hh[i]==Hh[i-2:i+3].max(): piv.append((conf,Hh[i],1))
        if Lh[i]==Lh[i-2:i+3].min(): piv.append((conf,Lh[i],-1))
s_=pd.concat(a1).sort_index(); s_=s_[~s_.index.duplicated()]; atr1=s_.reindex(t,method='ffill').values
P=pd.DataFrame(piv,columns=['conf','lvl','kind']).drop_duplicates(['lvl','kind','conf'])
P['ci']=np.searchsorted(t,pd.DatetimeIndex(P.conf)); P=P[P.ci<n-1].reset_index(drop=True)
rows=[]
for kd in (1,-1):
    q=P[P.kind==kd]; f=F.first_touch(q.lvl.values+kd*1e-9,q.ci.values,H,L,np.zeros(n,int),kd==-1,maxlook=60*24*30)
    ev=sorted([(sw,lv) for sw,lv in zip(f,q.lvl.values) if sw>0]); last=-10**9; ps=None; pl=None
    for sw,lv in ev:
        if ps is not None and sw-ps<=240 and lv!=pl and sw-last>240 and not np.isnan(atr1[sw]) and sw+E.HOLD+3<n:
            rows.append((sw+1,lv+kd*0.5*pip,kd,-kd,atr1[sw])); last=sw
        ps,pl=sw,lv
X=pd.DataFrame(rows,columns=['j','entry','side','travel','atr1']).drop_duplicates('j'); X=X[X.atr1>3*pip].reset_index(drop=True); X['t']=t[X.j.values]
px=TR.daily(dirs); px.index=px.index.tz_localize(None); pv=px.values; pi=px.index.values
d=(X.t-pd.Timedelta(hours=17)).dt.tz_localize(None).dt.normalize().values
kk=np.searchsorted(pi,d); v=kk>=62; k2=np.where(v,kk,62); lst=pv[k2-1]; sg=np.sign
X=X[(np.where(v,4*sg(lst-pv[k2-61])+3*sg(lst-pv[k2-21])+2*sg(lst-pv[k2-6])+sg(lst-pv[k2-2]),0)*X.side>=7)].reset_index(drop=True)
ok,R=E.evaluate(X.j.values,X.entry.values,X.side.values.astype(float),X.atr1.values,X.travel.values.astype(float),H,L,C,sp*pip,'G')
Y=X[ok].copy(); Y['R']=R; Y['robot']='RAM'; out.append(Y[['robot','t','R']]); print('RAM',len(Y))
A=pd.concat(out); A=A[(A.t.dt.year>=2006)&(A.t.dt.year<=2015)]; A.to_pickle('fresh_gbp.pkl')
def st(x): return f"n {len(x):4d} | avg {x.mean():+.3f}R | t {x.mean()/x.std()*np.sqrt(len(x)):+.1f} | win {(x>0).mean()*100:.0f}% | total {x.sum():+.0f}R"
print()
for r in ('1h','2h','4h','RAM'): print(f"{r:4s} {st(A.R[A.robot==r])}")
core=A.R[A.robot!='RAM']; print(f"CORE combined {st(core)}")
