import pandas as pd, numpy as np, scanner as S, warnings; warnings.filterwarnings('ignore')
pip=1e-4; N=20; cost=1.0*pip
def h1(d):
    m=S.load(d); b=m.resample('1h').agg({'o':'first','h':'max','l':'min','c':'last'}).dropna(); return b
E=h1('./data_eurfresh'); G=h1('./data_gbpfresh')
idx=E.index.intersection(G.index); E=E.loc[idx]; G=G.loc[idx]
cont=np.r_[False,(np.diff(idx.values).astype('timedelta64[h]').astype(int)<=3)]
rows=[]
def run(A,B,name):
    Ah,Al,Ac=A.h.values,A.l.values,A.c.values; Bh,Bl=B.h.values,B.l.values; n=len(Ah)
    pAh=pd.Series(Ah).shift(1).rolling(N).max().values; pAl=pd.Series(Al).shift(1).rolling(N).min().values
    pBh=pd.Series(Bh).shift(1).rolling(N).max().values; pBl=pd.Series(Bl).shift(1).rolling(N).min().values
    last={1:-99,-1:-99}
    for t in range(N+1,n-50):
        if not cont[t]: continue
        for side,sweptA,sweptB in ((-1,Ah[t]>pAh[t],Bh[t]>pBh[t]),(1,Al[t]<pAl[t],Bl[t]<pBl[t])):
            if not sweptA or t-last[side]<5: continue
            last[side]=t
            e=Ac[t]; stop=(Ah[t]+0.5*pip) if side==-1 else (Al[t]-0.5*pip); risk=abs(stop-e)
            if risk<3*pip: continue
            tp=e+side*2*risk; R=None
            for k in range(t+1,t+49):
                hit_s=Ah[k]>=stop if side==-1 else Al[k]<=stop; hit_t=Al[k]<=tp if side==-1 else Ah[k]>=tp
                if hit_s: R=-1.0; break
                if hit_t: R=2.0; break
            if R is None: R=side*(Ac[t+48]-e)/risk
            rows.append((idx[t],name,side,'SMT' if not sweptB else 'both swept',R-cost/risk))
run(E,G,'EUR'); run(G,E,'GBP')
X=pd.DataFrame(rows,columns=['t','pair','side','kind','R'])
f=lambda x: f"n {len(x):5d} | avg {x.mean():+.3f}R | t {x.mean()/x.std()*np.sqrt(len(x)):+.1f} | win {(x>0).mean()*100:.0f}%"
for k,g in X.groupby('kind'): print(f"{k:11s} {f(g.R)}")
for p,g in X.groupby('pair'):
    a=g.R[g.kind=='SMT']; b=g.R[g.kind=='both swept']; print(f"  {p}: SMT {a.mean():+.3f}R ({len(a)}) vs both {b.mean():+.3f}R ({len(b)})")
a=X.R[X.kind=='SMT']; b=X.R[X.kind=='both swept']; d=a.mean()-b.mean(); se=np.sqrt(a.var()/len(a)+b.var()/len(b))
print(f"SMT minus no-divergence: {d:+.3f}R (t {d/se:+.1f})")
