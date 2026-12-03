# "Sniper": 4h swing high/low swept -> 15m FVG forms in the reversal -> limit at FVG edge, 10 pip stop / 15 pip TP
import sys, numpy as np, pandas as pd, scanner as S, warnings; warnings.filterwarnings('ignore')
d, sp, name, FTF, WIN = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5])
pip=1e-4; STOP=10*pip; TP=15*pip; MAXH=60*24*5; LOOK=60*24*20
m1=S.load(d); H,L=m1.h.values,m1.l.values; t=m1.index; n=len(H); tv=t.values
piv=[]; f15=[]
for _,part in m1.groupby(S.segments(m1).values):
    b=S.resample(part,'4h',offset='1h')
    Hh,Lh=b.h.values,b.l.values
    for i in range(2,len(b)-2):
        conf=b.index[i+2]+pd.Timedelta('4h')
        if Hh[i]==Hh[i-2:i+3].max(): piv.append((conf,Hh[i],1))
        if Lh[i]==Lh[i-2:i+3].min(): piv.append((conf,Lh[i],-1))
    q=S.resample(part,FTF); f15.append(q)
q=pd.concat(f15); qh,ql=q.h.values,q.l.values; qs=q.index.values
qend=np.searchsorted(tv,(q.index+pd.Timedelta(FTF)).values)   # minute idx where bar is complete
P=pd.DataFrame(piv,columns=['conf','lvl','kind']).drop_duplicates()
P['ci']=np.searchsorted(tv,pd.DatetimeIndex(P.conf).values)
rows=[]
for ci,lvl,kd in zip(P.ci.values,P.lvl.values,P.kind.values):
    if ci>=n-1: continue
    seg=H[ci:ci+LOOK] if kd==1 else L[ci:ci+LOOK]
    hit=np.nonzero(seg>lvl)[0] if kd==1 else np.nonzero(seg<lvl)[0]
    if len(hit)==0: continue
    sw=ci+hit[0]
    if tv[sw]-tv[ci] > np.timedelta64(20,'D'): continue
    side=-kd   # swept high -> short
    k0=np.searchsorted(qs,tv[sw],side='right')-1     # 15m bar containing the sweep
    endt=tv[sw]+np.timedelta64(WIN,'m')
    order=None; strict_order=None; filled=None
    k=k0+1
    while k<len(qs) and qs[k]<endt and filled is None:
        # FVG completes at end of bar k (needs bars k-2..k, middle bar at/after sweep bar)
        if k-1>=k0:
            if side==-1 and ql[k-2]>qh[k]: order=(qh[k], qh[k]>=lvl)
            if side== 1 and qh[k-2]<ql[k]: order=(ql[k], ql[k]<=lvl)
        a=qend[k]; b_=qend[k+1] if k+1<len(qs) else n
        if order is not None and a<n:
            e=order[0]
            seg2=H[a:b_]>=e if side==-1 else L[a:b_]<=e
            w=np.nonzero(seg2)[0]
            if len(w): filled=(a+w[0],e,order[1])
        k+=1
    if filled is None: continue
    j,e,strict=filled
    st=e-side*STOP; tp=e+side*TP
    hh,ll=H[j:j+MAXH],L[j:j+MAXH]
    sl_hit=np.nonzero(hh>=st if side==-1 else ll<=st)[0]; tp_hit=np.nonzero(ll<=tp if side==-1 else hh>=tp)[0]
    s1=sl_hit[0] if len(sl_hit) else 10**9; t1=tp_hit[0] if len(tp_hit) else 10**9
    if s1==10**9 and t1==10**9: continue
    win = t1<s1   # same minute = loss
    pips=(15 if win else -10)-sp
    rows.append((t[j],side,strict,pips))
R=pd.DataFrame(rows,columns=['t','side','strict','pips']).drop_duplicates('t'); R['pair']=name
R.to_pickle(f'sniper{FTF}_{name}.pkl'); print(name,len(R),'done')
