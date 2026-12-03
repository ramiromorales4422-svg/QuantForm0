import sys, numpy as np, pandas as pd, scanner as S, warnings; warnings.filterwarnings('ignore')
d, name = sys.argv[1], sys.argv[2]; pip=1e-4; sp=1.0*pip; W=10
GB=np.array([3,11,17,29,41,47,53,59,71,83]); NG=np.array([23,35,65,77])
m1=S.load(d); H,L,C=m1.h.values,m1.l.values,m1.c.values; n=len(H)
t=m1.index; hr=t.hour.values; mn=t.minute.values; ssum=hr+mn
rmax=pd.Series(H).rolling(2*W+1,center=True).max().values; rmin=pd.Series(L).rolling(2*W+1,center=True).min().values
# also require bars are contiguous (no gaps) around swing
cont=np.r_[False,np.diff(t.values).astype('timedelta64[m]').astype(int)==1]
bearF=np.zeros(n,bool); bullF=np.zeros(n,bool); bearF[2:]=L[:-2]>H[2:]; bullF[2:]=H[:-2]<L[2:]
bi=np.nonzero(bearF)[0]; ui=np.nonzero(bullF)[0]
rows=[]
for side,swing,fv in ((-1,np.nonzero(H==rmax)[0],bi),(1,np.nonzero(L==rmin)[0],ui)):
    for i in swing:
        if i<W or i+W+1500>=n or not cont[i]: continue
        c=i+W   # swing confirmed
        p=np.searchsorted(fv,i+1)     # first FVG whose 3rd bar is after the swing bar
        if p>=len(fv): continue
        k=fv[p]
        if k-i>60 or k<i+2: continue
        start=max(k+1,c+1)
        if side==-1: e=H[k]; stop=H[i]+0.5*pip
        else: e=L[k]; stop=L[i]-0.5*pip
        risk=abs(stop-e)
        if risk<3*pip or risk>30*pip: continue
        seg=H[start:start+60]>=e if side==-1 else L[start:start+60]<=e
        f=np.nonzero(seg)[0]
        if not len(f): continue
        j=start+f[0]; tp=e+side*2*risk
        hh,ll=H[j:j+1440],L[j:j+1440]
        sl=np.nonzero(hh>=stop if side==-1 else ll<=stop)[0]; tg=np.nonzero(ll<=tp if side==-1 else hh>=tp)[0]
        s1=sl[0] if len(sl) else 10**9; t1=tg[0] if len(tg) else 10**9
        if s1<=t1 and s1<10**9: R=-1.0
        elif t1<10**9: R=2.0
        else: R=side*(C[min(j+1439,n-1)]-e)/risk
        rows.append((t[i],hr[i],ssum[i],side,R,R-sp/risk))
X=pd.DataFrame(rows,columns=['t','hour','s','side','Rgross','R']).drop_duplicates(['t','side'])
for tol in (1,2):
    X[f'gb{tol}']=(np.abs(X.s.values[:,None]-GB[None,:])<=tol).any(1)
    X[f'ng{tol}']=(np.abs(X.s.values[:,None]-NG[None,:])<=tol).any(1)
X['pair']=name; X.to_pickle(f'gb3_{name}.pkl'); print(name,len(X),'done')
