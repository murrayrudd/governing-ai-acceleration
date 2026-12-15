"""Generate new paths from the technology reconstruction and evaluate every switch date."""
import sys, os
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import numpy as np
import pandas as pd
from plan import BASE,PLAN,PARTS
from engine import audit
from engine.deadlines import equation
from engine.direct_check import direct
def fit(t):
    s,l,c=t.s,t.lam,t.c
    if t.family=='constant':
        v,b,y,e,_,_=audit.const_fit(audit.T,audit.Y,l*(s*audit.K+(1-s)*audit.L))
    else:
        v,b,y,e=audit.rising_fit(audit.T,audit.Y,s,l,c,t.sigma)
    state=dict(v=v,b_tilde=b,A0=y,RMSE=e,beta=l*s-c*b)
    return state
def eligible(w,d,sub):
    opening=d.open_day.to_numpy(int)
    t0=d.base_300.to_numpy()
    dates=opening[:,None]+np.arange(365)[None,:]
    u=t0[:,None]+np.where(dates<t0[:,None],w,14)
    i,j=np.where(dates+14<t0[:,None])
    order=np.argsort(t0[i],kind='stable')
    for k in range(0,len(i),768):
        ix=order[k:k+768]; x,y=i[ix],j[ix]
        u[x,y]=equation(d.iloc[x],dates[x,y],np.full(len(x),w,int),sub)[0]+w
    assert np.max(np.diff(u,axis=1))<1e-5
    assert (u>=t0[:,None]+14-1e-5).all()
    return u
def _fit(row):
    return fit(SimpleNamespace(**row))
def _jobs(d,w,sub):
    return eligible(w,d,sub)
def paths(part,out):
    a=pd.read_csv(PLAN/'paths.csv',float_precision='round_trip').query('part==@part').reset_index(drop=True)
    workers=int(os.getenv('WP1_WORKERS','5'))
    pool=ProcessPoolExecutor(max_workers=workers)
    d=pd.concat([a,pd.DataFrame(list(pool.map(_fit,a.to_dict('records'),chunksize=8)))],axis=1)
    d[['Ap','vp','sp']]=[audit.policy_state(t) for t in d.itertuples()]
    n=len(d)
    assert d.Ap.max()<225 and np.isfinite(d.Ap).all()
    t=equation(d,np.zeros(n,int),np.full(n,14),4,[225,240,250,260,300])
    d[['base_225','base_240','base_250','base_260','base_300']]=t.T
    d['open_day']=(14*np.ceil(t[0]/14)).astype(int)
    assert (np.diff(t,axis=0)>0).all()
    d.to_csv(out/'fitted.csv',index=False,float_format='%.17g')
    print(part,'refitted',n,'paths',flush=True)
    checks=[]
    results={}
    for w in (60,90):
        chunks=[d.iloc[i:i+48] for i in range(0,n,48)]
        jobs={k:[pool.submit(_jobs,chunk,w,k) for chunk in chunks] for k in (4,2)}
        u,half=(np.vstack([j.result() for j in jobs[k]]) for k in (4,2))
        delta=abs(half-u)
        assert delta.max()<.002
        results['u'+str(w)]=u
        results['h'+str(w)]=half
        for f in ['constant','rising']:
            for b in sorted(d.block.unique()):
                ids=np.where((d.family==f)&(d.block==b))[0]
                ii,jj=np.unravel_index(delta[ids].argmax(),delta[ids].shape)
                i=ids[ii]; r=d.iloc[i]; actual=direct(r,int(r.open_day+jj),w)
                actual+=w if (r.open_day+jj<r.base_300) else 14
                err=abs(actual-u[i,jj])
                assert err<.0005
                checks.append(dict(family=f,block=b,wait=w,path=r.path,offset=jj,
                  max_step_difference_days=delta[i,jj],adaptive_difference_days=err))
        print(w,'max step difference',delta.max(),flush=True)
    pool.shutdown()
    assert np.all(results['u90']>=results['u60']-1e-5)
    pd.DataFrame(checks).to_csv(out/'solver_checks.csv',index=False)
    np.savez_compressed(out/'first_use.npz',path=d.path.to_numpy(str),**results)
if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in PARTS:raise SystemExit('Select pilot, discovery, or validation.')
    part=sys.argv[1]
    if part=='validation' and not (BASE/'discovery'/'frozen.json').exists():raise SystemExit('Freeze discovery definitions before evaluation.')
    p=BASE/part;p.mkdir(exist_ok=True)
    paths(part,p)
