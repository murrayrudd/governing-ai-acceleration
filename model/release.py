"""Lift the lab's 14-day delay at opening. Time is measured from January 1, 2027.
Before opening: transform the fitted score as in baseline/engine/deadlines.py.
After opening: integrate time as a function of normalized score gain.
An independent check instead integrates the original score in calendar time.
"""
from pathlib import Path
from math import exp,log,log1p,expm1
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp,cumulative_simpson
Y=365.25
ROOT=Path(__file__).resolve().parent

def opening(frame,sub):
    ap,v,s,b,c,lam,start=frame[['Ap','vp','sp','beta','c','lam','open_day']].to_numpy().T
    rising=(frame.family=='rising').to_numpy()
    a=1-1/1.1
    assert np.all(frame.open_day%14==0)
    score=np.full(len(frame),np.nan)
    n=14*sub
    vintage=np.zeros((n+1,len(frame))); last=np.zeros(len(frame))
    for day in range(0,int(start.max()),14):
        t=(day+np.arange(n+1)[:,None]/sub)/Y
        z=vintage+np.log(2.5)*t
        lnR=np.log(2)*t + np.where(rising,np.log1p(s*np.expm1(a*z))/a,s*z)
        H=last+cumulative_simpson(np.exp(lam*lnR),axis=0,dx=1/(Y*sub),initial=0)
        end=(start==day+14)
        # Paths cease to advance once the review opens.
        live=start>day
        vintage[:,live]=np.log1p(b[live]*v[live]*H[:,live]/c[live])/b[live]
        score[end]=ap[end]+c[end]*vintage[-1,end]
        last[live]=H[-1,live]
    assert np.all((score>=225-1e-7)&(score<300))
    return score

def unrestricted(frame,sub=4):
    ap,v,s,b,c,lam,start=frame[['Ap','vp','sp','beta','c','lam','open_day']].to_numpy().T
    rising=(frame.family=='rising').to_numpy()
    a=1-1/1.1
    init=opening(frame,sub)
    def dt(x,t):
        gain=(init+(300-init)*x-ap)/c
        z=gain+np.log(2.5)*t/Y
        lnR=np.log(2)*t/Y+np.where(rising,np.log1p(s*np.expm1(a*z))/a,s*z)
        return (300-init)*Y/v*np.exp(b*gain-lam*lnR)
    sol=solve_ivp(dt,[0.,1.],start,method='DOP853',rtol=2e-12,atol=2e-12,max_step=.04)
    assert sol.success
    ans=sol.y[:,-1]
    assert np.all((ans>start)&(ans<=frame.base_300.to_numpy()+1.e-6))
    return init,ans

def direct_fast(r):
    # Evaluate score at successive 14-day boundaries with dense interpolation.
    a=1-1/r.sigma
    def speed(t,A,Q):
        z=(Q-r.Ap)/r.c+log(2.5)*t/Y
        lnR=log(2)*t/Y+(log1p(r.sp*expm1(a*z))/a if a else r.sp*z)
        return r.vp/Y*exp(r.lam*lnR-r.beta*(A-r.Ap)/r.c)
    val=r.Ap
    old=lambda t:r.Ap
    for d in range(0,r.open_day,14):
        sol=solve_ivp(lambda t,y:[speed(t,y[0],old(t-14))],[d,d+14],[val],
                      rtol=1e-12,atol=1e-12,max_step=2,method='DOP853',dense_output=True)
        assert sol.success
        old=lambda t,p=sol.sol:float(p(t)[0])
        val=sol.y[0,-1]
    def done(t,y):return y[0]-300
    done.terminal=True
    sol=solve_ivp(lambda t,y:[speed(t,min(y[0],310),min(y[0],310))],
                  [r.open_day,r.base_300+1],[val],events=done,rtol=1e-12,atol=1e-12,
                  max_step=1.,method='DOP853')
    assert sol.status==1
    return val,sol.t_events[0][0]

def prepare(part,out):
    frame=pd.read_csv(ROOT/'baseline'/part/'fitted.csv',float_precision='round_trip')
    sc,t=unrestricted(frame)
    _,t2=unrestricted(frame,2)
    a=frame[['path','family','block','open_day','base_300']].copy()
    a['score_open']=sc
    a['fast']=t
    a['saved_days']=frame.base_300+14-t
    a['change_at_half_day']=abs(t-t2)
    a['adaptive_error']=np.nan
    for _,g in a.groupby(['family','block']):
        for i in set([g.change_at_half_day.idxmax(),g.saved_days.idxmax()]):
            s2,talt=direct_fast(frame.iloc[i])
            assert abs(s2-sc[i])<1e-5
            a.loc[i,'adaptive_error']=abs(talt-t[i])
    assert a.adaptive_error.max()<1e-4 and a.change_at_half_day.max()<1.e-4
    print(part,'step',a.change_at_half_day.max(),'independent',a.adaptive_error.max(),flush=True)
    a.to_csv(out/(part+'_fast.csv'),index=False,float_format='%.17g')
    return a

if __name__=='__main__':
    import sys
    prepare(sys.argv[1],ROOT/'results')
