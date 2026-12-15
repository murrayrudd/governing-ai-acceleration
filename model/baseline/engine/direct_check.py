"""Independent numerical cross-check using the original score equation.
Compare 14-day baseline and switch dates against the inverse solver.
"""
from math import exp,log,log1p,expm1
from bisect import bisect_left
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from .deadlines import ROOT
def direct(row,start,w):
    # Time in days. Integrate A (not H) using adaptive DOP853 and dense output.
    # Subdivide at slope changes and into segments no longer than 14 days.
    A=row.Ap
    stop=[]
    pieces=[]
    def old(q):
        if q<=0: return row.Ap
        j=min(len(pieces)-1,bisect_left(stop,q))
        assert q<=stop[j]+1.e-7
        return float(pieces[j](q)[0])
    def rate(t,x):
        if t<=start+14:
            q=t-14
        elif t<=start+w:
            q=start
        else:
            q=t-w
        z=(old(q)-row.Ap)/row.c+log(2.5)*t/365.25
        rho=1-1/row.sigma
        lnR=log(2)*t/365.25 + (log1p(row.sp*expm1(rho*z))/rho if rho else row.sp*z)
        return [row.vp/365.25*exp(row.lam*lnR-row.beta*(x[0]-row.Ap)/row.c)]
    def goal(t,x): return x[0]-300
    goal.terminal=True
    breaks=sorted(set(list(range(0,2114,14))+[start+14,start+w]))
    for t0,t1 in zip(breaks,breaks[1:]):
        s=solve_ivp(rate,[t0,t1],[A],rtol=2e-12,atol=2e-12,method='DOP853',
                    events=goal,dense_output=True,max_step=3.)
        assert s.success
        if s.status: return s.t_events[0][0]
        A=float(s.y[0,-1])
        stop.append(t1)
        pieces.append(s.sol)
    raise RuntimeError
def main():
    d=pd.read_csv(ROOT/'cases.csv')
    a=pd.read_csv(ROOT/'deadlines.csv').query('gain_target_days==90')
    rows=[]
    for case in (1,19,46,90,150,186,216):
        row=d.iloc[case-1]
        b=direct(row,0,14)
        for w in (60,90):
            ref=a[(a.case==case)&(a.wait_days==w)].iloc[0]
            assert abs(b-ref.base_crossing_day)<.002
            last=int(ref.last_feasible_day)
            for t in ([last,last+1] if last>=0 else [0]):
                gain=direct(row,t,w)-b
                target=ref.gain_on_last_day if t==last else ref.gain_one_day_later_or_day_zero_if_infeasible
                rows.append([case,w,t,gain,target,abs(gain-target)])
                assert (gain>=90)==(t==last)
    out=pd.DataFrame(rows,columns=['case','wait_days','switch_day','direct_gain','transformed_gain','abs_error_days'])
    print('Direct checks:',len(out),'maximum absolute difference in days',out.abs_error_days.max())
    assert out.abs_error_days.max()<.002
    out.to_csv(ROOT/'solver_check.csv',index=False,float_format='%.12g')
if __name__=='__main__':
    main()
