"""Inverse timing experiment based on Jones et al. (2026), equation 19.
Run with Python 3, NumPy, SciPy and pandas. No network access is needed.
All files are relative to this script. Day 0 = 2027-01-01.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_simpson
ROOT = Path(__file__).resolve().parent
B = 14
YEAR = 365.25
SCORES = [225,250,275,300]
W = [60,90]
GOALS = [30,90,180]
K,L=np.log(5.),np.log(2.)
RHO=1.-1./1.1
def equation(d,days,wait,sub,levels=(300,)):
    """Vectorized method of steps in the monotone H transform.
    Each model through the switch retains its initial eligibility schedule.
    The latest eligible vintage is max[0, min(D,t-B), t-W] (times in days).
    Nodal derivatives are known from previous blocks of at most B days.
    """
    lam,c,beta,A,v,s=d[['lam','c','beta','Ap','vp','sp']].to_numpy().T
    rise=(d.family=='rising').to_numpy()
    assert (wait>=B).all() and (days>=0).all() and np.all(np.abs(beta)>1.e-8)
    # H = c/(beta*v) [exp(beta*(score-A)/c) - 1]. Initial H=0.
    def H(a):
        return c/(beta*v)*np.expm1(beta*(a-A)/c)
    target=H(np.array(levels)[:,None])
    ceiling=H(300)
    assert np.all(target>0)
    n=len(d)
    step=B*sub
    assert step%2==0
    h=1/(YEAR*sub)
    j=np.arange(n)
    last=np.zeros(n)
    history=np.zeros((int(wait.max()*sub)+step+2,n))
    out=np.full_like(target,np.nan)
    for k in range(0,2100*sub,step):
        i=k+np.arange(step+1)[:,None]
        vintage=np.maximum(0,np.maximum(np.minimum(days*sub,i-step),i-wait*sub))
        assert np.max(vintage)<=k
        vintage_gain=history[vintage%len(history),j]
        t=i*h
        z=vintage_gain+(K-L)*t
        logR=L*t+np.where(rise,np.log1p(s*np.expm1(RHO*z))/RHO,s*z)
        f=np.exp(lam*logR)
        Hpath=last+cumulative_simpson(f,dx=h,axis=0,initial=0.)
        assert np.all(np.diff(Hpath,axis=0)>0)
        ii,jj=np.where((Hpath[-1]>=target)&np.isnan(out))
        if len(ii):
            Htar=target[ii,jj]
            p=(Hpath[:,jj]<Htar).sum(axis=0)
            assert (p>=1).all() and (p<=step).all()
            a=Hpath[p-1,jj]
            b=Hpath[p,jj]
            # Cubic Hermite interpolation of H to locate the first crossing.
            u=(Htar-a)/(b-a)
            for _ in range(3):
                z0=h*f[p-1,jj]
                z1=h*f[p,jj]
                f2=3*(b-a)-2*z0-z1
                f3=z0+z1-2*(b-a)
                u-=(a-Htar+u*(z0+u*(f2+u*f3)))/(z0+u*(2*f2+3*u*f3))
            assert (u>=-1.e-6).all() and (u<=1+1.e-6).all()
            out[ii,jj]=(k+p-1+u)/sub
        if np.isfinite(out).all():
            return out
        last=Hpath[-1]
        # After its last crossing the path is no longer used.
        gain=np.log1p(beta*v/c*np.minimum(Hpath[1:],ceiling))/beta
        history[(k+np.arange(1,step+1))%len(history)]=gain
    raise RuntimeError('Extend time horizon')

def inverse(d,sub=2):
    n=len(d)
    base=equation(d,np.zeros(n,int),np.full(n,B),sub,SCORES)
    assert np.all(np.diff(base,axis=0)>0)
    reference=pd.read_csv(ROOT/'crossings.csv').query("policy=='wait14d'")
    err=np.max(abs(reference[['months_to_'+str(x) for x in SCORES]].to_numpy().T*(YEAR/12)-base))
    assert err<.02,err
    w=np.repeat(W,n)
    f=pd.concat([d]*len(W),ignore_index=True)
    limit=equation(f,np.zeros(len(f),int),w,sub)[0]
    ref=np.tile(base[-1],len(W))
    assert np.min(limit-ref)>0
    print('Steps/day',sub,'max disagreement with the separate 14-day solver (days)',round(err,6),flush=True)
    # A switch after the target is reached cannot change its date.
    far=equation(f,np.ceil(ref).astype(int),w,sub)[0]
    assert np.max(abs(far-ref))<1.e-6
    n2=len(w)
    goal=np.repeat(GOALS,n2)
    waits=np.tile(w,len(GOALS))
    reference=np.tile(ref,len(GOALS))
    z=pd.concat([f]*len(GOALS),ignore_index=True)
    value=reference+goal
    # The eligibility date is nondecreasing in vintage. An earlier change
    # can only reduce the newest usable model. Thus feasible dates form a prefix.
    possible=np.tile(limit,len(GOALS))>=value
    lo=np.where(possible,0,-1)
    hi=np.where(possible,np.ceil(reference).astype(int),0)
    hit_lo=np.tile(limit,len(GOALS))
    hit_hi=np.where(possible,reference,hit_lo)
    def evaluate(active,day):
        return equation(z.loc[active],day[active],waits[active],sub)[0]
    iterations=0
    while np.any(hi-lo>1):
        work=hi-lo>1
        mid=(hi+lo)//2
        hits=evaluate(work,mid)
        assert np.all(hits<=hit_lo[work]+1.e-6) and np.all(hits>=hit_hi[work]-1.e-6)
        accept=np.zeros(len(lo),bool)
        accept[work]=hits>=value[work]
        reject=work & ~accept
        lo[accept]=mid[accept]
        hi[reject]=mid[reject]
        hit_lo[accept]=hits[accept[work]]
        hit_hi[reject]=hits[reject[work]]
        iterations+=1
    assert (hi-lo==1).all()
    assert (hit_hi<value).all() and np.all(hit_lo[possible]>=value[possible])
    r=pd.DataFrame({'case':np.tile(np.arange(1,n+1),len(GOALS)*len(W)),
          'family':z.family,'wait_days':waits,'gain_target_days':goal,
          'base_crossing_day':reference,'gain_if_immediate':np.tile(limit-ref,len(GOALS)),
          'last_feasible_day':lo,'gain_on_last_day':np.where(possible,hit_lo-reference,np.nan),
          'gain_one_day_later_or_day_zero_if_infeasible':hit_hi-reference})
    for x,y in zip(SCORES[:-1],base[:-1]):
        r['signal_'+str(x)]=np.tile(y,len(GOALS)*len(W))
    return r

def tables(r):
    rows=[]
    for (w,g),a in r.groupby(['wait_days','gain_target_days']):
        for level in SCORES[:-1]:
            correct=a['signal_'+str(level)].to_numpy()
            for cadence in [1,14,30]:
                for validation in [0,14,30]:
                    rec=np.ceil(correct/cadence).astype(int)*cadence+validation
                    for lag in [0,7,14,30,60,90]:
                        due=a.last_feasible_day.to_numpy()
                        unavailable=due<0
                        missed=(~unavailable)&(rec>due)
                        late=(rec<=due)&(rec+lag>due)
                        succeeds=(rec+lag<=due)
                        assert np.all(unavailable.astype(int)+missed+late+succeeds==1)
                        rows.append([w,g,level,cadence,validation,lag,unavailable.sum(),
                                     missed.sum(),late.sum(),succeeds.sum()])
    s=pd.DataFrame(rows,columns=['wait_days','gain_target_days','signal','review_every_days',
        'validation_days','implementation_days','infeasible_from_start','recognition_late',
        'binding_response_late','met_target'])
    # Equal dates imply the same total success count, whatever the delay labels.
    chk=s.assign(shift=s.validation_days+s.implementation_days)
    assert chk.groupby(['wait_days','gain_target_days','signal','review_every_days','shift']).met_target.nunique().max()==1
    for keys,q in s.groupby(['wait_days','gain_target_days','signal','review_every_days','validation_days']):
        assert (q.met_target.diff().dropna()<=0).all()
    return s

def main():
    d=pd.read_csv(ROOT/'cases.csv')
    assert len(d)==216
    a=inverse(d,2)
    r=inverse(d,4)
    assert np.array_equal(a.last_feasible_day,r.last_feasible_day)
    assert tables(a).equals(tables(r))
    print('All deadline classifications identical at 2 and 4 steps per day.')
    s=tables(r)
    r.to_csv(ROOT/'deadlines.csv',index=False,float_format='%.11g')
    s.to_csv(ROOT/'comparisons.csv',index=False)
    print(s.query('gain_target_days==90 and review_every_days==1 and validation_days==0 and implementation_days in [0,30,60]').to_string(index=False))
    print(s.query('wait_days==90 and signal==250 and review_every_days==14 and validation_days==14 and implementation_days in [7,30,60]').to_string(index=False))
if __name__=='__main__':
    main()
