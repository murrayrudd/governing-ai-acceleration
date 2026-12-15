"""Independent checks for Jones et al., Anthropic Institute WP 2026-04 (10 Dec 2026).
Reads frontier.csv in this folder. Regenerates the result CSVs. See README.md.
Times are in years from April 21, 2026. Uppercase A is the AECI level.
"""
from datetime import date, timedelta
from math import exp, log, log1p, expm1
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.integrate import solve_ivp, quad
from scipy.optimize import least_squares, brentq

HERE = Path(__file__).resolve().parent
ORIGIN = date(2026, 4, 21)
K, L = log(5), log(2)
def years(text):
    return (date.fromisoformat(text)-ORIGIN).days/365.25

def day(t):
    return (ORIGIN+timedelta(days=round(t*365.25))).isoformat()

POLICY, END = years("2027-01-01"), years("2029-01-01")
points = pd.read_csv(HERE/"frontier.csv")
T, Y = points.date.map(years).to_numpy(), points.aeci.to_numpy()

def rms(e):
    return np.sqrt(np.mean(e**2))

def save(rows, name):
    pd.DataFrame(rows).to_csv(HERE/(name+".csv"),index=False,float_format="%.10g")

# Eq. 10. Given the speed v at zero, compute the change in A after time t
# or the time needed for a change x. Zero b denotes exponential speed.
def gain(a,b,v,t):
    p = v*np.expm1(a*t)/a if abs(a)>1e-9 else v*t
    if abs(b)<1e-9:
        return p+0.5*b*p*p
    # Bound invalid trial steps of the nonlinear solver. Check final domains below.
    return -np.log1p(-np.minimum(0.999999,b*p))/b

def elapsed(a,b,v,x):
    p = -expm1(-b*x)/(b*v) if b else x/v
    return log1p(a*p)/a if a else p

def const_fit(t,y,a=None):
    # Profile out the additive intercept. Time zero for this fit is last release.
    def change(w,times):
        return gain(w[2] if a is None else a, w[1], w[0], times-t[-1])
    def resid(w):
        z = change(w,t)-y
        return z-z.mean()
    initial = [36,-.004,.57] if a is None else [33+(.48-a)*5,(.48-a)/22]
    opt = least_squares(resid,initial,xtol=1e-12,ftol=1e-12)
    assert opt.success
    v,b = opt.x[:2]
    aa = opt.x[2] if a is None else a
    assert v>0 and np.max(b*v*np.expm1(aa*(t-t[-1]))/aa)<1
    intercept = (y-change(opt.x,t)).mean()
    return v,b,intercept,rms(opt.fun),aa,lambda times:intercept+change(opt.x,times)

def breaks(t,y):
    # Continuous hinge, profiled over intervals between observations. At an
    # interior optimum the two unrestricted fitted lines cross in that interval.
    candidates = list(t[1:-1])
    for i in range(2,len(t)-1):
        m1,b1 = np.polyfit(t[:i],y[:i],1)
        m2,b2 = np.polyfit(t[i:],y[i:],1)
        if m1!=m2:
            c = (b1-b2)/(m2-m1)
            if t[i-1]<=c<=t[i]:
                candidates.append(c)
    def design(x,c):
        return np.column_stack((np.ones_like(x),x,np.maximum(x-c,0)))
    def fit(c):
        X = design(t,c)
        b = np.linalg.lstsq(X,y,rcond=None)[0]
        return rms(y-X@b),c,b
    rm,c,b = min(map(fit,candidates),key=lambda line:line[0])
    return b[1],sum(b[1:]),c,rm,lambda x:design(x,c)@b

def comparisons():
    rows = []
    for n in [18,17,16,15,14,13,12]:
        t,y = T[:n],Y[:n]
        first,second,c,rm,pred = breaks(t,y)
        v,b,z,r,a,q = const_fit(t,y)
        rows.append(dict(n=n,last=points.date.iloc[n-1],break_date=day(c),
            pace1=first,pace2=second,break_RMSE=rm,unrestricted_RMSE=r,
            a=a,b_tilde=b,break_end_2028=pred(END)[0],unrestricted_end_2028=q(END) if b*v*expm1(a*(END-t[-1]))/a<1 else None,
            break_held_out_RMSE=rms(Y[n:]-pred(T[n:])) if n<18 else None,
            unrestricted_held_out_RMSE=rms(Y[n:]-q(T[n:])) if n<18 else None))
    save(rows,"fits")

# Rising case. Equations 2, 4, 9 and 25 after normalizing the CES at April 21.
# x=A-A0, v=A'(0), beta=lambda*s-c*b0. s is the initial elasticity.
def ces_rate(t,x,s,lam,c,rho,b,v):
    z = x/c
    lnR = L*t+log1p(s*expm1(rho*(z+(K-L)*t)))/rho
    return lam*lnR-(lam*s-c*b)*z

def rising_points(t,s,lam,c,sig,b,v):
    rho = 1-1/sig
    def ode(time,y):
        # Clip only for unstable trial guesses during estimation.
        return [v*exp(max(-15.,min(8.,ces_rate(time,float(y[0]),s,lam,c,rho,b,v))))]
    x = np.zeros(len(t))
    for direction in (-1,1):
        ids = np.flatnonzero(t*direction>0)[::direction]
        if not len(ids):
            continue
        z = solve_ivp(ode,[0,t[ids[-1]]],[0.],t_eval=t[ids],
                      rtol=1e-9,atol=1e-10,method="DOP853")
        if not z.success:
            raise ValueError(z.message)
        x[ids] = z.y[0]
    return x

def rising_fit(t,y,s,lam,c,sig,guess=None):
    def dif(w):
        return rising_points(t,s,lam,c,sig,w[1],w[0])-y
    def residual(w):
        z = dif(w)
        return z-z.mean()
    a = lam*(s*K+(1-s)*L)
    if guess is None:
        guess = [28,(.48-a)/22+lam*.006*(6/c)**2*(1-s)*4]
    opt = least_squares(residual,guess,x_scale=[5,.02],xtol=1e-10,ftol=1e-10)
    v,b = opt.x
    assert opt.success and v>0 and rms(opt.fun)<2.5
    yref = -dif(opt.x).mean()
    rho = 1-1/sig
    rates = [ces_rate(ti,xi,s,lam,c,rho,b,v) for ti,xi in zip(t,dif(opt.x)+y)]
    assert min(rates)>-15 and max(rates)<8
    return v,b,yref,rms(opt.fun)

def rising_time(s,lam,c,sig,b,v,delta):
    # Integrate dt/dA to a finite threshold. No numerical estimate of infinity.
    rho = 1-1/sig
    def f(x,T):
        return [exp(-ces_rate(T[0],x,s,lam,c,rho,b,v))/v]
    sol = solve_ivp(f,[0,delta],[0],rtol=2e-10,atol=2e-11,method="DOP853")
    assert sol.success
    return sol.y[0,-1]

def grid(n=18,sig=1.1,mid=True,rising_only=False):
    t,y = T[:n],Y[:n]
    def values(m):
        return .1+.9*(.5+np.arange(m))/m if mid else np.linspace(.1,1,m)
    rows = []
    for s in [.5,.75,.9]:
        if not rising_only:
            for lam in values(36):
                a = lam*(s*K+(1-s)*L)
                v,b,y0,rm,_,_ = const_fit(t,y,a)
                hit = t[-1]+elapsed(a,b,v,300-y0)
                rows.append(("constant",s,lam,6,1,v,b,y0,rm,lam*s-6*b,hit,b>0))
        for c in (4,6,8):
            prev = []
            for lam in values(12):
                guess = None if len(prev)<2 else 2*prev[-1]-prev[-2]
                v,b,y0,rm = rising_fit(t,y,s,lam,c,sig,guess)
                prev.append(np.array([v,b]))
                beta = lam*s-c*b
                hit = rising_time(s,lam,c,sig,b,v,300-y0)
                rows.append(("rising",s,lam,c,sig,v,b,y0,rm,beta,hit,lam>beta))
    df = pd.DataFrame(rows,columns="family s lam c sigma v b_tilde A0 RMSE beta hit explosive".split())
    df["early"] = df.hit<END
    df["hit_date"] = df.hit.map(day)
    return df

# In the comparative policies, initialize from the fitted trajectory on Jan 1, 2027.
def policy_state(d):
    if d.family=="constant":
        a = d.lam*(d.s*K+(1-d.s)*L)
        dt = POLICY-T[-1]
        x = gain(a,d.b_tilde,d.v,dt)
        return d.A0+x, d.v*exp(a*dt+d.b_tilde*x), d.s
    rho = 1-1/d.sigma
    x = rising_points(np.array([POLICY]),d.s,d.lam,d.c,d.sigma,d.b_tilde,d.v)[0]
    z = x/d.c+(K-L)*POLICY
    rate = ces_rate(POLICY,x,d.s,d.lam,d.c,rho,d.b_tilde,d.v)
    return d.A0+x,d.v*exp(rate),expit(logit(d.s)+rho*z)

def frozen(d):
    delta = 300-d.Ap
    if d.family=="constant":
        return POLICY+elapsed(0,d.b_tilde,d.vp,delta)
    rho = 1-1/d.sigma
    def inv(x):
        z = x/d.c
        return exp(-d.lam*log1p(d.sp*expm1(rho*z))/rho+d.beta*z)/d.vp
    return POLICY+quad(inv,0,delta,epsabs=1e-10,epsrel=1e-10)[0]

def waiting(df,months,freeze=False,steps=24):
    # Eq. 19, fourth-order Runge-Kutta with delayed values linearly
    # interpolated at half steps. Oldest possible model is the one on Jan 1.
    rise = df.family.to_numpy()=="rising"
    lam,c,beta,yp,vp,sp = df[["lam","c","beta","Ap","vp","sp"]].to_numpy().T
    rho = 1-1/1.1
    def rate(t,A,lag):
        dt = 0. if freeze else t
        z = (lag-yp)/c+(K-L)*dt
        lnR = L*dt+np.where(rise,np.log1p(sp*np.expm1(rho*z))/rho,sp*z)
        return vp*np.exp(lam*lnR-beta*(A-yp)/c)
    h,lagsteps = 1/(12*steps),months*steps
    hist = np.tile(yp,(lagsteps+2,1))
    y,t_hit = yp.copy(),np.full(len(df),np.nan)
    for j in range(12*steps*160):
        t = j*h
        r = hist[(j-lagsteps)%len(hist)]
        w = hist[(j+1-lagsteps)%len(hist)]
        m = (r+w)/2
        k1 = rate(t,y,r)
        k2 = rate(t+h/2,y+h*k1/2,m)
        k3 = rate(t+h/2,y+h*k2/2,m)
        k4 = rate(t+h,y+h*k3,w)
        nxt = y+(k1+2*k2+2*k3+k4)*h/6
        hit = (nxt>=300)&np.isnan(t_hit)
        t_hit[hit] = t+h*(300-y[hit])/(nxt[hit]-y[hit])
        if np.isfinite(t_hit).all():
            break
        y = np.minimum(nxt,300)
        hist[(j+1)%len(hist)] = y
    assert np.isfinite(t_hit).all()
    return t_hit+POLICY

def policies(d):
    d[["Ap","vp","sp"]] = [policy_state(r) for r in d.itertuples()]
    results = []
    for name,j,fr in [("baseline",0,False),("wait1",1,False),("wait2",2,False),
                      ("wait3",3,False),("freeze",0,True),("both",3,True)]:
        if j:
            t = waiting(d,j,fr)
        elif fr:
            t = np.array([frozen(r) for r in d.itertuples()])
        else:
            t = d.hit.to_numpy()
        delay = 12*(t-d.hit)
        if j or fr:
            d[name+"_months"] = delay
        results.append(dict(policy=name,by_end_2028=sum(t<END),percent=np.mean(t<END)*100,
                median_months=delay.median(),explosive_months=delay[d.explosive].median(),
                transition_months=delay[~d.explosive].median()))
    save(results,"policies")
    save(d,"cases")
    diff = (d.wait1_months-d.freeze_months)[d.explosive]
    print("One-month wait vs. freeze in explosive cases:",len(diff),
          "wait delays longer",sum(diff>0),"freeze delays longer",sum(diff<0),
          "within one month",sum(abs(diff)<=1))

# Appendix C. Solve for the relative price of compute that clears the input
# market. Spending weights at the reference date are pi and 1-pi.
def bottleneck(pi,tail,st):
    s,lam,c,sig,slow = .75,.5,6,1.1,.5
    v,b,yref,_ = rising_fit(T,Y,s,lam,c,sig)
    beta = lam*s-c*b
    rho = 1-1/sig
    m = (sig-1)/(sig-st)
    d = 1-st
    fast = (1-pi*slow)/(1-pi) if not tail else 1
    base = -log(1-s)/rho
    Z0 = logit(s)/rho
    wcut = (1-s)**(1/m)*pi/(1-s)
    def logR(q,t):
        Z = Z0+(K-L)*t
        def costs(x):
            # x is log(r/w). Return compute and human terms of Eq. 28.
            if tail:
                # Split the single productivity profile at wcut and clip the
                # two adoption cutoffs to their respective sections.
                wf = max(wcut,exp(-log1p(exp((sig-1)*(q-x)))/m))
                ws = min(wcut,exp(-log1p(exp((sig-1)*(slow*q-x)))/m))
                cc = exp(d*(x-q))*(1-wf**m)**(1/m)
                cc += exp(d*(x-slow*q))*((1-ws**m)**(1/m)-(1-wcut**m)**(1/m))
                return cc,wf-wcut+ws
            zf,zs = exp((sig-1)*(fast*q-x)),exp((sig-1)*(slow*q-x))
            hf,hs = (1-pi)*(1+zf)**(-1/m),pi*(1+zs)**(-1/m)
            return zf*hf+zs*hs,hf+hs
        def clearing(x):
            cc,hh = costs(x)
            return log(cc/hh)-x-Z
        x = brentq(clearing,-Z-10,-Z+50)
        cc,hh = costs(x)
        return L*t+log1p(exp(x+Z))-log(cc+hh)/d-base
    def ode(t,z):
        q = max(0.,z[0]/c)
        return [v*exp(lam*logR(q,t)-beta*q)]
    def cross(t,z):
        return yref+z[0]-300
    sol = solve_ivp(ode,[0,5],[0],events=cross,atol=1e-8,rtol=1e-8,
                    dense_output=True,max_step=.025)
    assert sol.success and abs(logR(0,0))<1e-7
    return dict(sigma_task=st,slow_share=pi,placement="last" if tail else "dispersed",
                A_end_2028=yref+sol.sol(END)[0],hit_date=day(sol.t_events[0][0]))

def main():
    comparisons()
    rows = []
    for n,sig,mid in [(18,1.1,True),(17,1.1,True),(16,1.1,True),
                      (18,1.1,False),(18,1.05,True),(18,1.01,True)]:
        df = grid(n,sig,mid)
        print("Observations, sigma, midpoint grid, total crossing:",n,sig,mid,df.early.sum())
        constant = df.family=="constant"
        rows.append(dict(n=n,sigma=sig,grid="midpoints" if mid else "endpoints",
                constant_hits=df.early[constant].sum(),rising_hits=df.early[~constant].sum(),
                total_hits=df.early.sum(),percent=100*df.early.mean(),
                explosive=df.explosive.sum(),median_date=day(df.hit.median())))
        if n==18 and mid and sig==1.1:
            policies(df)
    save(rows,"sensitivity")
    save([bottleneck(pi,tail,st) for st in [.5,.7,.75]
          for pi,tail in [(.02,False),(.1,False),(.02,True)]],"bottlenecks")

if __name__=="__main__":
    main()
