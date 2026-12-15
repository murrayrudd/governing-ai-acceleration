"""Paired comparisons. An effective filing need not be a true signal.
All diagnostic histories use unaltered design inputs and the continuation signal path.
"""
from linked import ROOT, EPS, old
from windows import first_last, eval_joint
from engine.deadlines import equation
import numpy as np
import pandas as pd


def accepts(b, h):
    return np.maximum(.75*b+.25*h, .25*b+.75*h) <= .35+EPS


def paired_technology(part):
    d = pd.read_csv(ROOT/'baseline'/part/'fitted.csv',float_precision='round_trip')
    d=d.query('family=="rising"').copy()
    # Preserve the exact Jan 1 state, including the effective compute share, and
    # the research difficulty term. Freeze that share only from Jan 1 onward.
    n=len(d)
    out=d[['path','block','sp','Ap','vp','lam','c','beta']].copy()
    out['sample']=part
    for family in ['rising','constant']:
        d['family']=family
        d['sigma']=1.1 if family=='rising' else 1.
        T=equation(d,np.zeros(n,int),np.full(n,14),4,[225,300])
        o=14*np.ceil(T[0]/14)
        out[family]=T[1]+14-o
        if family=='rising':
            assert np.allclose(out.rising,d.base_300+14-d.open_day,atol=1.e-7,rtol=0)
    out['difference']=out.constant-out.rising
    return out


def run(out):
    curves=[]; indicators=[]; tests=[]; stages=[]; identities=[]; pairs=[]
    for part in ['discovery','validation']:
        pairs.append(paired_technology(part))
        base=old.contexts(part).query('panel=="broad"').copy()
        fast=pd.read_csv(out/(part+'_fast.csv'),float_precision='round_trip')
        base['z']=base.path.map(fast.set_index('path').fast)
        use=np.load(ROOT/'baseline'/part/'first_use.npz')['u90']
        for fam,b in base.groupby('family'):
            k=dict(sample=part,family=fam)
            H=1-.8*np.minimum(1,1.25*(b.base_300+14-b.open_day)/b.duration)
            d=(b.base_300+14-b.z)/100
            ok2=.75*H+.25*(.1+.5*d)<=.35+EPS
            A=(.75*(.1+.1*d)+.25*H<=.35+EPS)&ok2
            B=(.75*.1+.25*H<=.35+EPS)&ok2
            identities.append(dict(**k,n=len(b),low=A.sum(),target=B.sum(),different=(A!=B).sum()))
            f=b.query('base_300+14-open_day<duration').reset_index(drop=True)
            n=len(f)
            ix=np.arange(n)
            O=f.open_day.to_numpy()
            L=f.duration.to_numpy()
            Z=f.z.to_numpy()-O
            U0=f.base_300.to_numpy()+14-O
            U=use[f.row]-O[:,None]
            valid=np.arange(U.shape[1])<(U0-14)[:,None]
            complete=valid&(U>=L[:,None])
            M=np.minimum(1,U/L[:,None])
            start,end,_=first_last(complete)
            R=old.sched(f)
            read,truth,cert,enable,meet,officer=R
            hist=old.histories(f,'persistent',R)[0]
            u,v=old.transitions(f,truth,'persistent')
            # An error in the first qualifying report may be corrected later.
            for kind,windows,consider in [
                ('finish',complete,np.ones(n,bool)),
                ('reference',valid&eval_joint(U,Z[:,None],M),~eval_joint(U0,Z,U0/L,wait=14))]:
                last=first_last(windows)[1]
                allowed=(cert<=last)&consider
                possible=(last>=0)&consider
                for i in [1,2]:
                    good=truth.copy()
                    if i==2:
                        good[0]=False
                        good[1:]&=truth[:-1]
                    first=hist['S'+str(i)][:-1]*allowed
                    clean=old.first(u,v,good,i)[:-1]*allowed
                    den=consider.sum()
                    assert np.all(first.sum(0)>=clean.sum(0)-1.e-10)
                    indicators.append(dict(**k,objective=kind,reports=i,n=den,feasible=possible.sum(),
                        no_signal=100*(possible.sum()-first.sum())/den,
                        no_true_signal=100*(possible.sum()-clean.sum())/den,
                        error_in_first=100*first[~good].sum()/first.sum(),
                        formal_mass=first.sum(),accurate_mass=clean.sum()))
            accurate=np.where(truth,cert,9999).min(axis=0)
            missed=(end>=0)&(accurate>end)
            t=accurate+f.implementation_days.to_numpy()
            Ua=np.where(t<U0-14,U[ix,np.clip(t,0,364)],U0)
            for p in [.5,1,2]:
                x=accepts(.25*(Ua-Z)/100,1-.8*np.minimum(1,Ua/L)**p)
                ctrl=accepts(.25*(U0-Z)/100,1-.8*(U0/L)**p)
                tests.append(dict(**k,exponent=p,missed=missed.sum(),accepted=(missed&x).sum(),
                    continuation=(missed&ctrl).sum(),gained=(missed&x&~ctrl).sum(),lost=(missed&ctrl&~x).sum()))
            # Spread the signoff tranche uniformly over the last q workdays.
            for q in [0,7,14,28]:
                def smooth(a,l):
                    m=np.minimum(1,a/l)
                    final=(m>=1) if not q else np.clip((a-l+q)/q,0,1)
                    return 1-.8*(.95*m+.05*final)
                ok=valid&accepts(.25*(U-Z[:,None])/100,smooth(U,L[:,None]))
                reject=~accepts(.25*(U0-Z)/100,smooth(U0,L))
                count=first_last(ok)[2]
                stages.append(dict(**k,days=q,n=reject.sum(),single=((count==1)&reject).sum(),
                                   multiple=((count>=2)&reject).sum(),multiple_all=(count>=2).sum()))
            ext=np.column_stack([U,U0])
            # A zero slack value is the base case. Extra slack absorbs either source of delay.
            configs=[(p,1.,0) for p in [.5,2]]+[(1.,c,0) for c in np.arange(21)/20]+[(1.,1.,s) for s in [30,60]]
            weights=np.array([f.block.to_numpy()==j for j in range(1,5)])
            for r in ('B1','F1','S1','B2','F2','S2'):
                dates=officer if r[0]=='S' else meet
                mass=hist[r.replace('F','S')]
                day=ext[ix,dates]
                wait=np.where(dates<U0-14,90,14)
                m=np.minimum(1,day/L)
                for p,chi,slack in configs:
                    harm=1-.8*m**p
                    dp=day-Z-(1-chi)*wait
                    assert dp.min()>-1e-5
                    delay=np.maximum(0,dp-slack)/100
                    bound=np.minimum((.35-.25*harm)/.75,(.35-.75*harm)/.25)
                    cap=np.divide(bound,delay,out=np.where(bound>=-EPS,np.inf,-np.inf),where=delay>0)
                    # Fixed-alpha inverse threshold on the share transmitted.
                    top=(400*bound-(day-wait-Z))/wait
                    assert np.array_equal(accepts(.25*delay,harm),chi<=top+1e-10) if slack==0 else True
                    for alpha in [.1,.25]:
                        ok=accepts(alpha*delay,harm)
                        assert np.array_equal(ok,alpha<=cap+1e-10)
                        prob=(mass*ok).sum(0)
                        comp=(mass*(m>=1)).sum(0)
                        for j,mask in enumerate([np.ones(n,bool),*weights]):
                            curves.append(dict(**k,rule=r,exponent=p,chi=chi,alpha=alpha,slack=slack,
                                block=j,n=mask.sum(),joint=100*prob[mask].mean(),complete=100*comp[mask].mean()))
    pd.concat(pairs).to_csv(out/'paired_technology.csv',index=False)
    for key,rows in [('response',curves),('signal_accuracy',indicators),('late_remedies',tests),
                     ('smooth_signoff',stages),('same_cases',identities)]:
        pd.DataFrame(rows).to_csv(out/(key+'.csv'),index=False,float_format='%.12g')
    # Cross-check the original tables, using the underlying simulation results.
    signal=pd.DataFrame(indicators)
    for a in signal.itertuples():
        f=pd.read_csv(out/'windows_failures.csv')
        df=f[(f['sample']==a.sample)&(f.family==a.family)&(f.rule=='S'+str(a.reports))&(f.objective==a.objective)]
        assert len(df)==1 and abs(a.no_signal-100*df.recognition.iloc[0]/a.n)<1.e-7
    c=pd.DataFrame(curves).query('block==0 and exponent==1 and chi==1 and slack==0 and alpha==.25')
    keys=['sample','family','rule']
    org=pd.read_csv(out/'authority.csv').query('block==0 and subset=="late" and floor==0')
    x=c.merge(org,on=keys,validate='one_to_one')
    assert len(x)==24 and np.allclose(x.joint_x,x.joint_y,atol=1e-7,rtol=0)
    assert np.allclose(x.complete_x,x.complete_y,atol=1e-7,rtol=0)
    print('Verified signal classifications, inverse cutoffs and 24 reference comparisons.')

if __name__=='__main__':
    run(ROOT/'results')
