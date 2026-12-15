"""Ex post timing sets. Compare a 90-day wait with C on effective dates, in days from opening."""
import numpy as np
import pandas as pd
from linked import old,ROOT,REF,gaps,score,EPS
def take(X,t):
    return X[np.arange(len(t)),np.clip(t,0,364)]
def first_last(ok):
    n=ok.shape[1]
    exists=ok.any(1)
    start=np.where(exists,ok.argmax(1),-1)
    last=np.where(exists,n-1-ok[:,::-1].argmax(1),-1)
    intervals=ok[:,0].astype(int)+(ok[:,1:]&~ok[:,:-1]).sum(1)
    return start,last,intervals
def eval_joint(u,z,m,alpha=.25,gamma=1,chi=1,wait=90):
    spec=REF._replace(alpha=alpha,gamma=gamma)
    return score(*gaps(((u-z-(1-chi)*wait)/100,m),False,spec),spec)
def window_study(out):
    counts=[];data=[];fo=[];named=[];detailed=[];fail=[];warnings=[];sweep=[]
    for sample in ['discovery','validation']:
        f0=old.contexts(sample).query('panel=="broad"').copy()
        t=pd.read_csv(out/(sample+'_fast.csv'),float_precision='round_trip')
        f0['fast']=f0.path.map(t.set_index('path').fast)
        cache=np.load(ROOT/'baseline'/sample/'first_use.npz')
        z={k:cache[k] for k in cache.files}
        for fam,f in f0.groupby('family'):
            f=f.query('base_300+14-open_day<duration').reset_index(drop=True)
            n=len(f)
            L=f.duration.to_numpy()[:,None]
            O=f.open_day.to_numpy()[:,None]
            U0=f.base_300.to_numpy()[:,None]+14-O
            T0=U0-14
            Z=f.fast.to_numpy()[:,None]-O
            d=np.arange(365)[None,:]
            valid=(d<T0)&(d<L)
            U=z['u90'][f.row]-O
            U2=z['h90'][f.row]-O
            assert np.all(U[valid]+1e-6>=(U0+76).repeat(365,axis=1)[valid])
            assert np.all(abs((U-U0)[~valid])<1e-6)
            M=np.minimum(1,U/L)
            comp=valid&(M>=1)
            assert (first_last(comp)[2]<=1).all() and ((np.diff(U,axis=1)<=1e-6)).all()
            read,truth,cert,enable,B,S=sc=old.sched(f)
            first=np.where(truth,cert,9999).min(0)
            lag=f.implementation_days.to_numpy()
            imp=first+lag
            last=first_last(comp)[1]
            missed=(last>=0)&(first>last)
            shift=imp<T0[:,0]
            assert (shift==(take(valid,imp)&(imp<365))).all()
            actual=np.where(shift,take(U,imp),U0[:,0])
            delta=actual-U0[:,0]
            dt=np.where(shift,delta-76,0)
            work=np.minimum(1.,actual/L[:,0])
            base=eval_joint(U0,Z,U0/L,wait=14)[:,0]
            accept=eval_joint(actual,Z[:,0],work)
            final=eval_joint(actual,Z[:,0],work,gamma=0)
            assert not np.any(missed & ((work>=1)|final))
            idd=dict(sample=sample,family=fam)
            warnings.append(dict(**idd,n=n,can_finish=(last>=0).sum(),missed=missed.sum(),
                unique_paths=f.loc[missed,'path'].nunique(),days_left=np.median((U0[:,0]-first)[missed]),
                changed=shift[missed].sum(),median_gain=np.median(delta[missed]),median_development=np.median(dt[missed]),
                development_ge1=(dt[missed]>=1).sum(),base=base[missed].sum(),accepted=accept[missed].sum(),
                acquired=(~base&accept&missed).sum(),lost=(base&~accept&missed).sum(),signoff=final[missed].sum()))
            identified=f[['part','family','path','block','context','duration','open_day','implementation_days','loss']].copy()
            def log(**kwargs):
                for k,v in kwargs.items():identified[k]=v
            log(U_C=U0[:,0],U_Z=Z[:,0],T_C=T0[:,0],certified=first,implemented_if_active=imp,missed=missed,
                extension=shift,gain_U=delta,gain_T=dt,assent_C=base,assent_S1=accept)
            h=old.histories(f,'persistent',sc)[0]
            # Inverse threshold on the staged share. The report is complete at m=1.
            price=.25*(U-Z)/100
            hlim=np.minimum((.35-.75*price)/.25,(.35-.25*price)/.75)
            needed=np.where(M>=1,np.where(hlim>=.2-EPS,0,2),(1-hlim)/(.8*M))
            for j in range(101):
                gamma=j/100
                pass_days=valid&(needed<=gamma+EPS)
                if j in (0,25,50,75,80,85,90,95,99,100):
                    assert np.array_equal(pass_days,valid&eval_joint(U,Z,M,gamma=gamma))
                control=eval_joint(U0,Z,U0/L,gamma=gamma,wait=14)[:,0]
                start1,end1,num=first_last(pass_days)
                assert num.max()<=2
                sweep.append(dict(**idd,gamma=gamma,late=n,refused=(~control).sum(),
                    empty=((num==0)&~control).sum(),single=((num==1)&~control).sum(),
                    split=((num==2)&~control).sum(),all_split=(num==2).sum()))
            tests=[('eligibility',valid,valid,None),('development1',valid&((U-U0-76)>=1),valid&((U2-U0-76)>=1),None),
                ('finish',comp,valid&(U2>=L),None)]
            for kind,price,g,chi,loss in [('reference',.25,1,1,False),('final',.25,0,1,False),('low',.10,1,1,False),
                   ('partial',.25,.95,1,False),('partial_low',.10,.9,1,False),('completion',.25,1,0,False),
                   ('impaired',.25,1,1,True),('impaired_low',.10,1,1,True)]:
                f0loss=f.loss.to_numpy()[:,None] if loss else 0.
                def m(x):return np.minimum(1,(x-f0loss*np.maximum(0,x-d-14))/L)
                def ok(x):return valid&eval_joint(x,Z,m(x),price,g,chi)
                ctl=eval_joint(U0,Z,U0/L,price,g,chi,14)[:,0]
                tests.append((kind,ok(U),ok(U2),ctl))
                if kind=='impaired':tests.append(('finish_impaired',valid&(m(U)>=1),valid&(m(U2)>=1),None))
            for kind,ok,alt,ctl in tests:
                start,end,reg=first_last(ok)
                log(**{kind+'_first':start,kind+'_last':end,kind+'_intervals':reg})
                subset=np.ones(n,bool) if ctl is None else ~ctl
                ex=(end>=0)
                counts.append(dict(**idd,objective=kind,late=n,initial_fail=subset.sum(),any_all=ex.sum(),
                    multiple_all=(reg>1).sum(),any_new=(subset&ex).sum(),multiple_new=(subset&(reg>1)).sum(),
                    new_after_open=(subset&(start>0)).sum(),new_after_finish=(subset&(last>=0)&(end>last)).sum(),
                    new_no_finish=(subset&(last<0)&ex).sum(),max_intervals=reg.max(),differences=(ok!=alt).sum()))
                if kind in ['finish','reference','eligibility','development1','impaired','finish_impaired','final','low','partial']:
                    for r in ['B1','S1','B2','S2']:
                        when=B if r.startswith('B') else S
                        pr=h[r]
                        def mass(condition):return np.sum(pr*condition,axis=0)
                        succ=mass(np.column_stack([ok,np.zeros(n,bool)])[np.arange(n),when])
                        eligible=ex&subset
                        ev=np.sum(h['S'+r[1]][:-1]*(cert<=end),axis=0)
                        no_window=subset&~ex
                        rec=(1-ev)*eligible
                        bind=(ev-succ)*eligible
                        early=mass(when<start)*eligible
                        gap=mass((when>=start)&(when<=end))*eligible-succ*eligible
                        after=bind-early-gap
                        assert np.allclose((rec+bind+no_window+succ*eligible),subset.astype(float),atol=1e-10)
                        assert min(bind.min(),rec.min(),early.min(),gap.min(),after.min())>=-1e-9
                        fail.append(dict(**idd,objective=kind,rule=r,n=subset.sum(),empty=no_window.sum(),recognition=rec.sum(),
                             binding=bind.sum(),early=early.sum(),gap=gap.sum(),late_or_none=after.sum(),attained=succ[eligible].sum()))
                        if kind in ('finish','reference'):
                            log(**{kind+'_'+r+'_success':succ,kind+'_'+r+'_rec':rec,kind+'_'+r+'_bind':bind})
                if sample=='validation' and fam=='rising' and kind in ['reference','partial','impaired','partial_low','low','impaired_low','completion','finish_impaired']:
                    # Representative exemplars chosen deterministically, with all candidate counts retained.
                    for label,filter0 in [('split',(reg>1)&subset),('opens_late',(start>0)&subset&(end>last)&(last>=0)&(end-start>=14)&(start>14)&missed&accept)]:
                        cand=np.flatnonzero(filter0)
                        if len(cand)==0:continue
                        ix=cand[0]
                        a=f.iloc[ix]
                        v=valid[ix]
                        rec=dict(kind=kind,selection=label,choices=len(cand),path=a.path,context=a.context)
                        named.append(rec)
                        grid=pd.DataFrame(dict(**rec,day=d[0][v],use=U[ix,v],baseline=U0[ix,0],lift=Z[ix,0],
                            duration=L[ix,0],eligible=valid[ix,v],development=U[ix,v]-U0[ix,0]-76,complete=comp[ix,v],
                            target=ok[ix,v],first=first[ix],action=imp[ix],loss=a.loss))
                        detailed.append(grid)
            data.append(identified)
    for name,tab in [('staging',sweep),('windows',counts),('first_warning',warnings),('failures',fail),('selected',named),
                     ('dates_by_case',pd.concat(data)),('dated_examples',pd.concat(detailed))]:
        g=pd.DataFrame(tab)
        g.to_csv(out/('windows_'+name+'.csv'),index=False,float_format='%.12g')
    print('Eligibility, development, review and evaluation windows computed',flush=True)
if __name__=='__main__':window_study(ROOT/'results')
