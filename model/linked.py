"""Evaluate case histories, then aggregate. Every rule shares one untreated clock until it acts."""
from pathlib import Path
import sys
from itertools import product
from typing import NamedTuple
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'baseline'))
import evaluate as old
from release import prepare
import filters_v01 as original

UNITS=['Z','C','I60','I90']+[f'{r}-{w}' for w in [60,90] for r in old.RULES]
PACK=UNITS+[s+'+' for s in UNITS]
CUTS=np.arange(120,331,30)
# Rows are half-open above the preceding cutoff and closed on the right.
N=len(UNITS)
EPS=1e-11
class Test(NamedTuple):
    alpha:float=.25
    h:float=1.
    gamma:float=1.
    a:float=.25                # harm weights a and 1-a
    eta:float=.8
    chi:float=1.               # fraction of final internal wait transmitted
    cost:float=.10             # fixed displacement if extra capacity reserved
    tau:float=.35
    rel:bool=False
    lag:int=0
    impaired:bool=False
    boost:float=1.25
CELLS=[Test(*x) for x in product([.1,.25,.5,1.],[.25,1.],[0.,1.],[.25,.15])]
REF=Test()
OTHER={
 'reference':REF,'final':REF._replace(gamma=0.),'half':REF._replace(gamma=.5),
 'separable_80':REF._replace(gamma=.8),'full_efficacy':REF._replace(eta=1.),
 'weak_remedy':REF._replace(eta=.5),'no_effect':REF._replace(eta=0.),
 'low_harm':REF._replace(h=.25),'no_harm':REF._replace(h=0.),
 'no_transmission':REF._replace(alpha=0.),'completion_only':REF._replace(chi=0.),
 'half_wait':REF._replace(chi=.5),'wider':REF._replace(a=.15),
 'lower_ceiling':REF._replace(tau=.25),'higher_ceiling':REF._replace(tau=.45),
 'no_worse':REF._replace(rel=True),'final_no_worse':REF._replace(gamma=0.,rel=True),
 'lag14':REF._replace(lag=14),'lag28':REF._replace(lag=28),
 'impaired':REF._replace(impaired=True),'impaired_final':REF._replace(impaired=True,gamma=0.),
 'lower_output':REF._replace(boost=1.10),'higher_output':REF._replace(boost=1.5),
 'no_cost':REF._replace(cost=0.),'cost05':REF._replace(cost=.05),
 'cost20':REF._replace(cost=.20),'cost30':REF._replace(cost=.30),
 'high_delay_cost':REF._replace(alpha=1.), 'low_delay_cost':REF._replace(alpha=.1),
 'high_cost_final':REF._replace(alpha=1.,gamma=0.),
 'low_cost_final':REF._replace(alpha=.1,gamma=0.)}

def ledger(f,z):
    # A sparse incidence matrix maps realized states to a case and policy.
    # Every atom combines one scenario, one implementation date and one wait.
    # Code 0: no change before the qualifying model is completed.
    # Code 1: lift the wait when the assessment opens.
    n=len(f); rows=[]; ids=[]; mass=[]
    read,truth,cert,enable,B,S=sc=old.sched(f)
    h,J,_=old.histories(f,'persistent',sc)
    def put(policy,i,code,p):
        rows.append(i*N+UNITS.index(policy));ids.append(800*i+code);mass.append(p)
    allcases=np.arange(n)
    put('Z',allcases,1,np.ones(n));put('C',allcases,0,np.ones(n))
    t0=(f.base_300-f.open_day).to_numpy()
    for w,offset in [(60,2),(90,367)]:
        put('I'+str(w),allcases,offset,np.ones(n))
        for r in old.RULES:
            dates=np.vstack([B,S]) if r=='J' else (S if r[0]=='S' else B)
            k,i=np.nonzero(h[r])
            day=dates[k,i]
            code=np.where((day<365)&(day<t0[i]),day+offset,0)
            put(f'{r}-{w}',i,code,h[r][k,i])
    key,col=np.unique(np.concatenate(ids),return_inverse=True)
    row=np.concatenate(rows); p=np.concatenate(mass)
    G=coo_matrix((p,(row,col)),shape=(n*N,len(key))).tocsr()
    assert np.max(abs(G.sum(1).A1-1))<1e-10 and min(G.data)>=0
    bucket=np.searchsorted(CUTS,f.duration.to_numpy())
    Q=coo_matrix((p,(bucket[row//N]*N+row%N,col)),shape=(9*N,len(key))).tocsr()
    i=key//800
    d=key%800
    off=np.where(d>=367,d-367,np.maximum(0,d-2))
    path=f.row.to_numpy()[i]
    o=f.open_day.to_numpy()[i]
    base=t0[i]+14.
    fast=f.fast.to_numpy()[i]-o
    w=np.select([d==0,d==1,d<367],[14.,0.,60.],default=90.)
    use=np.select([d==0,d==1,d<367],[base,fast,z['u60'][path,off]-o],default=z['u90'][path,off]-o)
    L=f.duration.to_numpy()[i]
    assert np.min(use-fast)>=-1.e-6 and np.min((use-w)-fast)>=-1.e-6
    D=dict(G=G,Q=Q,i=i,off=off,w=w,base=base,fast=fast,use=use,L=L,loss=f.loss.to_numpy()[i],late=base<L)
    return D,(B,S,J)

def consequence(D,plus,s):
    rate=s.boost if plus else 1.
    # A change at or after revised scheduled review completion is canceled.
    # The first report to trigger is sufficient since later dates cannot bind earlier.
    keep=(D['off']*rate<D['L'])
    use=np.where(keep,D['use'],D['base'])
    w=np.where(keep,D['w'],14.)
    delay=np.maximum(0,use-D['fast']-(1-s.chi)*w)/100
    work=np.maximum(0.,use-s.lag)
    if s.impaired:
        work=work-(w>14.)*D['loss']*np.maximum(0.,work-D['off']-14)
    m=np.minimum(1.,rate*work/D['L'])
    return delay,m

def gaps(dm,extra,s):
    delay,m=dm
    B=s.alpha*delay+s.cost*extra
    H=s.h*(1-s.eta*(s.gamma*m+(1-s.gamma)*(m>=1.)))
    return B,H

def score(B,H,s,base=None,parts=False):
    x=(1-s.a)*B+s.a*H
    y=s.a*B+(1-s.a)*H
    p=x<=s.tau+EPS
    q=y<=s.tau+EPS
    if s.rel:
        rb,rh=base
        p&=x<=(1-s.a)*rb+s.a*rh+EPS
        q&=y<=s.a*rb+(1-s.a)*rh+EPS
    return (p,q,p&q) if parts else (p&q)

def single_control(D,s):
    m=np.minimum(1.,np.maximum(0.,D['base']-s.lag)/D['L'])
    d=np.maximum(0.,D['base']-D['fast']-(1-s.chi)*14)/100
    return gaps((d,m),False,s)

def audit_filters(D,dm,extra):
    # The vectorized specialization must match the prior rational test off boundaries.
    for s in [REF,OTHER['final'],OTHER['wider'],OTHER['no_worse']]:
        B,H=gaps(dm,extra,s); cb,ch=single_control(D,s)
        p,q,j=score(B,H,s,(cb,ch),True)
        for k in np.linspace(0,len(j)-1,20,dtype=int):
            for w,b in [(s.a,p[k]),(1-s.a,q[k])]:
                value,delta,ok=original.evaluate_gaps((B[k],H[k]),(round(1-w,10),w),s.tau,baseline=(cb[k],ch[k]),tolerance=0 if s.rel else None)
                assert b==ok or abs(float(value)-s.tau)<=EPS or (s.rel and abs(float(delta))<=EPS)
    return True

def paired(f,z,raw):
    # B1 and S2 on the same report histories. Extra row/column = no effective action.
    B,S,J=raw; base=(f.base_300-f.open_day+14).to_numpy()
    L=f.duration.to_numpy();fast=(f.fast-f.open_day).to_numpy()
    def both(days):
        grid=np.column_stack([z['u90'][f.row.to_numpy()]-f.open_day.to_numpy()[:,None],base])
        t=grid[np.arange(len(f)),days]
        m=np.minimum(1.,t/L)
        return (t-fast)/100,m
    a,b=both(B),both(S)
    out=[]
    for name,s in [('timely',None)]+[(v,OTHER[v]) for v in ['reference','final','low_cost_final','high_delay_cost','wider','no_worse']]:
        def ok(dm):
            if s is None:return dm[1]>=1.
            ref=gaps(((base-fast)/100,np.minimum(1.,base/L)),False,s)
            return score(*gaps(dm,False,s),s,ref)
        x,y=ok(a),ok(b)
        def joint(u,v):return np.einsum('ijn,in,jn->n',J,u,v)
        sg=joint(~x,y);bg=joint(x,~y);share=joint(x,y)
        assert np.max(abs(sg+bg+share+joint(~x,~y)-1))<1e-10
        for subset,mask in [('all',base>0),('late',base<L),('adequate',base>=L)]:
            out.append(dict(test=name,subset=subset,n=int(mask.sum()),both=share[mask].sum(),S_gain=sg[mask].sum(),S_loss=bg[mask].sum()))
    return out

def process(part,output):
    new=prepare(part,output)
    frame=old.contexts(part).query('panel=="broad"').copy()
    frame['fast']=frame.path.map(new.set_index('path').fast)
    cache=np.load(ROOT/'baseline'/part/'first_use.npz',allow_pickle=False)
    z={k:cache[k] for k in cache.files}
    assert np.array_equal(z['path'],new.path)
    prior=pd.read_csv(ROOT/'baseline'/part/'primary_results.csv.gz')
    assert (prior.wait==90).all() and (prior.noise=='persistent').all() and (prior.scope=='protected').all()
    prior=prior.pivot(index=['path','context'],columns='rule',values='timely')
    rows=[]; scores=[]; counts=[]; pairs=[]; logs=[]; extra_cases=[]
    for (fam,block),f in frame.groupby(['family','block']):
        f=f.reset_index(drop=True); n=len(f)
        assert np.all(f.path==z['path'][f.row])
        D,raw=ledger(f,z)
        info=dict(sample=part,family=fam,block=block)
        for p in paired(f,z,raw):pairs.append({**info,**p})
        del raw
        G,Q=D['G'],D['Q']
        group=np.searchsorted(CUTS,f.duration)
        counts.append(dict(**info,**{f'g{k}':v for k,v in enumerate(np.bincount(group,minlength=9))}))
        assert np.allclose(Q.sum(1).A1.reshape(9,N),np.bincount(group,minlength=9)[:,None])
        late=D['late']; worst=0.
        # All cases in each subdesign enter the denominator; probabilities sum to one within case.
        for plus in [False,True]:
            dm=consequence(D,plus,REF)
            if block==1:audit_filters(D,dm,plus)
            if not plus:
                checked=(G@(dm[1]>=1.)).reshape(n,N)[:,[UNITS.index(r+'-90') for r in old.RULES]]
                correct=prior.loc[pd.MultiIndex.from_frame(f[['path','context']]),list(old.RULES)].to_numpy()
                worst=np.max(abs(checked-correct))
                assert worst<1e-9,worst
            # Exact common acceptance first, then history integration, then group aggregation.
            for j,s in enumerate(CELLS):
                B,H=gaps(dm,plus,s)
                shared=score(B,H,s)
                sub=(Q@shared).reshape(9,N)
                for r,vals in enumerate(sub.T):
                    scores.append(dict(**info,cell=j,rule=PACK[int(plus)*N+r],**{f'g{k}':x for k,x in enumerate(vals)}))
            masks=[('all',np.ones_like(late)),('late',late),('adequate',~late)]
            for name,s in OTHER.items():
                # Keep lagged corrective action separate from completion of the report.
                fresh=consequence(D,plus,s) if s.chi!=1 or s.lag or s.impaired or s.boost!=1.25 else dm
                B,H=gaps(fresh,plus,s)
                base=single_control(D,s)
                p,q,shared=score(B,H,s,base,True)
                complete=(fresh[1]>=1) if not s.lag else dm[1]>=1
                assert np.array_equal(shared,np.maximum((1-s.a)*B+s.a*H,s.a*B+(1-s.a)*H)<=s.tau+EPS) or s.rel
                if name=='reference':
                    # Demonstrate the inverse test and preserve full case-level conditional probabilities.
                    bmax=np.minimum((s.tau-s.a*H)/(1-s.a),(s.tau-(1-s.a)*H)/s.a)
                    assert np.array_equal(shared,B<=bmax+EPS)
                    c=score(*base,s)
                    case=(G@np.column_stack([complete,shared,shared&~c,~shared&c])).reshape(n,N,4)
                    if part=='validation':
                        for r in range(N):
                            one=f[['path','context','family','block','duration','cycle']].copy()
                            one['rule']=PACK[int(plus)*N+r]
                            one[['timely','joint','gain_C','loss_C']]=case[:,r,:]
                            extra_cases.append(one)
                # Atoms with a common probability law. Baseline and absolute filters use the same scenario.
                joint_C=score(*base,s,base)
                data=dict(complete=complete,actor1=p,actor2=q,joint=shared,complete_reject=complete&~shared,
                          incomplete_accept=(~complete)&shared,gain_C=shared&~joint_C,loss_C=(~shared)&joint_C,
                          B=B,H=H)
                mat=np.column_stack(list(data.values()))
                for subset,mask in masks:
                    if name not in ['reference','final','low_cost_final','high_delay_cost','wider','no_worse'] and subset!='all':continue
                    agg=(Q@(mat*mask[:,None])).reshape(9,N,-1).sum(axis=0)
                    denom=n if subset=='all' else int((f.base_300+14-f.open_day<f.duration).sum())
                    if subset=='adequate':denom=n-denom
                    assert np.max(abs(agg[:,0]-agg[:,4]+agg[:,5]-agg[:,3]))<1e-7
                    for r in range(N):
                        rows.append(dict(**info,test=name,subset=subset,rule=PACK[int(plus)*N+r],n=denom,**dict(zip(data,agg[r]))))
        logs.append(dict(**info,n=n,paths=f.path.nunique(),late=int((f.base_300+14-f.open_day<f.duration).sum()),
                         atoms=len(late),timing_comparisons=n*6,max_abs_error=worst))
        print(part,fam,block,'unique states',len(late),'max timing error',worst,flush=True)
    for name,data in [('bins',scores),('denoms',counts),('histories',pairs),('outcomes',rows),('audit',logs)]:
        pd.DataFrame(data).to_csv(output/(part+'_'+name+'.csv'),index=False,float_format='%.16g')
    if extra_cases:
        pd.concat(extra_cases).to_csv(output/'case_probabilities.csv.gz',index=False,float_format='%.11g',compression={'method':'gzip','mtime':0})
    return True
