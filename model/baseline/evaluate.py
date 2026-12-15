"""Matched institutional comparisons on shared histories. One change per path.
All values calculated by conditioning on the first binding approval.
"""
import sys
import numpy as np
import pandas as pd
from plan import BASE,PLAN,PARTS
NOISE=('perfect','independent','persistent')
SCOPE=('protected','temporary','sustained')
RULES=('B1','B2','S1','S2','J','F1')
def contexts(part):
    d=pd.read_csv(BASE/part/'fitted.csv',float_precision='round_trip')
    d['row']=np.arange(len(d))
    p=pd.read_csv(PLAN/(part+'_contexts.csv'),float_precision='round_trip')
    return p.merge(d,on='path',validate='many_to_one',how='left')
def sched(f):
    # All dates here are offsets from assessment opening.
    k=np.arange(27)[:,None]
    read=f.first_test.to_numpy()+k*14
    certify=read+f.validation_days.to_numpy()
    lag=(f.phase.to_numpy()-f.open_day.to_numpy()-certify)%f.cycle.to_numpy()
    b=certify+lag+f.implementation_days.to_numpy()
    s=certify+f.implementation_days.to_numpy()
    def action(date):
        date=np.where(date<f.duration.to_numpy(),date,365)
        return np.vstack([date,np.full((1,len(f)),365)])
    truth=read+f.open_day.to_numpy()>=f.base_250.to_numpy()
    return read,truth,certify,lag<14,action(b),action(s)
def transitions(f,truth,model):
    prob=np.where(truth,1-f.fn.to_numpy(),f.fp.to_numpy()) if model!='perfect' else truth.astype(float)
    stay=(truth==np.roll(truth,1,axis=0))*f.rho.to_numpy() if model=='persistent' else np.zeros_like(prob)
    stay[0]=0
    return prob*(1-stay),prob*(1-stay)+stay
def first(u,v,enabled,k):
    # Probabilities of a first qualifying approval at each report index.
    a=np.ones(u.shape[1])
    b=np.zeros_like(a)
    h=[]
    for i in range(len(u)):
        nxt=a*u[i]+b*v[i]
        stop=(nxt if k==1 else b*v[i])*enabled[i]
        a,b=a*(1-u[i])+b*(1-v[i]),nxt-stop
        h.append(stop)
    h=np.stack(h+[a+b])
    assert np.max(abs(h.sum(axis=0)-1))<1.e-10 and h.min()>-1.e-12
    return h
def coupled(u,v,enable):
    # J[i,j] = mass of joint counterfactual report indices B1=i, S2=j.
    # Extra index K denotes no approval. Counterfactual reports are drawn
    # on the untreated trajectory until each rule would independently act.
    K,n=enable.shape
    a=np.ones(n);b=np.zeros(n)
    ba,bb,sa,sb=np.zeros((4,K,n))
    J=np.zeros((K+1,K+1,n))
    for j in range(K):
        r,t,e=u[j],v[j],enable[j]
        J[:j,j]=bb[:j]*t
        ba[:j],bb[:j]=ba[:j]*(1-r)+bb[:j]*(1-t),ba[:j]*r
        pos=sa[:j]*r+sb[:j]*t
        J[j,:j]=pos*e
        sa[:j],sb[:j]=sa[:j]*(1-r)+sb[:j]*(1-t),pos*(~e)
        J[j,j]=b*t*e
        bb[j]=a*r*e
        sb[j]=b*t*(~e)
        a,b=a*(1-r)+b*(1-t),a*r*(~e)
    J[:K,K],J[K,:K],J[K,K]=ba+bb,sa+sb,a+b
    assert J.min()>=0 and np.max(abs(J.sum(axis=(0,1))-1))<1e-10
    return J
def histories(f,model,sc):
    read,truth,cert,enable,B,S=sc
    u,v=transitions(f,truth,model)
    yes=np.ones_like(enable)
    h={rule:first(u,v,enable if rule[0]=='B' else yes,int(rule[1])) for rule in ['B1','B2','S1','S2']}
    h['F1']=h['S1']
    J=coupled(u,v,enable)
    assert np.allclose(J.sum(axis=1),h['B1'],atol=1e-10)
    assert np.allclose(J.sum(axis=0),h['S2'],atol=1e-10)
    early=np.arange(len(B))[:,None]<np.arange(len(B))[None,:]
    # When the same report qualifies both, S2 has the earlier or equal date.
    JB=np.einsum('ijn,ij->in',J,early)
    JS=np.einsum('ijn,ij->jn',J,~early)
    h['J']=np.vstack((JB,JS))
    return h,J,early
def date_table(f,U,half,w,scope):
    L=f.duration.to_numpy()[:,None]
    d=np.arange(365)[None,:]
    p=f.loss.to_numpy()[:,None] if scope!='protected' else np.zeros_like(L,dtype=float)
    affected=np.maximum(0.,L-d-14)/(1-p)
    if scope=='temporary':affected=np.minimum(affected,w-14)
    finish=L+p*affected
    use=U-f.open_day.to_numpy()[:,None]
    base=f.base_300.to_numpy()+14-f.open_day.to_numpy()
    gap=use-finish
    valid=d<L
    # The final column represents no action before the scheduled finish.
    ok=(gap>=0)&valid
    alt=(half-f.open_day.to_numpy()[:,None]>=finish)&valid
    recheck=(alt!=ok).sum(axis=1)
    if recheck.sum():
        bad=np.nonzero(ok!=alt)
        # Independently resolve any near-boundary classification.
        from engine.direct_check import direct
        for i,j in zip(*bad):
            r=f.iloc[i]
            day=int(r.open_day+j)
            t=direct(r,day,w); true=t+(w if day<r.base_300 else 14)
            assert abs(true-U[i,j])<.001
            gap[i,j]=true-r.open_day-finish[i,j]
            ok[i,j]=gap[i,j]>=0
    assert not np.any(ok&~valid)
    late=base<L[:,0]
    final=np.where(ok,d,-1).max(axis=1)
    first=np.where(ok,d,365).min(axis=1)
    regions=ok[:,0].astype(int)+(ok[:,1:]&~ok[:,:-1]).sum(axis=1)
    return dict(margin=np.column_stack([gap,base-L[:,0]]),
          exposure=np.column_stack([np.maximum(0,finish-d),np.zeros(len(f))]),
          late=late,last=final,first=first,regions=regions,rechecks=recheck)
def fetch(X,d):
    return X[np.arange(X.shape[0]),d]
def evaluate(f,w,model,scope,sc,h,J,order,dates):
    read,truth,cert,enabled,B,S=sc
    n=len(f)
    late=dates['late']; last=dates['last']; eligible=late&(last>=0)
    ok=dates['margin']>=0
    b=fetch(ok,B);s=fetch(ok,S)
    both=np.einsum('ijn,in,jn->n',J,b,s)
    PB=(h['B1']*b).sum(axis=0);PS=(h['S2']*s).sum(axis=0)
    b_lost=np.einsum('ijn,in,jn,ij->n',J,b,~s,~order)
    s_lost=np.einsum('ijn,in,jn,ij->n',J,~b,s,order)
    pos=np.vstack((truth,np.zeros((1,n),bool)))
    consecutive=pos&np.vstack((np.zeros((1,n),bool),pos[:-1]))
    common=dict(path=f.path.to_numpy(),context=f.context.to_numpy(),wait=w,noise=model,scope=scope,
        late=late,feasible=eligible,last_day=last,first_day=dates['first'],intervals=dates['regions'],rechecks=dates['rechecks'])
    pairs=pd.DataFrame(dict(**common,S_only=PS-both,B_only=PB-both,J_loses_B=b_lost,J_loses_S=s_lost))
    rows=[]
    for rule in RULES:
        k='2' if rule in ('B2','S2') else '1'
        D=S if rule.startswith('S') else B
        supported=consecutive if k=='2' else pos
        if rule=='J':
            D=np.vstack([B,S]); supported=np.vstack((pos,consecutive))
        pr=h[rule]
        act=(D<365)
        margin=fetch(dates['margin'],D)
        win=margin>=0
        prob=lambda x:(pr*x).sum(axis=0)
        timely=prob(win)
        qualifies=(h['S'+k][:-1]*(cert<=last)).sum(axis=0)
        rec=np.where(eligible,1-qualifies,0.)
        bind=np.where(eligible,qualifies-timely,0.)
        never=late&~eligible
        rescue=late*timely
        assert np.allclose(rec+bind+never+rescue,late.astype(float),atol=1e-10)
        assert min(rec.min(),bind.min())>=-1.e-10
        if rule=='J':
            assert np.allclose(timely,PB+PS-both-s_lost-b_lost,atol=1e-10)
            if scope=='protected':assert (b_lost+s_lost).max()<1.e-10
        early=prob(act&(D+f.open_day.to_numpy()<f.base_250.to_numpy()))
        duration=f.duration.to_numpy()
        z=np.maximum(0,duration-D-14)
        lag=(z*z-np.maximum(0,z-(w-14))**2)/(2*duration)
        out=dict(**common,rule=rule,timely=timely,recovered=rescue,
            fully_supported=late*prob(win&act&supported),no_date=never,
            recognition=rec,binding=bind,miss_before_last=eligible*prob(act&~win&(D<last)),
            early=early,new_harm=(~late)*(1-timely),
            exposure=(~late)*prob(fetch(dates['exposure'],D)),
            shortfall=prob(np.maximum(-margin,0.)),activated=prob(act),recency=prob(lag),
            expired=eligible*prob(act&~win&(D>last)))
        assert np.all(out['miss_before_last']<=bind+1e-9)
        rows.append(pd.DataFrame(out))
    return pd.concat(rows,ignore_index=True),pairs
def simulate(part,block=None):
    out=BASE/part
    raw=contexts(part)
    fpaths=pd.read_csv(out/'fitted.csv')
    z=np.load(out/'first_use.npz',allow_pickle=False)
    assert np.array_equal(fpaths.path,z['path'])
    cache={w:(z['u'+str(w)],z['h'+str(w)]) for w in [60,90]}
    for b in sorted(raw.block.unique()):
        if block is not None and b!=block:continue
        f=raw.loc[raw.block==b].reset_index(drop=True)
        files={name:out/(name+'_'+str(b)+'.csv.gz') for name in ('metrics','pairs','warnings')}
        for start in range(0,len(f),512):
            q=f.iloc[start:start+512].reset_index(drop=True)
            sc=sched(q)
            times={(w,t):date_table(q,u[q.row],a[q.row],w,t)
                   for w,(u,a) in cache.items() for t in SCOPE}
            results=[];comparisons=[]
            for obs in NOISE:
                h,J,order=histories(q,obs,sc)
                for (w,t),tab in times.items():
                    r,c=evaluate(q,w,obs,t,sc,h,J,order,tab)
                    results.append(r);comparisons.append(c)
            levels=[]
            for mark in (240,260):
                change=q.copy();change['base_250']=q['base_'+str(mark)]
                alt=sched(change)
                h,J,order=histories(change,'persistent',alt)
                r,c=evaluate(change,90,'persistent','protected',alt,h,J,order,times[90,'protected'])
                r=r.loc[r.rule.isin(['B1','S2'])].copy()
                levels.append(r.merge(c[['path','context','S_only','B_only']],on=['path','context'],validate='many_to_one').assign(level=mark))
            for name,tables in [('metrics',results),('pairs',comparisons),('warnings',levels)]:
                g=pd.concat(tables,ignore_index=True)
                for col in g.select_dtypes('float'):
                    g.loc[abs(g[col])<1.e-11,col]=0.
                g.to_csv(files[name],mode='a' if start else 'w',header=not start,index=False,
                   float_format='%.11g',compression={'method':'gzip','compresslevel':2,'mtime':0})
        print(part,'block',b,'contexts',len(f),flush=True)
if __name__=='__main__':
    p=sys.argv[1]
    if p=='pilot':simulate(p)
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=4) as pool:
            tasks=[pool.submit(simulate,p,b) for b in range(1,5)]
            for task in tasks:task.result()
