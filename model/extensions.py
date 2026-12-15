"""Matched authority, timing, correction authority and disagreement diagnostics.
All are extensions to the initial 64 settings. No changes to their selections.
"""
from select_rules import *
def write(out,n,a):
    pd.DataFrame(a).to_csv(out/(n+'.csv'),index=False,float_format='%.12g')

def timing(f,z,info):
    n=len(f)
    read,truth,cert,enable,B,S=sc=old.sched(f)
    h=old.histories(f,'persistent',sc)[0]
    U0=(f.base_300-f.open_day+14).to_numpy()
    late=U0<f.duration.to_numpy()
    U=np.column_stack([z['u90'][f.row]-f.open_day.to_numpy()[:,None],U0])
    L=f.duration.to_numpy()
    Z=(f.fast-f.open_day).to_numpy()
    ctrl=score(*gaps(((U0-Z)/100,np.minimum(1,U0/L)),False,REF),REF)
    res=[]
    for k in [1,2]:
        for origin,tmin in [(q,0) for q in ['B','F','S']]+[('S',d) for d in [30,60,90,120,150,180]]:
            r=origin+str(k)
            # For F2 the board ratifies the first validated pair despite intervening news.
            # For S, a preannounced earliest effective day can bind even with immediate approval.
            pr=h[('B' if origin=='B' else 'S')+str(k)]
            dates=np.maximum(S,tmin) if origin=='S' else B
            dates=np.where(dates<L,dates,365)
            use=U[np.arange(n),dates]
            pg,hg=gaps(((use-Z)/100,np.minimum(1,use/L)),False,REF)
            p,q,both=score(pg,hg,REF,parts=True)
            metrics=dict(complete=use>=L,actor1=p,actor2=q,joint=both,activation=dates<(U0-14),
                         gain=both&~ctrl,lost=~both&ctrl,base=np.broadcast_to(ctrl,both.shape),
                         complete_and_rejected=(use>=L)&~both,incomplete_accepted=(use<L)&both)
            totals={key:(pr*v).sum(0) for key,v in metrics.items()}
            assert np.allclose(totals['base']+totals['gain']-totals['lost'],totals['joint'])
            for subset,mask in [('late',late),('all',np.ones(n,bool))]:
                if not mask.sum():continue
                res.append(dict(**info,rule=r,floor=tmin,subset=subset,n=mask.sum(),**{s:100*v[mask].mean() for s,v in totals.items()}))
    return res

def compare(out):
    # All 16 pairs of alpha at reference h, eta and weights with staged or final correction.
    prices=(.1,.25,.5,1.)
    tinfo=[];belief=[];auth=[];sensitivity=[]; menus=[]
    for sample in ['discovery','validation']:
        frame=old.contexts(sample).query('panel=="broad"').copy()
        fast=pd.read_csv(out/(sample+'_fast.csv'),float_precision='round_trip')
        frame['fast']=frame.path.map(fast.set_index('path').fast)
        cache=np.load(ROOT/'baseline'/sample/'first_use.npz')
        z={k:cache[k] for k in cache.files}
        cols=pd.read_csv(out/'summary.csv').query("sample==@sample and test=='reference'")
        prior=pd.read_csv(out/'cells.csv').query("sample==@sample and block==0")
        for fam,g in frame.groupby('family'):
            buf=[]
            for block,f in g.groupby('block'):
                f=f.reset_index(drop=True)
                rec=dict(sample=sample,family=fam,block=block)
                buf+=timing(f,z,rec)
                D,_=ledger(f,z)
                G=D['G']
                Q=sum((D['Q'][j*N:(j+1)*N] for j in range(9)))
                for plus in [False,True]:
                    delta,m=consequence(D,plus,REF)
                    ids=PACK[int(plus)*N:(1+int(plus))*N]
                    for gamma in [0,1]:
                        h=1-.8*(gamma*m+(1-gamma)*(m>=1))
                        actor1={a:.75*(a*delta+.1*plus)+.25*h<=.35+EPS for a in prices}
                        actor2={a:.25*(a*delta+.1*plus)+.75*h<=.35+EPS for a in prices}
                        for x,y in product(prices,repeat=2):
                            both=actor1[x]&actor2[y]
                            joint=(Q@both)*100/len(f)
                            belief.append(dict(**rec,gamma=gamma,alpha1=x,alpha2=y,extra=int(plus),**dict(zip(ids,joint))))
                    for rho in [.80,1.]:
                        for nu in [0.,.5,.8,.9,.95,1.]:
                            h=1-.8*np.where(m>=1,1,rho*nu*m)
                            for k in [0.,.05,.10]:
                                b=.25*delta+.10*plus+k*nu
                                p,q,both=score(b,h,REF,parts=True)
                                joint=(Q@both)*100/len(f)
                                for ri,key in enumerate(ids):
                                    auth.append(dict(**rec,rho=rho,nu=nu,k=k,rule=key,coverage=joint[ri]))
            a=pd.DataFrame(buf)
            mean=a.groupby(['rule','floor','subset'])
            rows=[]
            for (r,t,sub),g in mean:
                vals=g.loc[:,'complete':]
                est=np.average(vals,weights=g.n,axis=0)
                rows.append(dict(sample=sample,family=fam,block=0,rule=r,floor=t,subset=sub,n=g.n.sum(),
                              **dict(zip(vals.columns,est))))
                if t==0 and r!='F2':
                    origin=cols.query('family==@fam and subset==@sub').set_index('rule').loc[r+'-90']
                    assert max(abs(est[:4]-origin[['complete','actor1','actor2','joint']].values*100))<1e-6
            tinfo.extend(buf+rows)
        # Preserve the disaggregated bins for the restricted-menu by aspiration interaction below.
    tab=pd.DataFrame(tinfo)
    write(out,'authority',tinfo)
    d=pd.DataFrame(belief).groupby(['sample','family','gamma','alpha1','alpha2'])[PACK].mean().reset_index()
    c=pd.read_csv(out/'cells.csv').query('block==0 and h==1 and a==.25')
    assert len(d)==128
    for _,r in d.query('alpha1==alpha2').iterrows():
        ix=c[(c['sample']==r['sample'])&(c.family==r.family)&(c.alpha==r.alpha1)&(c.gamma==r.gamma)]
        assert len(ix)==1 and np.max(abs(ix.iloc[0][PACK]-r[PACK]))<1e-7
    d['max']=d[PACK].max(axis=1)
    d['winners']=d.apply(lambda r:' / '.join(p for p in PACK if r[p]>=r['max']-1e-9),axis=1)
    write(out,'beliefs',d)
    auth=pd.DataFrame(auth).groupby(['sample','family','rho','nu','k','rule']).coverage.mean().reset_index()
    for _,g in auth.query('k==0').groupby(['sample','family','rho','rule']):
        assert g.sort_values('nu').coverage.diff().min()>=-1e-8
    write(out,'authority_interim',auth)
    # Check the partition of late cases and track whether eligibility alone changes.
    fail=pd.read_csv(out/'windows_failures.csv')
    for _,r in tab.query("floor==0 and subset=='late' and block==0 and rule!='F1' and rule!='F2'").iterrows():
        sub=fail[(fail['sample']==r['sample'])&(fail.family==r.family)&(fail.rule==r.rule)].set_index('objective')
        for nm,metric in [('finish','complete'),('reference','gain'),('eligibility','activation')]:
            assert abs(100*sub.loc[nm,'attained']/r.n-r[metric])<1e-7
    print('Authority, delayed implementation, separability and beliefs checked.',flush=True)
if __name__=='__main__':compare(ROOT/'results')
