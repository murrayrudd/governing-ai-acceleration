"""Post-selection diagnostics. These checks do not alter the selection in fixed.json."""
import numpy as np
from scipy.optimize import linprog
from select_rules import *

def matched(out):
    fixed,cond=freeze(out)
    cut,left,right=RULES[cond]
    assert cut and fixed==left
    lottery=[]; compare=[]; robustness=[]; gains=[]
    for part in ['discovery','validation']:
        raw=read(part,out)
        den=pd.read_csv(out/(part+'_denoms.csv'))
        ctx=pd.read_csv(ROOT/'baseline'/'design'/(part+'_contexts.csv'))
        ctx=ctx.query("panel=='broad'")
        assert len(ctx)==den.filter(regex='^g').sum().sum()
        if part=='discovery':
            Y=cover(raw,part)
            bench=Y.max(1)
            # Restrict implementation to a draw among single packages independent of L.
            # A policy lottery is a diagnostic counterfactual, not a proposal to randomize.
            n=2*N
            lp=linprog(np.r_[np.zeros(n),1],A_ub=np.c_[-Y[:,:n],-np.ones(len(Y))],b_ub=-bench,
                       A_eq=np.ones((1,n+1))*np.r_[np.ones(n),0],b_eq=[1],method='highs')
            assert lp.success
            prob=lp.x[:n]
            assert max(abs(prob.sum()-1),abs(lp.fun-(bench-Y[:,:n]@prob).max()))<1e-7
            for r,x in zip(PACK,prob):lottery.append(dict(rule=r,share=x))
        for block in [0,1,2,3,4]:
            arr=raw if block==0 else raw[:,block-1:block]
            ds=den if block==0 else den.query('block==@block')
            q=ds.groupby('family').sum(numeric_only=True).loc[LABELS,[f'g{i}' for i in range(9)]].to_numpy()
            leftshare=q[:,:list(CUTS).index(cut)+1].sum(1)/q.sum(1)
            mix=np.repeat(leftshare,len(CELLS))
            y=cover(arr,part)
            bench=y.max(1)
            blind=mix*y[:,left]+(1-mix)*y[:,right]
            for nm,score in [('single',y[:,fixed]),('same_mix',blind),('blind_lp',y[:,:2*N]@prob),('workload',y[:,cond])]:
                u=bench-score
                compare.append(dict(sample=part,block=block,strategy=nm,worst_regret=u.max(),worst_coverage=score.min(),
                    limiting_cell=int(u.argmax()),left_constant=leftshare[0],left_rising=leftshare[1]))
            if block==0:
                for j in range(len(y)):
                    gains.append(dict(sample=part,cell=j,rule_cond=y[j,cond],same_mix=blind[j],LP=y[j,:2*N]@prob,
                        conditional_minus_blind=y[j,cond]-blind[j],conditional_minus_fixed=y[j,cond]-y[j,fixed]))
                for nm,keep in [('full',np.ones(len(RULES),bool)),('exclude_lift',np.array([i%N and j%N for _,i,j in RULES],bool)),
                          ('no_added_staff',np.array([i<N and j<N for _,i,j in RULES])),
                          ('no_longer_wait',np.array([i%N in (0,1) and j%N in (0,1) for _,i,j in RULES]))]:
                    rob=y[:,keep].max(axis=1)
                    robustness.append(dict(sample=part,menu=nm,n=int(keep.sum()),floor_best_any=rob.min(),ceiling_best_any=rob.max(),
                       floor_selected_in_full_menu_if_permitted=y[:,cond].min() if keep[cond] else np.nan,
                       cells_under50=int((rob<50-1.e-9).sum()),above75=int((rob>=75-1.e-9).sum())))
    for k,data in [('mixture_weights',lottery),('mixtures',compare),('mix_cells',gains),('menu_limits',robustness)]:
        pd.DataFrame(data).to_csv(out/(k+'.csv'),index=False,float_format='%.12g')

def extra(out):
    # Check the workload rule under additional value and causal specifications.
    # Curves give exact conditional mass surviving each price of 100 days of delay.
    fixed,cond=freeze(out)
    cut,left,right=RULES[cond]
    frame=old.contexts('validation').query('panel=="broad"').copy()
    t=pd.read_csv(out/'validation_fast.csv',float_precision='round_trip')
    frame['fast']=frame.path.map(t.set_index('path').fast)
    load=np.load(ROOT/'baseline'/'validation'/'first_use.npz')
    z={k:load[k] for k in load.files}
    prices=np.arange(0.,1.0001,.005)
    cases=[]; curve=[]; audit=[]; reverse=[]
    for (fam,block),f in frame.groupby(['family','block']):
        f=f.reset_index(drop=True)
        D,_=ledger(f,z)
        idx=D['i'];G=D['G']
        rates={}
        n=len(f)
        for plus in (False,True):
            dm=consequence(D,plus,REF)
            for name,s in OTHER.items():
                test=consequence(D,plus,s) if s.chi!=1 or s.lag or s.impaired or s.boost!=1.25 else dm
                B,H=gaps(test,plus,s)
                base=single_control(D,s)
                shared=score(B,H,s,base)
                calc=(G@shared).reshape(n,N)
                for r in range(N):
                    label=PACK[int(plus)*N+r]
                    if label in [PACK[left],PACK[right]]:
                        rates[name,label]=calc[:,r]
            for mode,s in [('staged',REF),('signoff',OTHER['final']),('completion',OTHER['completion_only'])]:
                delay,m=consequence(D,plus,s)
                B,H=gaps((delay,m),plus,s)
                bmax=np.minimum((s.tau-s.a*H)/(1-s.a),(s.tau-(1-s.a)*H)/s.a)
                wallet=bmax-s.cost*plus
                maxprice=np.divide(wallet,delay,out=np.where(wallet>=-EPS,np.inf,-np.inf),where=delay>1e-10)
                assert np.array_equal(maxprice>=s.alpha-EPS,score(B,H,s))
                for r in range(N):
                    label=PACK[int(plus)*N+r]
                    masses=G[r::N,:].sum(axis=0).A1
                    good=masses>0
                    p,mass=maxprice[good],masses[good]
                    ii=p.argsort(); ix=np.searchsorted(p[ii],prices-EPS)
                    cov=np.r_[np.cumsum(mass[ii][::-1])[::-1],0][ix]
                    assert np.all(np.diff(cov)<=1.e-9)
                    if mode=='staged' and label in [PACK[left],PACK[right]]:
                        assert abs(cov[50]-rates['reference',label].sum())<1e-6
                    curve.extend((fam,block,mode,label,a,x,n) for a,x in zip(prices,cov))
            # Zero deterioration case for added staff under fully staged correction.
            if plus:
                ctl=single_control(D,REF)
                ac=gaps(dm,True,REF)
                k=D['w']==14
                delta=ctl[1][k]-ac[1][k]
                assert delta.max()<=.16+EPS and np.allclose(ac[0][k]-ctl[0][k],.10)
                audit.append(dict(block=block,family=fam,max_extra_harm_removed=delta.max()))
        mask=(f.duration<=cut).to_numpy()
        for name in OTHER:
            x=rates[name,PACK[left]];y=rates[name,PACK[right]]
            policy=np.where(mask,x,y)
            for label,sel in [('all',np.ones(n,bool)),('short',mask),('long',~mask),('late',(f.base_300+14-f.open_day<f.duration).to_numpy())]:
                cases.append(dict(block=block,family=fam,test=name,subset=label,n=int(sel.sum()),fixed=x[sel].sum(),conditional=policy[sel].sum(),long_rule=y[sel].sum()))
        # Exact same cases. Count S2 completions rejected under the reference filter,
        # and compare acceptance of C+ on those histories.
        dm=consequence(D,False,REF)
        ok=score(*gaps(dm,False,REF),REF)
        cp=(G@score(*gaps(consequence(D,True,REF),True,REF),REF)).reshape(n,N)[:,UNITS.index('C')]
        assert np.allclose(cp,cp.round())
        cp=cp.round().astype(bool)
        r=UNITS.index('S2-90')
        for label,sel in [('all',np.ones(n,bool)),('late',(f.base_300+14-f.open_day<f.duration).to_numpy())]:
            lost=(G@((dm[1]>=1)&~ok)).reshape(n,N)[:,r]
            reverse.append(dict(block=block,family=fam,subset=label,n=int(sel.sum()),
               S2_completed_failed=lost[sel].sum(),Cplus_pass=lost[sel&cp].sum()))
    c=pd.DataFrame(curve,columns=['family','block','mode','rule','alpha','joint','n'])
    c=c.groupby(['family','mode','rule','alpha'])[['joint','n']].sum()
    c['coverage_pct']=100*c.joint/c.n
    c.to_csv(out/'price_curve.csv',float_format='%.11g')
    for k,data in [('stress',cases),('capacity_bound',audit),('reversals',reverse)]:
        pd.DataFrame(data).to_csv(out/(k+'.csv'),index=False,float_format='%.12g')
if __name__=='__main__':
    out=ROOT/'results';matched(out);extra(out)
