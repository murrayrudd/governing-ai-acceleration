"""Check when faster authorization changes the sign of the coverage difference.
All initially late assessments in the original design stay in their denominator.
"""
from linked import *
def curves(out):
    data=[]
    price=np.arange(201)/200
    for sample in ['discovery','validation']:
        base=old.contexts(sample).query("panel=='broad' and base_300+14-open_day<duration").copy()
        fast=pd.read_csv(out/(sample+'_fast.csv'),float_precision='round_trip')
        base['fast']=base.path.map(fast.set_index('path').fast)
        cache=np.load(ROOT/'baseline'/sample/'first_use.npz')
        z=cache['u90']
        for (fam,block),f in base.groupby(['family','block']):
            f=f.reset_index(drop=True)
            sc=old.sched(f)
            h=old.histories(f,'persistent',sc)[0]
            B,S=sc[-2:]
            use=np.column_stack([z[f.row]-f.open_day.to_numpy()[:,None],f.base_300+14-f.open_day])
            for stage in (0,1):
                row={}
                for rule in ('S1','B1','S2','B2'):
                    date=S if rule[0]=='S' else B
                    day=use[np.arange(len(f)),date]
                    m=np.minimum(1,day/f.duration.to_numpy())
                    harm=1-.8*(m if stage else (m>=1))
                    delay=(day-(f.fast-f.open_day).to_numpy())/100
                    assert (delay>0).all()
                    limit=np.minimum((.35-.25*harm)/.75,(.35-.75*harm)/.25)/delay
                    w=h[rule].ravel()
                    v=limit.ravel()
                    i=v.argsort()
                    pay=np.r_[np.cumsum(w[i][::-1])[::-1],0]
                    r=pay[np.searchsorted(v[i],price-EPS)]
                    for a in [.10,.25,.50,1.]:
                        direct=(h[rule]*score(a*delay,harm,REF)).sum()
                        assert abs(r[round(a*200)]-direct)<1e-7
                    row[rule]=r
                for i,a in enumerate(price):data.append(dict(sample=sample,family=fam,block=block,gamma=stage,alpha=a,n=len(f),
                         **{k:v[i] for k,v in row.items()}))
    d=pd.DataFrame(data)
    pooled=d.groupby(['sample','family','gamma','alpha']).sum(numeric_only=True).reset_index()
    pooled['block']=0
    d=pd.concat([d,pooled])
    for name in ['S1','B1','S2','B2']:d[name]=d[name]*100/d.n
    for i in '12':d['gap'+i]=d['S'+i]-d['B'+i]
    check=pd.read_csv(out/'summary.csv').query("subset=='late'")
    for name,alpha,stage in [('reference',.25,1),('final',.25,0),('low_cost_final',.10,0),('high_delay_cost',1.,1)]:
        e=d[(d.block==0)&(d.alpha==alpha)&(d.gamma==stage)].set_index(['sample','family'])
        for key in ['S1','B1','S2','B2']:
            r=check[(check.test==name)&(check.rule==key+'-90')].set_index(['sample','family']).joint*100
            assert (e[key]-r).abs().max()<1e-7
    d.to_csv(out/'authority_curve.csv',index=False,float_format='%.12g')
if __name__=='__main__':curves(ROOT/'results')
