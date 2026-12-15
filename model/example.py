"""A deliberately selected teaching case and a repeat of the benchmark timing checks."""
from linked import *
def demonstration(out):
    f=old.contexts('validation').query("family=='rising' and panel=='broad'").copy()
    f['fast']=f.path.map(pd.read_csv(out/'validation_fast.csv',float_precision='round_trip').set_index('path').fast)
    z=np.load(ROOT/'baseline'/'validation'/'first_use.npz')
    O=f.open_day.to_numpy(); L=f.duration.to_numpy()
    tab=[]
    for name,U in [('Z',f.fast),('C',f.base_300+14),('I60',z['u60'][f.row,0]),('I90',z['u90'][f.row,0])]:
        for plus in [0,1]:
            m=np.minimum(1,(1+.25*plus)*(U-O)/L)
            H=1-.8*m
            B=(U-f.fast)*.25/100+.1*plus
            x=.75*B+.25*H;y=.25*B+.75*H
            tab.append(pd.DataFrame(dict(name=name+'+'*plus,days=U-O,m=m,B=B,H=H,x=x,y=y,agreement=np.maximum(x,y)<=.35)))
    s=np.stack([t.x for t in tab]);r=np.stack([t.y for t in tab]);ok=(np.maximum(s,r)<=.35)
    j=np.flatnonzero(ok[3] & (ok.sum(0)==1)&(np.argmin(s,axis=0)==0)&(np.argmin(r,axis=0)==4)&(s[0]<=.35)&(r[4]<=.35)&(tab[3].m<1).to_numpy())
    f.iloc[j][['path','context','duration']].to_csv(out/'illustrative_set.csv',index=False)
    i=j[0]
    q=pd.DataFrame([t.iloc[i] for t in tab])
    for k in ['path','context','duration','open_day']:q[k]=f.iloc[i][k]
    Hmax=np.minimum((.35-.25*q.B)/.75,(.35-.75*q.B)/.25)
    q['gamma_min_if_incomplete']=np.where(q.m<1,(1-Hmax)/(.8*q.m),np.nan)
    q.to_csv(out/'example.csv',index=False,float_format='%.12g')
    assert len(j)==395 and q.iloc[0].path=='vr01-001' and q.iloc[0].context==14
def calendars(out):
    sample='validation'
    f=old.contexts(sample).query("panel=='broad'").copy()
    z=np.load(ROOT/'baseline'/sample/'first_use.npz')
    u=z['u90']
    cases=[]; matched=[]
    for fam,g in f.groupby('family'):
        L=g.duration.to_numpy()
        allowed=(np.arange(365)[None,:]<L[:,None])
        success=allowed&(u[g.row]>=((g.open_day+g.duration).to_numpy()[:,None]))
        last=np.where(success,np.arange(365),-1).max(1)
        late=(g.base_300+14-g.open_day<g.duration).to_numpy()
        cert=(np.maximum(0,np.ceil((g.base_250-g.open_day-g.first_test)/14))*14+g.first_test+g.validation_days).to_numpy()
        missed=(late&(last>=0)&(cert>last))
        rem=(g.base_300+14-g.open_day).to_numpy()-cert
        cases.append(dict(family=fam,late=late.sum(),feasible=(late&(last>=0)).sum(),missed=missed.sum(),
                          median_days=np.median(rem[missed]),timely_initial=(~late).sum()))
        k=g.loc[late].reset_index(drop=True)
        d=last[late]
        read,t,cert1,_,_,_=old.sched(k)
        a,b=old.transitions(k,t,'persistent')
        hp=old.first(a,b,np.ones_like(t),2)
        effective=cert1+k.implementation_days.to_numpy()
        S=(hp[:-1]*(effective<=d)).sum()/len(k)
        for cycle in [7,30,60,90]:
            total=0.
            for phase in range(cycle):
                lag=(phase-k.open_day.to_numpy()-cert1)%cycle
                B=old.first(a,b,lag<14,1)
                total+=(B[:-1]*(effective+lag<=d)).sum()
            board=total/(cycle*len(k))
            matched.append(dict(family=fam,cycle=cycle,B_pct=100*board,S_pct=S*100,net_pct=(S-board)*100))
    a=pd.DataFrame(cases).set_index('family')
    b=pd.read_csv(ROOT/'baseline'/sample/'deadline_summary.csv').set_index('family')
    for s,t in zip(['late','feasible','missed','median_days'],['late','feasible','already_closed','remaining_median']):
        assert np.max(abs(a[s]-b[t]))<1.e-7
    q=pd.DataFrame(matched).set_index(['family','cycle'])
    ref=pd.read_csv(ROOT/'baseline'/sample/'matched.csv').query("noise=='persistent'").set_index(['family','cycle'])
    for name in ['B_pct','S_pct','net_pct']:assert np.max(abs(q[name]-ref[name]))<1.e-7
    a.to_csv(out/'deadline_check.csv',float_format='%.10g')
    q.to_csv(out/'calendar_check.csv',float_format='%.10g')
if __name__=='__main__':
    demonstration(ROOT/'results');calendars(ROOT/'results')
