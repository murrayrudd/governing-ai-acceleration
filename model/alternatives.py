"""Ex post feasibility across dates and instruments. This is an upper bound, not a policy chosen in advance."""
from linked import ROOT,old,EPS
import numpy as np
import pandas as pd
def attainable(out):
    rows=[]
    archive=pd.read_csv(out/'windows_dates_by_case.csv')
    for part in ['discovery','validation']:
        full=old.contexts(part).query("panel=='broad' and base_300+14-open_day<duration").copy()
        z=np.load(ROOT/'baseline'/part/'first_use.npz')
        full['fast']=full.path.map(pd.read_csv(out/(part+'_fast.csv'),float_precision='round_trip').set_index('path').fast)
        for family,a in full.groupby('family'):
            a=a.reset_index(drop=True)
            work=a.duration.to_numpy()[:,None]
            base=(a.base_300+14-a.open_day).to_numpy()[:,None]
            fast=(a.fast-a.open_day).to_numpy()[:,None]
            test=archive[(archive.part==part)&(archive.family==family)]
            assert test.path.tolist()==a.path.tolist() and test.context.tolist()==a.context.tolist()
            # Full remedy leaves H=.20. Benefit ceilings under (w1,w2)=(.25,.75) give min(.40,.80)=.40.
            def simultaneous(day,extra):
                return (day>=work/(1+.25*extra)) & (day<=fast+160-40*extra+EPS)
            outtab=a[['path','context','part','family','block','duration']].copy()
            outtab['excluded']=test.assent_C.to_numpy()
            outtab['finish']=test.finish_last.to_numpy()>=0
            outtab['joint']=test.reference_last.to_numpy()>=0
            d=np.arange(365)[None,:]
            for step in ['u','h']:
                for w in [60,90]:
                    day=z[step+str(w)][a.row]-a.open_day.to_numpy()[:,None]
                    for extra in [0,1]:
                        valid=(d<work/(1+.25*extra))&(d<base-14)
                        target=simultaneous(day,extra)&valid
                        b=.25*(day-fast)/100+.1*extra
                        m=np.minimum(1,(1+.25*extra)*day/work)
                        h=1-.8*m
                        assert np.array_equal(target,(m>=1)&(np.maximum(.75*b+.25*h,.25*b+.75*h)<=.35+EPS)&valid)
                        key='w'+str(w)+('_staff' if extra else '')
                        if step=='u':outtab[key]=target.any(axis=1)
                        else:assert np.array_equal(outtab[key],target.any(axis=1))
            outtab['C_staff']=simultaneous(base,1)[:,0]
            outtab['Z_staff']=simultaneous(fast,1)[:,0]
            x=(~outtab.excluded)&outtab.finish&outtab.joint&~outtab.w90
            outtab['conflict']=x
            assert np.array_equal(x,(~outtab.excluded)&(test.reference_first.to_numpy()>test.finish_last.to_numpy())&outtab.finish)
            outtab['cost_infeasible']=(work>fast+160)[:,0]
            outtab['cost_infeasible_staff']=(work/1.25>fast+120)[:,0]
            outtab['any_staff']=outtab[['w60_staff','w90_staff','C_staff','Z_staff']].any(axis=1)
            outtab['any_both']=outtab[['w60','w90','any_staff']].any(axis=1)
            assert not (outtab.cost_infeasible&(outtab.w60|outtab.w90)).any()
            assert not (outtab.cost_infeasible_staff&outtab.any_staff).any()
            rows.append(outtab)
    y=pd.concat(rows)
    y.to_csv(out/'joint_feasibility.csv',index=False)
    results=[]
    for (part,fam),d in y.groupby(['part','family']):
        for name,z in [('all_late',d),('refused',d[~d.excluded]),('separate',d[d.conflict])]:
            a=dict(sample=part,family=fam,subset=name,n=len(z))
            a['neither']=(~z.finish&~z.joint).sum()
            a['only_finish']=(z.finish&~z.joint).sum()
            a['only_joint']=(~z.finish&z.joint).sum()
            a['w90_both']=z.w90.sum()
            a['separate']=(z.finish&z.joint&~z.w90).sum()
            a['w60_both']=z.w60.sum()
            a['either_wait']=(z.w60|z.w90).sum()
            a['no_room']=z.cost_infeasible.sum()
            a['no_room_even_staff']=(z.cost_infeasible&z.cost_infeasible_staff).sum()
            a['added_capacity']=z.any_staff.sum()
            a['staff_C']=z.C_staff.sum()
            a['staff_Z']=z.Z_staff.sum()
            a['all_both']=z.any_both.sum()
            assert sum(a[k] for k in ['neither','only_finish','only_joint','w90_both','separate'])==a['n']
            results.append(a)
    q=pd.DataFrame(results)
    q.to_csv(out/'feasibility_totals.csv',index=False)
    print(q.loc[(q.family=='rising')&(q.subset!='all_late')].to_string(index=False))
if __name__=='__main__':attainable(ROOT/'results')
