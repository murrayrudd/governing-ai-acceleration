"""Treat the continuation aspiration independently using only saved dates and inputs."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
def check_measures(out):
    results=pd.read_csv(out/'aspirations.csv')
    cells=pd.read_csv(out/'cells.csv').query('block==0')
    rows=[]
    for part in ['validation','discovery']:
        f=pd.read_csv(ROOT/'baseline'/'design'/(part+'_contexts.csv')).query("panel=='broad'").merge(pd.read_csv(out/(part+'_fast.csv')),on='path')
        for i,r in cells[cells['sample']==part].iterrows():
            t=f[f.family==r.family]
            case=results[(results['sample']==part)&(results.cell==r.cell)]
            tC=t.base_300+14
            for lift in [False,True]:
                for boost in [False,True]:
                    label=('Z' if lift else 'C')+('+' if boost else '')
                    tuse=t.fast if lift else tC
                    x=(tuse-t.open_day)*(1.25 if boost else 1.)/t.duration
                    H=r.h*(1-.8*(np.minimum(1.,x) if r.gamma==1 else (x>=1)))
                    B=(.1 if boost else 0.)+.01*r.alpha*(tuse-t.fast)
                    relative=np.maximum(0,(.1 if boost else 0.)+.01*r.alpha*(tuse-tC))
                    for name,v,w in [('earliest',B,B),('both_C',relative,relative),('actor1_C',relative,B),('actor2_C',B,relative)]:
                        joint=(v*(1-r.a)+H*r.a<=.35+1.e-11)&(w*r.a+H*(1-r.a)<=.35+1.e-11)
                        ans=case[case.aspiration==name][label].iloc[0]
                        err=abs(ans-joint.mean()*100)
                        rows.append(dict(sample=part,cell=r.cell,rule=label,target=name,abs_error_pp=err))
                        assert err<1.e-7
    pd.DataFrame(rows).groupby('sample').abs_error_pp.agg(['size','max']).to_csv(out/'target_audit.csv',float_format='%.12g')
if __name__=='__main__':check_measures(ROOT/'results')
