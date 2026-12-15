"""Fixed input design for the initial timing model. No outcomes are requested by this module."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import qmc
BASE=Path(__file__).resolve().parent
PLAN=BASE/'design'
# seed family, number of independent replicates, base-two exponent per family
PARTS={'pilot':(17651,1,5),'discovery':(38603,4,7),'validation':(59657,4,6)}
FAMILIES=('constant','rising')
def sobol(power,d,seed):
    return qmc.Sobol(d,scramble=True,seed=int(seed),bits=30).random_base2(power)
def design():
    paths=[]
    for part,(seed,reps,m) in PARTS.items():
        for k,f in enumerate(FAMILIES):
            for b in range(1,reps+1):
                start=seed+100*k+b
                for j,(x,y,z) in enumerate(sobol(m,3,start)):
                    key=f'{part[0]}{f[0]}{b:02d}-{j+1:03d}'
                    paths.append(dict(path=key,part=part,family=f,block=b,index=j+1,tech_seed=start,
                      context_seed=100000*start+j,s=.5+.4*x,lam=.1+.9*y,c=6. if k==0 else 4.+4*z,
                      sigma=1.0+.1*k))
    a=pd.DataFrame(paths)
    assert a.path.is_unique and a.context_seed.is_unique
    assert not a.duplicated(['family','s','lam','c']).any()
    prior=pd.read_csv(BASE/'engine'/'cases.csv').astype({'c':float})
    assert not len(a.merge(prior,on=['family','s','lam','c']))
    return a
def contexts(r):
    b=sobol(5,10,r.context_seed)
    a=[]
    for i,(length,board,position,start,v,h,fp,fn,rho,p) in enumerate(b):
        cycle=[7,30,60,90][int(4*board)]
        a.append((i+1,'broad',90+int(length*276),cycle,int(position*cycle),
                  int(start*14),int(29*v),int(29*h),.1*fp,.2*fn,.9*rho,.4*p))
    a.append((0,'anchor',270,60,0,0,14,7,.05,.1,.8,.20))
    return [(r.path,*row) for row in a]
COLS=['path','context','panel','duration','cycle','phase','first_test','validation_days',
      'implementation_days','fp','fn','rho','loss']
if __name__=='__main__':
    PLAN.mkdir(exist_ok=True)
    a=design()
    a.to_csv(PLAN/'paths.csv',index=False,float_format='%.17g')
    for part in PARTS:
        x=a[a.part==part]
        d=pd.DataFrame([row for r in x.itertuples() for row in contexts(r)],columns=COLS)
        assert not d.duplicated(['path','context']).any()
        assert d.query('panel=="broad"').groupby(['path','cycle']).size().eq(8).all()
        d.to_csv(PLAN/(part+'_contexts.csv'),index=False,float_format='%.17g')
        print(part,len(x),'paths',len(d),'contexts including anchors')
