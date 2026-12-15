"""Render an offline results reader directly from the checked tables."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
BASE=Path(__file__).resolve().parent
def build(source,dest):
    x=pd.read_csv(source/'aspirations.csv').query("sample=='validation'")
    w=pd.read_csv(source/'summary.csv').query("sample=='validation' & test=='reference' & subset=='all'")
    names=list(x)[7:]
    assert len(names)==32 and len(x)==256
    data={k:{str(int(r.cell)):[round(float(r.best),9),round(float(r.conditional),9)]+[round(float(r[a]),9) for a in names]
           for _,r in t.iterrows()} for k,t in x.groupby('aspiration')}
    comp=[[round(100*w.loc[w.family==family].set_index('rule').loc[key,'complete'],9) for key in names] for family in ['constant','rising']]
    series=pd.read_csv(source/'windows_dated_examples.csv')
    fields=['day','use','duration','complete','target','development']
    dates=[series.query("kind==@kind and selection==@sel")[fields].round(6).to_numpy().tolist()
        for kind,sel in [('reference','opens_late'),('partial','split')]]
    ac=pd.read_csv(source/'authority_curve.csv').query("sample=='validation' and family=='rising' and block==0")
    costs=[ac.query('gamma==@v').sort_values('alpha')[['gap1','gap2']].round(7).to_numpy().tolist() for v in [0,1]]
    assert list(map(len,dates))==[117,242] and list(map(len,costs))==[201,201]
    tx=pd.read_csv(source/'response.csv').query("sample=='validation' and family=='rising' and block==0 and exponent==1 and alpha==0.25 and slack==0")
    tx=tx.pivot(index='chi',columns='rule',values='joint').sort_index()
    assert np.allclose(tx.index,np.arange(21)/20)
    assert np.isfinite(tx.to_numpy()).all()
    carry=tx[['B1','B2','F1','F2','S1','S2']].round(9).to_numpy().tolist()
    page=(BASE/'reader-template.html.in').read_text()
    dest.write_text(page.replace('__JS_DATA__',json.dumps(dict(names=names,coverage=data,timely=comp,dates=dates,costs=costs,carry=carry),separators=(',',':'))))
if __name__=='__main__':build(BASE/'results',BASE/'explore.html')
