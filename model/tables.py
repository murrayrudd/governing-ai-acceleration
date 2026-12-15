from select_rules import *
def tables(out):
    effects=[];meetings=[];fs=[]
    for part in ['discovery','validation']:
        a=pd.read_csv(out/(part+'_outcomes.csv'))
        b=pd.read_csv(out/(part+'_histories.csv'))
        t=pd.read_csv(out/(part+'_fast.csv'))
        for f,g in t.groupby('family'):
            for k,vec in [('days_continuation',g.base_300-g.open_day+14),('days_lift',g.fast-g.open_day),('days_saved',g.saved_days)]:
                fs.append(dict(sample=part,family=f,stat=k,q25=vec.quantile(.25),median=vec.median(),q75=vec.quantile(.75),lowest=vec.min(),highest=vec.max()))
        y=a.groupby(['sample','family','test','subset','rule'])[list(a)[6:]].sum()
        y.iloc[:,1:]=y.iloc[:,1:].div(y.n,axis=0)
        y['net_pp']=(y.gain_C-y.loss_C)*100
        effects.append(y.reset_index())
        w=b.groupby(['sample','family','test','subset'])[['n','both','S_gain','S_loss']].sum()
        w.iloc[:,1:]=w.iloc[:,1:].div(w.n,axis=0)*100
        w['B_pct']=w.both+w.S_loss;w['S_pct']=w.both+w.S_gain
        w['diff_pp']=w.S_gain-w.S_loss
        meetings.append(w.reset_index())
    for name,data in [('summary',pd.concat(effects)),('paired',pd.concat(meetings)),('dates',pd.DataFrame(fs))]:
        data.to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
if __name__=='__main__':tables(ROOT/'results')
