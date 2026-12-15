"""Post hoc value-filter test. Change only the service aspiration, after selection.
The two actors can have different net service targets in a shared history.
"""
from select_rules import *
def targets(out):
    fixed,conditional=freeze(out)
    results=[]; ranking=[]; menu_results=[]
    # Reference (0,0) reproduces main choices. A one means a one-sided
    # shortfall relative to continuation, with no bonus above that aspiration.
    names=['earliest','actor1_C','actor2_C','both_C']
    choices={}
    for part in ['discovery','validation']:
        frame=old.contexts(part).query('panel=="broad"').copy()
        t=pd.read_csv(out/(part+'_fast.csv'),float_precision='round_trip')
        frame['fast']=frame.path.map(t.set_index('path').fast)
        load=np.load(ROOT/'baseline'/part/'first_use.npz')
        z={k:load[k] for k in load.files}
        data=np.zeros((4,2,4,len(CELLS),len(PACK),9))
        for (fam,b),g in frame.groupby(['family','block']):
            D,_=ledger(g.reset_index(drop=True),z)
            for plus in [False,True]:
                dm=consequence(D,plus,REF)
                for j,s in enumerate(CELLS):
                    B,H=gaps(dm,plus,s)
                    BC=s.alpha*(D['base']-D['fast'])/100
                    net=np.maximum(0.,B-BC)
                    p,q,_=score(B,H,s,parts=True)
                    x,y,_=score(net,H,s,parts=True)
                    a=np.column_stack([p&q,x&q,p&y,x&y])
                    assert (a[:,3]>=a[:,0]).all()
                    vals=(D['Q']@a).reshape(9,N,4).transpose(2,1,0)
                    data[:,LABELS.index(fam),b-1,j,int(plus)*N:(1+int(plus))*N]=vals
        ref=cover(read(part,out),part)
        for j,name in enumerate(names):
            Y=cover(data[j],part)
            for m,allowed in dict(report={1,*range(4,16)},plus_immediate=set(range(1,16)),lift=set(range(16)),
                                      staff=set(range(1,16))|set(range(17,32)),full=set(range(32))).items():
                keep=[i for i,(_,l,r) in enumerate(RULES) if l in allowed and r in allowed]
                best=Y[:,keep].max(axis=1)
                assert np.all(best+1e-8>=Y[:,1])
                menu_results.append(dict(sample=part,aspiration=name,menu=m,instructions=len(keep),minimum_best=best.min(),
                                  minimum_C=Y[:,1].min(),under_50=(best<50-1e-9).sum()))
            if j==0:assert np.max(abs(Y-ref))<1e-7
            if part=='discovery':choices[name]=select(Y)[0]
            u,v=choices[name]
            m=Y.max(1)
            for k,case in enumerate(Y):
                a=int(np.flatnonzero(case[:2*N]>=case[:2*N].max()-1.e-9)[0])
                results.append(dict(sample=part,aspiration=name,cell=k,single_best=PACK[a],
                    best=m[k],frozen=case[fixed],conditional=case[conditional],**dict(zip(PACK,case[:2*N]))))
            for label,i in [('fixed',fixed),('conditional',conditional),('diagnostic_single',u),('diagnostic_split',v)]:
                ranking.append(dict(sample=part,aspiration=name,strategy=label,rule=describe(i),
                    worst_regret=(m-Y[:,i]).max(),min_coverage=Y[:,i].min()))
    pd.DataFrame(menu_results).to_csv(out/'menu_aspirations.csv',index=False,float_format='%.12g')
    pd.DataFrame(results).to_csv(out/'aspirations.csv',index=False,float_format='%.12g')
    pd.DataFrame(ranking).to_csv(out/'target_regret.csv',index=False,float_format='%.12g')
if __name__=='__main__':targets(ROOT/'results')
