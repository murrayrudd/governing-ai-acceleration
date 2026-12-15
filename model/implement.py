"""Compare ex post attainable combinations with rule-based activation in the same cases."""
from linked import *
def delivered(out):
    cl=pd.read_csv(out/'joint_feasibility.csv')
    tab=[]
    for sample in ('discovery','validation'):
        f=old.contexts(sample).query("panel=='broad' and family=='rising' and base_300+14-open_day<duration").copy()
        t=pd.read_csv(out/(sample+'_fast.csv'),float_precision='round_trip')
        f['fast']=f.path.map(t.set_index('path').fast)
        cache=np.load(ROOT/'baseline'/sample/'first_use.npz')
        z={k:cache[k] for k in cache.files}
        c=cl[(cl.part==sample)&(cl.family=='rising')]
        assert list(zip(f.path,f.context))==list(zip(c.path,c.context))
        f=f[c.conflict.to_numpy()].reset_index(drop=True)
        D,_=ledger(f,z)
        for plus in (0,1):
            for chi in [1.,0.]:
                s=REF._replace(chi=chi)
                dm=consequence(D,plus,s)
                good=score(*gaps(dm,plus,s),s);fin=(dm[1]>=1)
                raw=(D['G']@np.column_stack([good,fin,good&fin])).reshape(len(f),N,3)
                for i,key in enumerate(UNITS):
                    joint,complete,together=raw[:,i,:].mean(0)*100
                    if chi==1:
                        candidates=c[c.conflict]
                        possible=candidates[(('w'+key[-2:]) if key not in ['Z','C'] else key)+('_staff' if plus else '')] if (plus or key not in ['Z','C']) else np.zeros(len(f),bool)
                        assert abs(raw[:,i,2][~possible]).sum()<1e-7
                    tab.append(dict(sample=sample,n=len(f),chi=chi,package=PACK[plus*N+i],
                                    joint=joint,complete=complete,together=together))
    pd.DataFrame(tab).to_csv(out/'implementation.csv',index=False,float_format='%.12g')
if __name__=='__main__':delivered(ROOT/'results')
