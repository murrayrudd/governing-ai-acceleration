"""Post hoc diagnostic of restrictions on available policy instruments and objectives."""
from select_rules import *
def subsets(out):
    nested={'original':{1,*range(4,16)},'plus_immediate':set(range(1,16)),
       'plus_lift':set(range(16)),'plus_staff':set(range(1,16))|set(range(17,32)),'full':set(range(32))}
    res=[];const=[];crit=[]
    for part in ['discovery','validation']:
        Y=cover(read(part,out),part)
        if part=='discovery':yd=Y.copy()
        for name,allowed in nested.items():
            mask=np.array([i in allowed and j in allowed for _,i,j in RULES])
            idx=np.flatnonzero(mask)
            for subset,ii in [('constant',idx[idx<32]),('split',idx)]:
                regret=(yd[:,idx].max(1)[:,None]-yd[:,ii]).max(0)
                a=ii[np.flatnonzero(regret<=regret.min()+1e-9)[0]]
                best=Y[:,idx].max(1)
                r=best-Y[:,a]
                res.append(dict(sample=part,menu=name,kind=subset,number=len(ii),selection_discovery=describe(a),
                       menu_regret_pp=r.max(),full_regret_pp=(Y.max(1)-Y[:,a]).max(),min_pct=Y[:,a].min(),
                       menu_floor=best.min(),cells_under50=int((best<50-1e-9).sum())))
        # Robustness criterion as an independent normative choice.
        cells=np.arange(64)
        for name,keep in [('all',cells),('main_weights',cells[::2]),('wider',cells[1::2]),('high_harm',cells[cells%8>=4]),
                          ('omit_low_alpha',cells[cells%32>=8]),('omit_high_alpha',cells[cells%32<24]),
                          ('final_only',cells[cells%4<2]),('staged',cells[cells%4>=2])]:
            y0=yd[keep]; y=Y[keep]
            for method,z in [('regret',(y0.max(1)[:,None]-y0).max(0)),('floor',-y0.min(0))]:
                ix=np.flatnonzero(z<=z.min()+1e-9)
                i=ix[0]
                crit.append(dict(sample=part,scenario=name,method=method,discovery_ties=len(ix),
                        choice=describe(i),regret_pp=(y.max(1)-y[:,i]).max(),floor_pct=y[:,i].min()))
        for i,s in enumerate(Y):
            score=s[:32]
            j=np.flatnonzero(score>=score.max()-1e-9)
            const.append(dict(sample=part,cell=i,ties=len(j),packages=' | '.join(PACK[t] for t in j),
                              joint_pct=score.max(),best_with_split=s.max()))
    for k,data in [('instruments',res),('objective',crit),('best_single',const)]:
        pd.DataFrame(data).to_csv(out/(k+'.csv'),index=False,float_format='%.12g')
if __name__=='__main__':subsets(ROOT/'results')
