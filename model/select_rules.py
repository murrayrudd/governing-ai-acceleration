"""Minimax coverage regret, computed separately by structure and assumptions.
The observable split at review opening uses the scheduled unassisted workload.
"""
import hashlib,json
from linked import *
LABELS=['constant','rising']
RULES=[(0,k,k) for k in range(2*N)]+[(int(t),i,j) for t in CUTS for i,j in product(range(2*N),repeat=2) if i!=j]
def describe(i):
    cut,a,b=RULES[i]
    return PACK[a] if not cut else (PACK[a]+' if L<='+str(cut)+' else '+PACK[b])
def read(part,out):
    arr=pd.read_csv(out/(part+'_bins.csv'),float_precision='round_trip')
    idx=pd.MultiIndex.from_product((LABELS,[1,2,3,4],range(len(CELLS)),PACK),names=['family','block','cell','rule'])
    data=arr.set_index(idx.names).loc[idx,[f'g{k}' for k in range(9)]].to_numpy().reshape(2,4,len(CELLS),2*N,9)
    assert np.isfinite(data).all()
    return data
def cover(raw,part):
    n=raw.shape[1]*(4096 if part=='discovery' else 2048)
    d=np.cumsum(raw.sum(axis=1),axis=-1).reshape(2*len(CELLS),2*N,9)*100/n
    base=d[:,:,-1]
    vals=[base]
    for k,t in enumerate(CUTS):
        left=d[:,:,k]
        alt=left[:,:,None]+(base-left)[:,None,:]
        vals.append(alt[:,~np.eye(N*2,dtype=bool)])
    y=np.column_stack(vals)
    assert y.shape==(64,len(RULES))
    assert y.min()>=-1e-9 and y.max()<=100+1e-9
    return y
def select(y):
    loss=y.max(axis=1)[:,None]-y
    regret=loss.max(axis=0)
    pick=lambda z:int(np.flatnonzero(z<=z.min()+1e-9)[0])
    return [pick(regret[:2*N]),pick(regret)],regret
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def freeze(out):
    a=cover(read('discovery',out),'discovery')
    top,r=select(a)
    obj={'choices':[{'rule_id':x,'name':describe(x),'max_regret_discovery':round(r[x],9)} for x in top],
         'protocol':digest(ROOT/'PROTOCOL.md'),'selection':digest(__file__),'simulation':digest(ROOT/'linked.py'),
         'base':digest(ROOT/'INPUTS.sha256'),'model':digest(ROOT/'release.py'),
         'bins':digest(out/'discovery_bins.csv')}
    print(json.dumps(obj['choices']),flush=True)
    dst=out/'fixed.json'
    if dst.exists():assert json.loads(dst.read_text())==obj
    else:dst.write_text(json.dumps(obj,indent=2)+'\n')
    return top
def reports(out):
    top=freeze(out)
    cells=[];ranks=[];rob=[]
    for part in ['discovery','validation']:
        raw=read(part,out)
        for j in [0,1,2,3,4]:
            y=cover(raw if j==0 else raw[:,j-1:j],part)
            b=y.max(1)
            _,r=select(y)
            for idx in sorted(set(list(range(2*N))+top)):
                ranks.append(dict(sample=part,block=j,rule_id=idx,rule=describe(idx),min_pct=y[:,idx].min(),
                                  max_pct=y[:,idx].max(),regret_pp=r[idx],worst_cell=int(np.argmax(b-y[:,idx]))))
            for k,(fam,case) in enumerate(product(LABELS,CELLS)):
                ref=np.flatnonzero(y[k]>=b[k]-1.e-9)[0]
                row=dict(sample=part,block=j,cell=k,family=fam,**case._asdict(),oracle=describe(ref),best_pct=b[k],
                         fixed_pct=y[k,top[0]],conditional_pct=y[k,top[1]],fixed_regret=b[k]-y[k,top[0]],conditional_regret=b[k]-y[k,top[1]])
                if j==0:row.update(dict(zip(PACK,y[k,:2*N])))
                cells.append(row)
            if j==0:
                for idx in range(len(RULES)):
                    rob.append(dict(sample=part,rule_id=idx,rule=describe(idx),min_pct=y[:,idx].min(),regret_pp=r[idx]))
            if j==0:print(part,'choices',[(describe(t),r[t]) for t in top],flush=True)
    for k,data in [('cells',cells),('package_regret',ranks),('menu_regret',rob)]:
        pd.DataFrame(data).to_csv(out/(k+'.csv'),index=False,float_format='%.12g')
if __name__=='__main__':
    out=ROOT/'results'
    if sys.argv[1]=='freeze':freeze(out)
    else:reports(out)
