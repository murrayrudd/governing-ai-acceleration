"""Independent checks on selected finite report histories, original timings and selection."""
from select_rules import *
from itertools import product
import math
def verify_inputs():
    for p in ['DESIGN.sha256','INPUTS.sha256']:
        for line in (ROOT/p).read_text().splitlines():
            h,f=line.split('  ')
            assert digest(ROOT/f)==h,(p,f)
def brute(out):
    # Independently enumerate every sequence through scheduled finish for 8 short cases.
    # No imports of the original stopping-time recursion in this finite comparison.
    t=pd.read_csv(out/'validation_fast.csv',float_precision='round_trip')
    prop=pd.read_csv(out/'case_probabilities.csv.gz')
    frame=old.contexts('validation').query('panel=="broad" and duration<=125')
    z0=np.load(ROOT/'baseline'/'validation'/'first_use.npz')
    z={w:z0['u'+str(w)] for w in (60,90)}
    checks=[]
    for (_,b),g in frame.groupby(['family','block']):
        f=g.sort_values(['base_250','duration']).iloc[0]
        L=int(f.duration);op=int(f.open_day);T=f.base_300-op
        fast=float(t.fast.iloc[f.row])-op
        prior=prop.loc[(prop.path==f.path)&(prop.context==f.context)].set_index('rule')
        expected=np.zeros((len(PACK),2))
        days=list(range(f.first_test,L,14))
        true=[op+d>=f.base_250 for d in days]
        cert=[d+f.validation_days for d in days]
        def outcome(label,d,w,extra):
            if d>=L/(1.25 if extra else 1):d=L
            u=fast if label=='Z' else (T+14 if label=='C' or d>=L else z[w][f.row,d]-op)
            m=min(1.,u*(1.25 if extra else 1.)/L)
            g=.25*(u-fast)/100+.1*extra
            h=1-.8*m
            return np.array([m==1.,max(.25*g+.75*h,.75*g+.25*h)<=.35+1e-11],float)
        mass=0
        for bits in product((0,1),repeat=len(days)):
            p=1.
            for k,b0 in enumerate(bits):
                a=(1-f.fn if true[k] else f.fp)
                if k and true[k]==true[k-1]:a=(1-f.rho)*a+f.rho*bits[k-1]
                p*=a if b0 else 1-a
            mass+=p
            q=[c for c,x in zip(cert,bits) if x]
            r=[c for i,c in enumerate(cert) if i and bits[i] and bits[i-1]]
            S1=min(q,default=L)+f.implementation_days
            S2=min(r,default=L)+f.implementation_days
            B1=B2=F1=L
            for mt in range((f.phase-op)%f.cycle,L,f.cycle):
                valid=[flag for flag,c in zip(bits,cert) if c<=mt]
                d=mt+f.implementation_days
                if any(valid):F1=min(F1,d)
                if valid and valid[-1]:B1=min(B1,d)
                if len(valid)>1 and all(valid[-2:]):B2=min(B2,d)
            first={'B1':B1,'B2':B2,'F1':F1,'S1':S1,'S2':S2,'J':min(S2,B1)}
            for j,name in enumerate(PACK):
                label=name.rstrip('+')
                if '-' in label:
                    proc,w=label.split('-')
                    d=first[proc]
                else:d,w=0,(label[1:] if label.startswith('I') else 0)
                expected[j]+=p*outcome(label,int(d),int(w),j>=N)
        assert abs(mass-1.)<1e-10
        diff=np.abs(prior.loc[PACK,['timely','joint']].to_numpy()-expected)
        assert diff.max()<1e-9,diff.max()
        checks.append(dict(path=f.path,context=f.context,history_count=2**len(days),comparisons=2*len(PACK),max_error=diff.max()))
    pd.DataFrame(checks).to_csv(out/'enumeration.csv',index=False,float_format='%.12g')
def check(out,quick=False):
    verify_inputs()
    chosen=freeze(out)
    for part in ['discovery','validation']:
        a=pd.read_csv(out/(part+'_audit.csv'))
        assert len(a)==8 and a.max_abs_error.max()<1.e-9
        b=pd.read_csv(out/'paired.csv').query('sample==@part')
        p=pd.read_csv(out/'summary.csv').query('sample==@part')
        old_pair=pd.read_csv(ROOT/'baseline'/part/'paired.csv').query("wait==90 and panel=='broad' and scope=='protected' and noise=='persistent'")
        for f in LABELS:
            cur=b.query("family==@f and test=='timely' and subset=='late'").iloc[0]
            exact=old_pair.query('family==@f').iloc[0]
            assert abs(cur.S_gain-exact.gain_pct)<1.e-7 and abs(cur.S_loss-exact.loss_pct)<1.e-7
        for r in b.itertuples():
            same=p.loc[(p.test==('reference' if r.test=='timely' else r.test))&(p.family==r.family)&(p.subset==r.subset)].set_index('rule')
            for v,k in [(r.S_pct,'S2-90'),(r.B_pct,'B1-90')]:
                assert abs(same.loc[k,'complete' if r.test=='timely' else 'joint']*100-v)<1e-7
        assert np.max(np.abs(p.complete-p.complete_reject+p.incomplete_accept-p.joint))<1e-8
        assert np.all(p.joint <= np.minimum(p.actor1,p.actor2)+1e-9)
        for name in ['weak_remedy','no_effect']:assert p.query('test==@name').joint.max()<1.e-9
        assert p.query("rule=='C+' and test=='no_worse'").joint.max()==0
        # Check all workload rules on a subset of cells by addition of the original bins.
        raw=read(part,out); y=cover(raw,part)
        for j in (0,7,14,20,36,46,57,63):
            u=raw[j//32,:,j%32,:,:].sum(axis=0)
            scores=[]
            for cap,i,k in RULES:
                ncut=9 if not cap else list(CUTS).index(cap)+1
                scores.append((u[i,:ncut].sum()+u[k,ncut:].sum())*100/a.n.sum()*2)
            assert np.max(abs(y[j]-scores))<1e-8
    st=pd.read_csv(out/'stress.csv').query("subset=='all' and test=='reference'").groupby('family').sum(numeric_only=True)
    cells=pd.read_csv(out/'cells.csv').query("sample=='validation' and block==0").set_index('cell')
    for fam,j in zip(LABELS,[14,46]):
        for i in ['fixed','conditional']:
            assert abs(100*st.loc[fam,i]/st.loc[fam,'n']-cells.loc[j,i+'_pct'])<1.e-7
    if not quick:brute(out)
    print('Checks passed on linked outcomes, matched reports, adverse cases, and workload rules.',flush=True)
if __name__=='__main__':check(ROOT/'results','--quick' in sys.argv)
