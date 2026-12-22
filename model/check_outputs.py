"""Check the 327 numerical benchmarks and additional diagnostic comparisons."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys, json
if not __debug__:
    raise SystemExit("Enable assertions to verify results.")
root=Path(sys.argv[1]).resolve()
tab={int(k):v for k,v in json.loads(Path(__file__).with_name("benchmarks.json").read_text()).items()}
def read(t,check=True):
    d=pd.read_csv(root/'results'/(t+'.csv'))
    return d.query('sample=="validation"') if 'sample' in d and check else d
num=0
def check(y,values):
    global num
    exact=np.array([float(x.replace(',','')) for x in y]);exp=np.array(values,dtype=float)
    assert exp.shape==exact.shape and np.allclose(exact,exp,atol=.005001,rtol=0),(y,values)
    num+=len(y)
d=read('dates').set_index(['stat','family'])
w=read('windows_first_warning').set_index('family')
for row,f in zip(tab[4],['days_continuation','days_lift','days_saved','n','can_finish','missed','days_left','changed','development_ge1'],strict=True):
    check(row[1:],[d.loc[(f,fam),'median'] if f in ['days_continuation','days_lift','days_saved'] else w.loc[fam,f] for fam in ('constant','rising')])
s=read('summary').query("subset=='all'").set_index(['test','family','rule'])
for r in tab[5]:
    row=s.loc['reference']
    fields=['complete','joint']
    check(r[1:],100*np.array([*row.loc[('constant',r[0]),fields],*row.loc[('rising',r[0]),fields+['complete_reject','incomplete_accept']]]))
f=read('feasibility_totals',False).query("family=='rising' and subset=='refused'").set_index('sample')
for r,t in zip(tab[6],['neither','only_finish','only_joint','separate','w90_both','n'],strict=True):
    check(r[1:],[f.loc[sam,t] for sam in ['discovery','validation']])
a=read('authority').query("block==0 and family=='rising' and subset=='late' and floor==0").set_index('rule')
for r in tab[7]:
    code=r[0]
    check(r[1:],a.loc[code,['complete','actor1','actor2','joint','gain','lost']])
f=read('windows_failures').query("family=='rising'").set_index(['objective','rule'])
for r in tab[8]:
    z=f.loc['finish' if r[0]=='Completion' else 'reference',r[1]]
    check(r[2:],z[['empty','recognition','early','late_or_none','attained']].values*100/z.n)
f=read('authority_interim').query("rule=='C+' and family=='rising'").set_index(['nu','rho','k'])
for r in tab[9]:
    check(r[1:],[f.loc[(float(r[0][:-1])/100,rho,k),'coverage'] for rho in [.8,1.] for k in [0,.05,.10]])
for r,t in zip(tab[10],['reference','final','completion_only','impaired','lag14','cost20','wider','no_worse','final_no_worse'],strict=True):
    check(r[1:],[100*s.loc[(t,'rising',code),'joint'] for code in ['C','C+','Z+','I60','S2-90']])
f=read('beliefs').query("gamma==1 and family=='rising'").set_index(['alpha1','alpha2'])
for r in tab[11]:
    row=f.loc[float(r[0]),float(r[1])]
    check(r[2:6]+[r[6].split('(')[1].rstrip(')')],row[['I60','C','C+','Z+','max']])
    assert row.winners==r[-1].split()[0]
f=read('mixtures',False).query("block==0").set_index(['strategy','sample'])
for r,t in zip(tab[12],['single','same_mix','blind_lp','workload'],strict=True):
    check(r[1:],[f.loc[(t,part),col] for col in ['worst_regret','worst_coverage'] for part in ['discovery','validation']])
f=read('menu_aspirations').set_index(['menu','aspiration'])
for r,t in zip(tab[13],['report','plus_immediate','lift','staff','full'],strict=True):
    check(r[1:],[f.loc[(t,'both_C'),'instructions']]+[f.loc[(t,x),'under_50'] for x in ['earliest','actor1_C','actor2_C','both_C']]+[f.loc[(t,'both_C'),'minimum_best']])
assert num==327
print('Verified',num,'numerical benchmarks in Tables 4–13.')
# Timing and authority checks.
j=read('joint_feasibility').query("part=='validation' and family=='rising' and conflict")
a=read('windows_dates_by_case').merge(j[['path','context']])
assert len(j)==370 and a.path.nunique()==120 and (a.missed&a.assent_S1).sum()==102
assert np.all(a.finish_last<a.reference_first)
assert [j[k].sum() for k in ['cost_infeasible','w60','w60_staff','any_both']]==[362,5,225,225]
assert (j.cost_infeasible&j.cost_infeasible_staff).sum()==120
e=read('implementation').query('chi==1').set_index('package')
assert e.together.idxmax()=='B2-60+' and round(e.together.max(),2)==9.18
f=read('authority_curve').query("family=='rising' and block==0 and gamma==1").set_index('alpha')
assert np.allclose(f.loc[[.10,.25],['gap1','gap2']],[[9.51,10.54],[-6.82,-4.39]],atol=.005)
for _,v in read('authority',False).query("family=='rising' and block>0 and floor==0 and subset=='late'").groupby(['sample','block']):
    d=v.set_index('rule')
    for k in ('1','2'):
        assert d.loc['S'+k,'complete']>d.loc['B'+k,'complete'] and d.loc['S'+k,'joint']<d.loc['B'+k,'joint']
d=read('windows_dated_examples').query('kind=="partial" and selection=="split"')
assert d[d.target].day.tolist()==[199,200]+list(range(205,242))
g=read('windows_staging').query("family=='rising'")
assert g.split.max()==126 and g[g.split==126].gamma.tolist()==[.87,.88]
assert g[g.gamma==.95].split.iloc[0]==66
assert read('windows_windows',False).differences.sum()==0
print('Verified figure sources, interval examples, intersection counts, implementation rates and authority contrasts.')

# Matched checks under common technological histories and common filings.
x=read('paired_technology')
assert len(x)==256 and np.allclose(x.constant-x.rising,x.difference)
assert np.allclose(x[['rising','constant','difference']].median(),[215,274,61],atol=.5)
x=read('signal_accuracy').query("family=='rising' and objective=='finish'").sort_values('reports')
assert np.allclose(x[['no_signal','no_true_signal','error_in_first']],[[19.46,21.49,19.01],[27.88,29.19,10.47]],atol=.005)
x=read('late_remedies').query("family=='rising'").sort_values('exponent')
assert x[['accepted','continuation','gained','lost']].values.tolist()==[[326,304,90,68],[225,0,225,0],[114,0,114,0]]
assert np.all(x.accepted-x.continuation==x.gained-x.lost)
assert read('smooth_signoff').query("family=='rising'").sort_values('days').multiple.tolist()==[66,6,0,0]
x=read('same_cases').query("family=='rising'").iloc[0]
assert [x.n,x.low,x.target,x.different]==[8192,6363,6363,0]
v=read('response').query("family=='rising' and block==0 and exponent==1 and alpha==0.25")
def contrast(a):
 return [a['S1']-a['B1'],a['S2']-a['B2'],a['S1']-a['F1'],a['S2']-a['F2']]
for fraction,expect in [(0,[2.34,6.81,2.17,6.24]),(1,[-6.82,-4.39,-5.90,-3.92])]:
 a=v.query('chi==@fraction and slack==0').set_index('rule')
 assert np.allclose(contrast(a.joint),expect,atol=.005)
 assert np.allclose(contrast(a.complete),[15.17,15.28,12.91,13.56],atol=.005)
assert np.allclose(contrast(v.query('chi==1 and slack==60').set_index('rule').joint)[:2],[-3.59,.47],atol=.005)
print('Verified matched paths, signoff, sequencing, signal accuracy, filings and service transmission.')


# Table D.1. Officer minus board, in percentage points, for one and two reports.
# The response grid varies the timing of repairs and transmission to services.
response=read('response').query("family=='rising' and block==0 and slack==0")
for power,share,loss,board,expected in [
    (1,1,.10,'B',[9.51,10.54]),
    (1,1,.25,'B',[-6.82,-4.39]),
    (1,0,.25,'B',[2.34,6.81]),
    (1,.5,.25,'B',[-3.97,.17]),
    (1,0,.25,'F',[2.17,6.24]),
    (1,1,.25,'F',[-5.90,-3.92]),
    (.5,1,.10,'B',[4.27,4.34]),
    (.5,1,.25,'B',[-12.61,-11.43]),
    (2,1,.10,'B',[12.33,13.21]),
    (2,1,.25,'B',[-3.64,-1.14]),
]:
    rates=response.query('exponent==@power and chi==@share and alpha==@loss').set_index('rule').joint
    gaps=[rates['S'+j]-rates[board+j] for j in '12']
    np.testing.assert_allclose(gaps,expected,atol=.005001,rtol=0)
# The final-signoff comparison comes from the separate authority curve.
signoff=read('authority_curve').query("family=='rising' and block==0 and gamma==0 and alpha==0.25")
np.testing.assert_allclose(signoff[['gap1','gap2']].values,[[-.14,2.25]],atol=.005001,rtol=0)
print('Verified all 22 joint coverage contrasts in Table D.1.')
