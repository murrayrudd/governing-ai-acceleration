"""Nine model illustrations. Uses output tables only."""
import os
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
'axes.spines.right':False,'pdf.fonttype':42,'axes.labelsize':10,'xtick.labelsize':9.5,'ytick.labelsize':9.5,
'axes.edgecolor':'.25','axes.linewidth':.7,'legend.frameon':False,'axes.axisbelow':True})
def save(f,name,fig):
    f.savefig(fig/(name+'.png'),dpi=320,facecolor='white')
    f.savefig(fig/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(f)
def charts(src,fig):
    fig.mkdir(exist_ok=True)
    extra(src,fig)
    ex=pd.read_csv(src/'example.csv')
    f,ax=plt.subplots(figsize=(7.1,3.42));f.subplots_adjust(left=.107,right=.98,bottom=.19,top=.955)
    x=np.linspace(0,1.02,520)
    l1=(.35-.75*x)/.25; l2=(.35-.25*x)/.75
    ax.fill_between(x,0,np.maximum(0,np.minimum(l1,l2)),color='.895',lw=0)
    ax.plot(x,l1,color='.28',lw=1.15)
    ax.plot(x,l2,color='.28',lw=1.15,ls='--')
    ax.text(.2,.115,'Both accept',ha='center',fontsize=10,fontweight='bold')
    for r in ex.itertuples():
        ax.plot([r.B],[r.H],'o',ms=6.6 if r.agreement else 5.5,mec='k',mfc='k' if r.agreement else 'white',mew=1.2)
        dx,dy=(8,2) if r.name in ['Z','Z+','C'] else (0,18)
        if r.name=='C+':dx,dy=-7,-13
        ax.annotate(r.name,(r.B,r.H),textcoords='offset points',xytext=(dx,dy),ha=('left' if dx>0 else 'center'),fontsize=9.6,fontweight='bold' if r.agreement else 'normal')
    ax.text(.306,.708,'Actor 1 limit',ha='left',fontsize=9.5)
    ax.text(.770,.105,'Actor 2 limit',ha='center',fontsize=9.5)
    ax.set(xlim=(-.015,1.04),ylim=(0,.81),xlabel='Forgone benefits, including displaced services',ylabel='Residual harm',yticks=np.arange(0,1,.2),xticks=np.arange(0,1.01,.2))
    save(f,'overlap',fig)
    tbl=pd.read_csv(src/'price_curve.csv')
    colors=['.03','.30','.10','.33','.05']
    labels=['I60','C+','C','Z+','S2-90']
    ls=['-',(0,(6,2)),'-.',':',(0,(4,1,1,1,1,1))]
    f,axs=plt.subplots(1,2,figsize=(7.1,3.55),sharey=True)
    f.subplots_adjust(left=.090,right=.983,top=.872,bottom=.292,wspace=.102)
    for j,(ax,family) in enumerate(zip(axs,['constant','rising'])):
        a=tbl.query('family==@family and mode=="staged"').pivot(index='alpha',columns='rule',values='coverage_pct')
        ax.grid(axis='y',lw=.7,color='.88')
        for i,r in enumerate(labels):
            ax.plot(a.index,a[r],label=r,ls=ls[i],lw=[1.7,1.8,1.45,2.25,1.2][i],color=colors[i])
        ax.set_title(('A   Constant' if not j else 'B   Rising')+' elasticity',loc='left',fontsize=10.8,fontweight='bold',pad=6)
        ax.set(xticks=[0,.25,.50,.75,1.0],xlim=(0,1.01),yticks=np.arange(0,101,20),ylim=(0,104))
        if not j:ax.set_ylabel('Joint coverage (%)')
    f.text(.54,.15,'Benefits forgone per 100 days of delay',ha='center',fontsize=10)
    f.legend(*axs[0].get_legend_handles_labels(),ncol=5,loc='lower center',columnspacing=1.2,bbox_to_anchor=(.53,-.007),fontsize=9.5)
    save(f,'coverage',fig)
def extra(src,fig):
    from matplotlib.patches import Rectangle,FancyArrowPatch
    def get(n): return pd.read_csv(src/(n+'.csv'))
    f,ax=plt.subplots(figsize=(7.1,4.23))
    f.subplots_adjust(0,0,1,1);ax.set_xlim(0,7.1);ax.set_ylim(0,4.23);ax.axis('off')
    def box(x,y,w,h,title,s,shade='1'):
        ax.add_patch(Rectangle((x,y),w,h,facecolor=shade,edgecolor='.25',lw=.85))
        ax.text(x+w/2,y+h-.19,title,ha='center',va='center',fontsize=10.4,fontweight='bold')
        ax.text(x+w/2,y+(h-.30)/2-.008,s,ha='center',va='center',fontsize=9.45,linespacing=1.25)
    def arrow(x,y,a,b):
        ax.add_patch(FancyArrowPatch((x,y),(a,b),lw=1.1,mutation_scale=11,arrowstyle='-|>',color='.12',shrinkA=1,shrinkB=1))
    box(.03,3.39,3.39,.80,'Technological development','Research inputs and access to earlier\nmodels affect the date of completion.','.95')
    box(3.68,3.39,3.39,.80,'Institutional arrangements','Evidence, authority, and staffing affect\nwhen the laboratory can respond.','.95')
    box(.03,2.24,7.04,.85,'Review and use of the qualifying model','For each arrangement, follow the same initial conditions and reports to the\ndates of first eligible use, completed assessment, and corrective action.')
    box(.03,1.09,3.39,.85,'Services forgone','When would an application reach users?\nWhat other uses of staff are displaced?')
    box(3.68,1.09,3.39,.85,'Residual harm','Which findings can the laboratory act on?\nHow much harm would it avert?')
    box(.03,.035,7.04,.76,'Evaluation by each actor','Apply each actor’s assumptions and values to the same history. Retain the\narrangements meeting both standards and compare coverage across futures.','.93')
    for x in [1.73,5.37]:
        for y in [3.39,2.24,1.09]:arrow(x,y,x,y-.30)
    save(f,'framework',fig)
    # Labeled closed sets of whole days, without interpolating the two-day interval.
    d=get('windows_dates_by_case')
    f,ax=plt.subplots(figsize=(7.1,3.05))
    f.subplots_adjust(left=.28,right=.975,bottom=.22,top=.77)
    a=d.query('path=="vr01-004" and context==3').iloc[0]
    labs=['Model completion¹','Eligibility for use','Review completion','Joint acceptance']
    for i,k in enumerate(['development1','eligibility','finish','reference']):
        l=a[k+'_first'];r=a[k+'_last'];y=3-i
        ax.hlines(y,0,120,lw=1,color='.82')
        ax.barh([y],[r-l],left=[l],height=.52,color='.18' if i>1 else '.43',zorder=2)
        ax.text((r+l)/2,y,f'Days {l:.0f}–{r:.0f}',fontsize=9.3,color='white',ha='center',va='center',zorder=4)
    for xx,lab in [(85,'Validation'),(109,'Effective date')]:
        ax.vlines(xx,-.4,3.55,ls=':',color='k',lw=1.25,zorder=1)
        ax.annotate(f'{lab}\nDay {xx}',(xx,3.57),xytext=(-10 if xx==85 else 6,6),textcoords='offset points',ha='center',va='bottom',fontsize=9.4)
    ax.set(yticks=range(3,-1,-1),yticklabels=labs,xlim=(-1,122),xticks=np.arange(0,121,20),ylim=(-.5,3.6),xlabel='Effective date of the 90-day wait (days after opening)')
    ax.tick_params(axis='y',length=0,pad=8);ax.spines['left'].set_visible(False)
    ax.set_yticklabels(['Model delay ≥ 1 day','Postponed use','Review complete','Both actors accept'])
    save(f,'windows',fig)
    g=get('windows_dated_examples').query("kind=='partial' and selection=='split' and day>=194 and day<=211")
    s=get('windows_staging').query("sample=='validation' and family=='rising' and gamma>=.8")
    m=np.minimum(1,g.use/g.duration)
    H=1-.8*(.95*m+.05*(m>=1))
    B=.25*(g.use-g.lift)/100
    L1=.75*B+.25*H;L2=.25*B+.75*H
    assert (L1>=L2).all()
    f,axs=plt.subplots(1,2,figsize=(7.1,3.30));f.subplots_adjust(left=.105,right=.98,bottom=.20,top=.85,wspace=.43)
    a,b=axs
    a.set_title('A   Loss to actor 1',loc='left',fontweight='bold',fontsize=10.6)
    a.axhline(.35,color='.2',lw=.85,ls='--')
    for l,r in [(198.5,200.5),(204.5,211.5)]:a.axvspan(l,r,color='.89',ec='none')
    a.plot(g.day,L1,'k-',lw=1)
    for m0,col in [(True,'k'),(False,'white')]:
        v=g.target==m0
        a.plot(g.day[v],L1[v],'o',color='k',ms=4,mfc=col)
    a.set(xlim=(193.5,211.5),xticks=[194,198,201,205,209],ylim=(.338,.365),xlabel='Effective day',ylabel='Weighted loss')
    a.text(210.9,.3507,'Ceiling',ha='right',fontsize=9)
    b.set_title('B   Two acceptable intervals',loc='left',fontweight='bold',fontsize=10.6)
    b.plot(100*s.gamma,s.split,'ko-',lw=1.25,ms=3.5)
    b.grid(axis='y',color='.89')
    b.set(xlim=(79,101),xticks=[80,85,90,95,100],ylim=(-3,141),yticks=[0,30,60,90,120],ylabel='Number of cases',xlabel='Work effective in stages (%)')
    save(f,'intervals',fig)
    # Bounds for simultaneously completing the assessment and meeting both ceilings.
    u=get('joint_feasibility').query("part=='validation' and family=='rising' and conflict").merge(d[['path','context','U_Z']])
    f,ax=plt.subplots(figsize=(7.10,3.67));f.subplots_adjust(left=.118,right=.975,bottom=.32,top=.975)
    z=np.array([u.U_Z.min()-6,u.U_Z.max()+6])
    ax.plot(z,z+160,'k-',lw=1.35,label='Ordinary staffing')
    ax.plot(z,1.25*(z+120),'k--',lw=1.35,label='Additional staff')
    for use in [False,True]:
        v=u.loc[u.any_staff==use]
        ax.scatter(v.U_Z,v.duration,facecolors='.1' if use else 'white',edgecolors='.12' if use else '.50',
           s=13,linewidths=.75,label='Both attainable' if use else 'Both unattainable',zorder=3)
    ax.set(xlim=z,ylim=(min(u.duration.min(),z[0]+160)-5,375),ylabel='Review workload (days)',xlabel='Days to first eligible use if the wait is lifted at opening')
    ax.grid(axis='y',color='.90')
    f.legend(ncol=2,loc='lower center',bbox_to_anchor=(.54,-.01),fontsize=9.4)
    save(f,'feasible',fig)
    v=get('authority').query("sample=='validation' and block==0 and subset=='late' and family=='rising' and rule=='S1'")
    g=get('calendar_check').query("family=='rising'")
    f,axs=plt.subplots(1,2,figsize=(7.1,3.4));f.subplots_adjust(left=.096,right=.985,top=.86,bottom=.29,wspace=.32)
    a,b=axs
    a.set_title('A   Meetings and confirmation',loc='left',fontweight='bold',fontsize=10.1)
    a.plot(g.cycle,g.B_pct,'ko-',lw=1.3,ms=4)
    a.plot(g.cycle,g.S_pct,'ks--',lw=1.15,ms=4,mfc='white')
    a.text(14,65.4,'Board, one report',fontsize=9.1)
    a.text(90,58.5,'Officer, two reports',fontsize=9.1,ha='right')
    a.set(xticks=[7,30,60,90],ylim=(33,70),ylabel='Completed reviews (%)',xlabel='Days between meetings')
    b.set_title('B   Timing of implementation',loc='left',fontweight='bold',fontsize=10.1)
    b.plot(v.floor,v.complete,'ko-',lw=1.3,ms=4,label='Review complete')
    b.plot(v.floor,v.joint,'ks--',lw=1.15,ms=4,mfc='white',label='Both actors accept')
    b.set(xticks=[0,30,60,90,120,150,180],ylim=(15,72),ylabel='Cases (%)',xlabel='Earliest effective day')
    for a in axs:a.grid(axis='y',color='.90')
    b.legend(loc='upper center',bbox_to_anchor=(.5,-.235),fontsize=8.3,ncol=2,columnspacing=.8,handlelength=1.6,handletextpad=.5)
    save(f,'calendar',fig)
    y=get('authority_curve').query("sample=='validation' and family=='rising'")
    z=get('response').query("sample=='validation' and family=='rising' and block==0 and exponent==1 and alpha==.25 and slack==0")
    z=z.pivot(index='chi',columns='rule',values='joint').sort_index()
    f,axs=plt.subplots(2,2,figsize=(7.1,5.56),sharey='row')
    f.subplots_adjust(left=.106,right=.979,wspace=.135,hspace=.68,top=.91,bottom=.206)
    for j,ax in enumerate(axs.ravel()):
        ax.axhline(0,color='.4',lw=.8)
        ax.grid(axis='y',lw=.55,color='.89')
        for k in [1,2]:
            if j<2:
                a=y[(y.gamma==1-j)&(y.block==0)].sort_values('alpha')
                x=a.alpha.to_numpy()
                v=a['gap'+str(k)].to_numpy()
                mark=np.isin(x,[.10,.25])
            else:
                x=z.index.to_numpy()
                v=(z['S'+str(k)]-z[('B' if j==2 else 'F')+str(k)]).to_numpy()
                mark=np.isin(x,[0,.5,1.])
            ax.plot(x,v,ls='-' if k==1 else '--',color='.04' if k==1 else '.32',lw=1.45,
                label='One positive report' if k==1 else 'Two positive reports')
            ax.plot(x[mark],v[mark],'o' if k==1 else 's',ms=4.6,mfc='.12' if k==1 else 'white',mec='.08')
        ax.set(xlim=(-.02,1.025),xticks=[0,.25,.5,.75,1])
        if j<2:ax.set(ylim=(-10,17),yticks=[-10,-5,0,5,10,15])
        else:ax.set(ylim=(-8,8),yticks=[-8,-4,0,4,8])
        ax.set_title(['A   Proportional corrections','B   Final signoff','C   Latest reports at meeting','D   First filing retained'][j],
                     loc='left',fontsize=10.1,fontweight='bold')
        if j%2==0:ax.set_ylabel('Officer less board (pp)',fontsize=9.1)
    f.text(.54,.531,'Services forgone per 100 days of delay',ha='center',fontsize=10)
    f.text(.54,.107,'Share of the final wait delaying services',ha='center',fontsize=10)
    f.legend(*axs[0,0].get_legend_handles_labels(),ncol=2,loc='lower center',bbox_to_anchor=(.54,-.001),fontsize=9.4)
    save(f,'authority',fig)
    r=get('mix_cells').query("sample=='validation'").sort_values('conditional_minus_fixed')
    v=r.conditional_minus_fixed.to_numpy()
    f,ax=plt.subplots(figsize=(7.1,2.97));f.subplots_adjust(left=.114,bottom=.23,right=.98,top=.98)
    xx=np.arange(1,len(v)+1)
    ax.bar(xx,v,width=.87,color=np.where(v>1e-6,'.12','.55'))
    ax.axhline(0,color='k',lw=.8)
    ax.set(xlim=(0,65),xticks=[1,8,16,24,32,40,48,56,64],ylim=(-37,21),xlabel='Settings ordered by change in joint coverage',ylabel='Change (points)')
    ax.text(2,10,'52 decreases, 4 ties, and 8 increases',fontsize=10)
    ax.grid(axis='y',color='.88')
    save(f,'regret',fig)
if __name__=='__main__':
    base=Path(__file__).resolve().parent
    charts(base/'results',base/'figures')
