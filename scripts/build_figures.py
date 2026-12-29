"""Generate English publication figures from retained final numeric sources only."""
import json
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from project_common import ROOT, TABLES, dump

OUT = ROOT / 'figures'
SOURCE = OUT / 'source_data'
LABELS = {'srja':'SRJA', 'srja_zero_model':'Zero model',
          'srja_alternative_update':'Gradient search', 'srja_no_lease':'No lease/backoff'}
RECEIPT = []


def save(fig, name, description, source):
    for suffix in ['png', 'pdf', 'svg']:
        folder = OUT / suffix
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / f'{name}.{suffix}', dpi=600, bbox_inches='tight',
                    metadata={'Creator':'SRJA final figure pipeline'} if suffix == 'pdf' else None)
    plt.close(fig)
    RECEIPT.append(dict(figure=name, description=description, source=source,
                        formats=['600-dpi PNG', 'vector PDF', 'editable vector SVG']))


def main():
    SOURCE.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
                         'axes.spines.top':False, 'axes.spines.right':False,
                         'svg.fonttype':'none', 'pdf.fonttype':42})
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set(xlim=(0,11), ylim=(0,4.6)); ax.axis('off')
    items = [(0.25,3.05,'Local history\nand genuine ACK memory'),
             (3.8,3.05,'Save model and propensities\nBEFORE current feedback'),
             (7.35,3.05,'Sample one joint primitive\nidle / send / sense only'),
             (7.35,.4,'Simultaneous environment\nsense; ACK only if attempted'),
             (3.8,.4,'Sensing term / q\n+ ACK residual / u'),
             (.25,.4,'Exponential search / private lease\nthen genuine ACK memory')]
    for i,(x,y,label) in enumerate(items):
        ax.add_patch(FancyBboxPatch((x,y),3.0,1.05,boxstyle='round,pad=0.1',
                                  facecolor='#d9eee5' if i==4 else '#edf4f7',
                                  edgecolor='#315367',linewidth=1.25))
        ax.text(x+1.5,y+.525,label,ha='center',va='center',fontsize=8.5)
    for i,j in [(0,1),(1,2),(2,3),(3,4),(4,5),(5,0)]:
        x,y,_=items[i]; a,b,_=items[j]
        start=(x+(3 if a>x else 0),y+.525) if b==y else (x+1.5,y+(1.05 if b>y else 0))
        end=(a+(0 if a>x else 3),b+.525) if b==y else (a+1.5,b+(0 if b>y else 1.05))
        ax.annotate('',xy=end,xytext=start,arrowprops={'arrowstyle':'->','color':'#315367','lw':1.5})
    save(fig,'F01_architecture','Complete local feedback cycle; conceptual diagram.', 'src/srja.py')
    data=pd.read_csv(SOURCE/'F02_analytical_variance.csv')
    fig,ax=plt.subplots(figsize=(7.8,3.5))
    ax.plot(data.model_m,data.variance_difference,color='#216b66',lw=2)
    ax.axhline(0,color='#666666',lw=1)
    ax.axvline(-.6,color='#b27536',ls='--',label='Optimal conditional model')
    ax.fill_between(data.model_m,data.variance_difference,0,where=data.variance_difference<0,color='#9bd3bd',alpha=.5)
    ax.set(xlabel='Predictable model cost m',ylabel='Variance(m) − Variance(0)',
           title='Analytical illustration; no RF measurements')
    ax.legend(frameon=False)
    save(fig,'F02_analytical_variance','Exact variance identity at declared illustrative parameters.', 'figures/source_data/F02_analytical_variance.csv')
    for old,new in [('main_comparison.csv','F03_main_service.csv'),
                    ('ablation_comparisons.csv','F04_ablation_effects.csv'),
                    ('recording_effects.csv','F05_recording_effects.csv')]:
        shutil.copyfile(TABLES/old,SOURCE/new)
    data=pd.read_csv(SOURCE/'F03_main_service.csv')
    fig,ax=plt.subplots(figsize=(9.4,4.9)); y=np.arange(len(data))
    ax.barh(y-.18,data.M3_g,.34,color='#4b8aa1',label='3 users')
    ax.barh(y+.18,data.M10_g,.34,color='#d69656',label='10 users')
    labels=[r.label+(' [new]' if r.method=='srja' else ' [archive]') for r in data.itertuples()]
    ax.set(yticks=y,yticklabels=labels,xlim=(0,1),xlabel='Normalized packet service')
    ax.invert_yaxis(); ax.grid(axis='x',alpha=.15); ax.legend(frameon=False,loc='lower right')
    save(fig,'F03_main_service','Final per-load means; reference results are archived.', 'figures/source_data/F03_main_service.csv')
    data=pd.read_csv(SOURCE/'F04_ablation_effects.csv'); y=np.arange(len(data))
    fig,ax=plt.subplots(figsize=(8,3.4))
    ax.errorbar(data['mean']*100,y,xerr=np.array([(data['mean']-data.simultaneous_low)*100,
                (data.simultaneous_high-data['mean'])*100]),fmt='o',color='#216b66',capsize=5)
    ax.axvline(0,color='#555555',ls='--',lw=1)
    ax.set(yticks=y,yticklabels=[LABELS[c] for c in data.control],
           xlabel='Full SRJA minus control (percentage points)',
           title='Balanced service; simultaneous family-of-three intervals')
    ax.invert_yaxis(); ax.grid(axis='x',alpha=.15)
    save(fig,'F04_ablation_effects','Paired ablation effects with Bonferroni percentile intervals.', 'figures/source_data/F04_ablation_effects.csv')
    data=pd.read_csv(SOURCE/'F05_recording_effects.csv')
    dates=pd.read_csv(TABLES/'rf_metadata.csv').sort_values('recording_date')
    methods=pd.read_csv(TABLES/'paired_comparisons.csv')
    matrix=data.pivot(index='day',columns='comparator',values='difference').reindex(index=dates.day,columns=methods.comparator)*100
    extent=max(1,float(np.abs(matrix.to_numpy()).max()))
    fig,ax=plt.subplots(figsize=(10,7.6))
    im=ax.imshow(matrix,cmap='RdBu',vmin=-extent,vmax=extent,aspect='auto')
    ax.set(xticks=np.arange(len(methods)),xticklabels=methods.label,
           yticks=np.arange(17),yticklabels=[f'{r.day} · {r.recording_date}' for r in dates.itertuples()],
           title='Recording-level balanced service: SRJA minus reference')
    plt.setp(ax.get_xticklabels(),rotation=30,ha='right',fontsize=8)
    for row in range(17):
        for col in range(len(methods)):
            v=matrix.iloc[row,col]
            ax.text(col,row,f'{v:+.1f}',ha='center',va='center',fontsize=7.5,color='white' if abs(v)>extent*.55 else '#182b36')
    fig.colorbar(im,ax=ax,label='Percentage points',shrink=.8)
    save(fig,'F05_recording_effects','All recording-level primary contrasts in true calendar order.', 'figures/source_data/F05_recording_effects.csv')
    data=pd.read_csv(SOURCE/'F06_actual_replay.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),sharey=True)
    for ax,load in zip(axes,[3,10]):
        for method,label in LABELS.items():
            values=data[(data.method==method)&(data.agents==load)].sort_values('slot')
            ax.plot((values.slot+1)*.0005,values.cumulative_service,label=label,lw=1.3)
        ax.set(title=f'Day1, {load} users, seed 0',xlabel='Evaluation replay time (s)',ylim=(0,1))
        ax.grid(alpha=.15)
    axes[0].set_ylabel('Cumulative normalized service'); axes[1].legend(frameon=False,fontsize=8)
    save(fig,'F06_actual_replay','Actual two-second final replay after training, not a convergence experiment.', 'figures/source_data/F06_actual_replay.csv')
    dump(OUT/'figure_registry.json',RECEIPT)
    print(json.dumps({'status':'PASS','figures':len(RECEIPT),'rf_trials_executed':0}))


if __name__=='__main__': main()
