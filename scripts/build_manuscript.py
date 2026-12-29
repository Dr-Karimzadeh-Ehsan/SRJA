"""Build the English article and editable final tables without running experiments."""
import json
from pathlib import Path
import shutil
import subprocess
import pandas as pd
from project_common import ROOT, TABLES, dump, require

MANUSCRIPT=ROOT/'manuscript'
EXPORT=MANUSCRIPT/'tables'


def md_table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',
                      *['| '+' | '.join(map(str,row))+' |' for row in rows]])


def latex_escape(value):
    text=str(value)
    for a,b in [('&',r'\&'),('%',r'\%'),('_',r'\_'),('#',r'\#')]: text=text.replace(a,b)
    return text


def table(name,caption,headers,rows):
    frame=pd.DataFrame(rows,columns=headers)
    frame.to_csv(EXPORT/f'{name}.csv',index=False)
    markdown=md_table(headers,rows)+'\n\n'+caption+'\n'
    (EXPORT/f'{name}.md').write_text(markdown)
    latex='\\begin{table}[htbp]\n\\centering\\small\n\\caption{'+latex_escape(caption)+'}\n'
    latex+='\\begin{tabular}{'+'l'*len(headers)+'}\n\\toprule\n'
    latex+=' & '.join(map(latex_escape,headers))+r' \\'+'\n\\midrule\n'
    latex+='\n'.join(' & '.join(map(latex_escape,row))+r' \\' for row in rows)
    latex+='\n\\bottomrule\n\\end{tabular}\n\\end{table}\n'
    (EXPORT/f'{name}.tex').write_text(latex)
    return markdown


def ci(low,high,scale=1,digits=4): return f'[{low*scale:.{digits}f}, {high*scale:.{digits}f}]'
def effect(row): return ci(row.simultaneous_low,row.simultaneous_high,100,3)


def main():
    for command in ['pandoc','xelatex']:
        require(shutil.which(command),f'{command} is required to build all publication formats')
    require((ROOT/'figures/png/F06_actual_replay.png').exists(),'Run python project.py figures first')
    EXPORT.mkdir(exist_ok=True)
    main=pd.read_csv(TABLES/'main_comparison.csv')
    pairs=pd.read_csv(TABLES/'paired_comparisons.csv')
    controls=pd.read_csv(TABLES/'ablation_comparisons.csv')
    supplementary=pd.read_csv(TABLES/'light_load_five_seeds.csv')
    per_load=pd.read_csv(TABLES/'per_load_comparisons.csv')
    trade=pd.read_csv(TABLES/'tradeoffs.csv')
    own=main[main.method=='srja'].iloc[0]; best=main[main.method!='srja'].iloc[0]
    relative=(own.balanced_g/best.balanced_g-1)*100
    t_main=table('T01_main_service','Table 1. Primary normalized service, seed zero. Means average 17 recordings; balanced service averages the two loads within each recording. Mean intervals are unadjusted recording-bootstrap 95% intervals. All reference rows are reused archived results.',
       ['Method','3 users','10 users','Balanced','95% CI'],
       [[r.label,f'{r.M3_g:.6f}',f'{r.M10_g:.6f}',f'{r.balanced_g:.6f}',ci(r.ci95_low,r.ci95_high)] for r in main.itertuples()])
    t_pairs=table('T02_primary_contrasts','Table 2. SRJA minus each primary reference in balanced service. Differences and simultaneous intervals are percentage points; intervals use the family of seven. Tests use exact paired sign randomization and Holm adjustment.',
       ['Reference','Difference','Simultaneous CI','Holm p','Wins/losses'],
       [[r.label,f'{r.mean*100:+.3f}',effect(r),f'{r.p_holm:.6g}',f'{r.positive_recordings}/{r.negative_recordings}'] for r in pairs.itertuples()])
    control_labels={'srja_zero_model':'Zero model','srja_alternative_update':'Gradient search','srja_no_lease':'No lease/backoff'}
    t_controls=table('T03_ablation_contrasts','Table 3. Full SRJA minus final mechanism controls. Percentage-point differences and family-of-three simultaneous intervals use paired recordings; p values are Holm adjusted.',
       ['Control','Difference','Simultaneous CI','Holm p'],
       [[control_labels[r.control],f'{r.mean*100:+.3f}',effect(r),f'{r.p_holm:.6g}'] for r in controls.itertuples()])
    t_supp=table('T04_light_load_seeds','Table 4. Light-load supplement: five seeds averaged within each of 17 recordings. All eleven reference methods are archived; ALOHA-Q is absent from this supplementary set.',
       ['Method','Mean service','95% CI'],
       [[r.label,f'{r.mean_g:.6f}',ci(r.ci95_low,r.ci95_high)] for r in supplementary.itertuples()])
    t_trade=table('T05_high_load_tradeoffs','Table 5. High-load tradeoffs, recording-averaged seed-zero values. Overlap and contention are per actual attempt and need not be disjoint; switch rate is per user-slot. These are side metrics without a separate multiplicity-adjusted superiority claim.',
       ['Method','Fairness','RF overlap','SU contention','Switch rate'],
       [[r.label,f'{r.jain_fairness:.4f}',f'{r.pu_overlap_per_attempt:.4f}',f'{r.su_contention_per_attempt:.4f}',f'{r.switch_rate:.4f}'] for r in trade[trade.agents==10].itertuples()])
    labels=dict(zip(main.method,main.label))
    t_load=table('T06_per_load_contrasts','Table 6. Load-specific SRJA differences, percentage points, with simultaneous intervals and Holm adjustment across all fourteen comparisons. A positive point estimate need not be statistically resolved.',
       ['Users','Reference','Difference','Simultaneous CI','Holm p'],
       [[r.agents,labels[r.comparator],f'{r.mean*100:+.3f}',effect(r),f'{r.p_holm:.6g}'] for r in per_load.itertuples()])
    meta=pd.read_csv(TABLES/'rf_metadata.csv').sort_values('recording_date')
    t_rf=table('T07_recording_cohort','Table 7. Final recording cohort and retained processing provenance. Thresholds use relative processing units, not calibrated dBm. Trace hashes are in the accompanying machine-readable metadata.',
       ['Recording','Date','Source record','Threshold (relative dB)'],
       [[r.day,r.recording_date,r.source_record,f'{r.threshold_relative_db:.3f}'] for r in meta.itertuples()])
    abstract=f'''# Abstract {{.unnumbered}}

Decentralized spectrum access combines noisy resource sensing, censored packet feedback, and simultaneous contention. We propose a sensing–residual joint automaton (SRJA) that samples idle, send-if-idle, and sense-only primitives from one distribution. A predictable ACK-based model enters an explicit two-propensity residual loss estimate; genuine packet outcomes correct its residual. Exponential search is combined with private success-triggered leases and a backoff map that moves send mass into sensing on the same resource. We establish conditional unbiasedness and an exact model-dependent variance identity, without asserting a general convergence guarantee for the lease controller. In a completed benchmark of 17 measured-RF recordings, nine derived resources, and two simulated user loads, 204 final method-family cases are compared with preserved reference results. SRJA achieves normalized service {own.M3_g:.6f} at three users, {own.M10_g:.6f} at ten users, and balanced service {own.balanced_g:.6f}, a {relative:.2f}% relative gain over the best balanced archived reference. All seven balanced paired comparisons have positive simultaneous intervals under the stated analysis; the separate high-load DQN contrast remains unresolved after adjustment. The model-term ablation also remains unresolved. The study uses previously inspected data and simulated secondary-user interactions against an RF-activity proxy, so the evidence supports the recorded benchmark rather than universal or over-the-air superiority.

**Keywords:** learning automata; decentralized spectrum access; partial feedback; residual estimation; private leases; sensing-preserving backoff.
'''
    results='''# Results

## Primary service endpoint

Table 1 and Figure 3 report every primary method. SRJA has the highest mean at both loads and in the balanced endpoint. Its balanced mean is 0.863282 with 95% recording-bootstrap interval [0.848967, 0.877271]. The strongest balanced reference is adapted ALOHA-Q at 0.821364, giving a 0.041918 absolute gain, or 5.10% relative improvement. The strongest reference differs by load: LRI at three users (0.928990), and DQN at ten users (0.756544).

'''+t_main+'''
![Final means for all primary methods at both loads. SRJA was run for the current method; all reference rows are reused archive measurements.](../figures/png/F03_main_service.png){width=95%}

Table 2 reports paired recording differences. All seven balanced simultaneous intervals are positive, and all Holm-adjusted tests are below 0.05. Against DQN, the balanced gain is 4.590 percentage points with simultaneous interval [1.360, 8.787] and adjusted p=0.000580. This comparison wins 13 recordings and loses four. Figure 5 retains every recording-level contrast, including reversals.

'''+t_pairs+'''
The separate high-load SRJA–DQN difference is 2.682 percentage points. Its family-of-fourteen simultaneous interval is [-0.518, 7.884], with Holm-adjusted p=0.079132. Thus the highest high-load mean does not establish an adjusted high-load DQN superiority claim. The complete load-specific contrasts appear in Table 6.

## Final mechanism controls

Removing leases and backoff reduces balanced service by 6.262 percentage points, while replacing exponential search with the gradient control reduces it by 1.944 points. Their simultaneous intervals exclude zero. The zero-model difference is only 0.044 points with interval [-0.452, 0.430] and adjusted p=0.848419. The estimator's model term is therefore not an empirically established source of the service gain in this study, despite its conditional analytical properties.

'''+t_controls+'''
![Paired effects of the final mechanism controls. Intervals account for the three-control family; the zero-model interval crosses zero.](../figures/png/F04_ablation_effects.png){width=90%}

![All balanced recording differences against the primary references. Calendar order follows actual dates. Values are percentage points, and negative cells show recording-specific reversals.](../figures/png/F05_recording_effects.png){width=95%}

## Seed sensitivity and side metrics

In the five-seed light-load supplement, SRJA averages 0.942665 with recording-bootstrap interval [0.939235, 0.945670], ranking first among twelve methods. Seed repetitions do not increase the number of independent recordings; Table 4 averages them within each recording.

'''+t_supp+'\n'+t_trade+'''
At high load, SRJA's mean Jain fairness is 0.8960, below SW-UCB's 0.9983 and adapted ALOHA-Q's 0.9700, while above DQN's 0.8443. Its contention-per-attempt rate is 0.00647 versus DQN's 0.02995. These side metrics qualify the service result: the proposed controller is not the best method on every objective. Figure 6 shows actual cumulative service from Day1 after training. It is a selected two-second final replay, not evidence of asymptotic convergence or a seed-averaged learning curve.

![Actual final replay trajectories for Day1, seed zero, after training. All four curves come from retained event logs.](../figures/png/F06_actual_replay.png){width=95%}
'''
    (MANUSCRIPT/'sections/07_results.md').write_text(results)
    parts=[(MANUSCRIPT/'sections'/f).read_text() for f in sorted(p.name for p in (MANUSCRIPT/'sections').glob('*.md'))]
    appendix='\n# Supplementary tables\n\n'+t_load+'\n'+t_rf
    availability='''\n# Data and code availability {.unnumbered}

The accompanying final-code package contains the independent SRJA module, common environment, 17 processed activity traces with provenance, all 204 final run records, all 1,071 distinct archived comparator records as numeric summaries and hashes, statistical scripts, and figure/manuscript sources. Original raw-IQ files remain identified by the supplied manifests. The writing package includes all final tables, figure source data, publication formats, and the code needed to rebuild them. No public repository URL or licensing permission is asserted here; these must be supplied by the authors before external release.

# References {.unnumbered}
'''
    header='''---
title: "Sensing–Residual Joint Automata with Private Leases for Decentralized Spectrum Access"
lang: en-US
documentclass: article
fontsize: 10pt
geometry: margin=0.85in
colorlinks: true
link-citations: true
mainfont: TeX Gyre Termes
sansfont: TeX Gyre Heros
monofont: DejaVu Sans Mono
---

'''
    (MANUSCRIPT/'article.md').write_text(header+abstract+'\n'+'\n'.join(parts)+appendix+availability)
    base=['pandoc','article.md','--standalone','--number-sections','--citeproc',
          '--bibliography=references.bib','--resource-path=.:..','--wrap=none']
    for suffix in ['tex','docx','pdf']:
        args=base+['-o',f'article.{suffix}']
        if suffix=='pdf': args+=['--pdf-engine=xelatex']
        result=subprocess.run(args,cwd=MANUSCRIPT,text=True,capture_output=True)
        require(result.returncode==0,result.stderr)
        require('citation' not in result.stderr.lower(),result.stderr)
        if result.stderr: print(result.stderr.strip())
    dump(MANUSCRIPT/'build_record.json',{'status':'PASS','language':'en-US',
          'formats':['Markdown','LaTeX','Word','PDF'],'publication_tables':7,
          'figures':6,'numeric_source':'results/tables/*.csv','rf_trials_executed':0,
          'author_details_and_target_journal':'To be supplied by the authors before submission'})
    print(json.dumps({'status':'PASS','language':'English','publication_tables':7,'figures':6,'rf_trials_executed':0}))


if __name__=='__main__': main()
