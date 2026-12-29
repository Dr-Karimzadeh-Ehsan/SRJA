"""Verify final evidence and portable publication assets; no training/comparator runs."""
import json
import re
import subprocess
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET
import numpy as np
import pandas as pd
from project_common import ROOT, RUNS, TABLES, PRIMARY, SUPPLEMENTARY, EXCLUDED, METHODS, read_json, dump, require, sha, completed_runs


def replay(summary,slots=64):
    from reproduce_case import restore,play
    from srja import EnvironmentAdapter
    from uclada.common import EnvConfig
    from uclada.env import CRNEnvironment,TraceEpisode
    folder=RUNS/summary['run_id']; states=read_json(folder/'training_state.json')
    day,seed,n=int(summary['day'][3:]),summary['seed'],summary['agents']
    agents=[]
    for m,state in enumerate(states):
        c=restore(state); c.begin_evaluation(42000,day*10000+seed*100+m+500000)
        agents.append(EnvironmentAdapter(c))
    with np.load(ROOT/'data/processed'/Path(summary['trace_path']).name,allow_pickle=False) as data:
        occupancy=data['occupancy'][42000:42000+slots]
    config=EnvConfig(**{**read_json(ROOT/'config/environment.json'),'agents':n})
    env=CRNEnvironment(TraceEpisode(occupancy,'integrity-replay','threshold_measurement_proxy',{}),
                       config,20261014+day*10000+seed*10+3)
    play(env,agents)
    columns=['slot','agent','action','sensed_busy','attempted','ack','success','reward']
    expected=pd.read_parquet(folder/'events.parquet')
    expected=expected[expected.slot<slots][columns].reset_index(drop=True)
    actual=pd.DataFrame(env.rows)[columns]
    for frame in [expected,actual]:
        for name in columns:
            if frame[name].dtype==object: frame[name]=frame[name].where(frame[name].notna(),None)
    pd.testing.assert_frame_equal(expected,actual,check_dtype=False,check_exact=True)
    return len(actual)


def documents():
    article=ROOT/'manuscript/article.md'; text=article.read_text()
    require('lang: en-US' in text and not re.search('[\u0600-\u06ff]',text),'Article must be English')
    require(len(re.findall(r'!\[',text))==6,'Article must include all six figures')
    with ZipFile(ROOT/'manuscript/article.docx') as archive:
        document=ET.fromstring(archive.read('word/document.xml'))
        math=len(list(document.iter('{http://schemas.openxmlformats.org/officeDocument/2006/math}oMath')))
        require(math>=30,'Word equations missing')
        require(len([n for n in archive.namelist() if n.startswith('word/media/')])>=6,'Word figures missing')
    for suffix in ['pdf','tex','docx','md']:
        require((ROOT/f'manuscript/article.{suffix}').stat().st_size>10000,'Incomplete publication format')
    for figure in read_json(ROOT/'figures/figure_registry.json'):
        for suffix in ['png','pdf','svg']:
            require((ROOT/'figures'/suffix/f'{figure["figure"]}.{suffix}').is_file(),'Missing figure format')
    return {'language':'English','word_math_objects':math,'figures':6,'publication_tables':7}


def main():
    package=read_json(ROOT/'PACKAGE.json'); complete=package['kind']=='complete'
    verified=0
    for entry in read_json(ROOT/'provenance/preserved_results.json')['files']:
        path=ROOT/entry['path']
        if not complete and entry['path'].startswith('results/runs/'): continue
        require(path.is_file() and sha(path)==entry['sha256'],'Changed original final result: '+entry['path'])
        verified+=1
    manifest_count=0
    if (ROOT/'MANIFEST.json').exists():
        for name,value in read_json(ROOT/'MANIFEST.json').items():
            require((ROOT/name).is_file() and sha(ROOT/name)==value,'Changed package file: '+name)
            manifest_count+=1
    receipt=read_json(ROOT/'provenance/controller_export.json')
    require(sha(ROOT/'src/srja.py')==receipt['exported_sha256'],'Independent final controller changed')
    study=read_json(ROOT/'provenance/study_record.json')
    for name,value in study['shared_environment_sources'].items():
        require(sha(ROOT/'infrastructure/uclada'/name)==value,'Common environment changed')
    old=pd.read_csv(TABLES/'comparator_runs.csv'); registry=pd.read_csv(TABLES/'comparator_registry.csv')
    require(len(old)==1071 and len(old.run_id.unique())==1071,'Comparator record count differs')
    require(set(old[old.roles.str.contains('primary')]['method'])==PRIMARY,'Wrong primary reference set')
    require(set(old[old.roles.str.contains('supplementary')]['method'])==SUPPLEMENTARY,'Wrong supplementary reference set')
    require(not(set(old['method'])&EXCLUDED),'Excluded proposal in numerical evidence')
    require(len(old[old.roles.str.contains('primary')])==238,'Wrong primary archived case count')
    require(len(old[old.roles.str.contains('supplementary')])==935,'Wrong supplementary archived case count')
    final=pd.read_csv(TABLES/'final_runs.csv')
    require(len(final)==204 and set(final['method'])==METHODS,'Final family differs')
    days=set(pd.read_csv(TABLES/'rf_metadata.csv').day)
    matrix={(method,day,load,seed) for method in METHODS for day in days for load in [3,10]
            for seed in (range(5) if method=='srja' and load==3 else [0])}
    observed=set(zip(final['method'],final.day,final.agents,final.seed))
    require(len(days)==17 and observed==matrix,'Final case matrix differs')
    replay_rows=0; curve_checks=0; traces=0
    if complete:
        summaries=completed_runs(); identifiers=read_json(ROOT/'results/study_complete.json')['run_ids']
        require(set(p.name for p in RUNS.iterdir() if p.is_dir())==set(identifiers),'Non-final run directory remains')
        streams={(r.recording,int(r.agents),int(r.seed)):r for r in registry.itertuples()}
        for result in summaries:
            folder=RUNS/result['run_id']; require(result['status']=='COMPLETE','Incomplete final case')
            require(result['study_lock_sha256']==study['original_study_lock_sha256'],'Study receipt mismatch')
            for name,value in result['artifact_sha256'].items():
                require(sha(folder/name)==value,'Changed final case artifact')
            metrics=result['metrics']
            require(abs(metrics['normalized_goodput']-metrics['n_success']/(result['agents']*4000))<1e-14,'Service arithmetic differs')
            before=read_json(folder/'training_state.json'); after=read_json(folder/'final_state.json')
            count=sum(s['actual_ack_observations'] for s in after)-sum(s['actual_ack_observations'] for s in before)
            require(count==metrics['n_attempted'],'Genuine ACK count differs from attempts')
            reference=streams[(result['day'],result['agents'],result['seed'])]
            for field in ['trace_sha256','sensing_stream_sha256','arrival_stream_sha256']:
                require(result[field]==getattr(reference,field),'Environment stream mismatch')
        for record in read_json(ROOT/'data/cohort.json')['records']:
            path=ROOT/'data/processed'/Path(record['trace_path']).name
            require(sha(path)==record['trace_file_sha256'],'Processed trace changed')
            require(sha(path.with_suffix('.metadata.json'))==record['trace_metadata_sha256'],'Trace metadata changed')
            traces+=1
        curve=pd.read_csv(ROOT/'figures/source_data/F06_actual_replay.csv')
        for load in [3,10]:
            case=next(s for s in summaries if s['method']=='srja' and s['day']=='Day1' and s['agents']==load and s['seed']==0)
            replay_rows+=replay(case)
            for method in METHODS:
                case=next(s for s in summaries if s['method']==method and s['day']=='Day1' and s['agents']==load and s['seed']==0)
                events=pd.read_parquet(RUNS/case['run_id']/'events.parquet')
                true=events.groupby('slot').success.sum().sort_index().cumsum().to_numpy()/((np.arange(4000)+1)*load)
                saved=curve[(curve.method==method)&(curve.agents==load)].sort_values('slot').cumulative_service.to_numpy()
                np.testing.assert_allclose(saved,true,rtol=0,atol=1e-15); curve_checks+=1
    info=documents()
    report={'status':'PASS','package_kind':package['kind'],'original_final_files_verified':verified,
            'manifest_files_verified':manifest_count,'final_cases':204,'archived_comparator_records':1071,
            'processed_inputs_checked':traces,'exact_integrity_replay_event_rows':replay_rows,
            'actual_figure_curves_checked':curve_checks,'new_performance_trials':0,'comparator_trials':0,
            'raw_evidence_scope':'All final runs and processed inputs' if complete else 'Cached final tables and plot inputs; full event/input replay requires complete package',
            **info}
    dump(ROOT/'provenance/verification.json',report); print(json.dumps(report))


if __name__=='__main__': main()
