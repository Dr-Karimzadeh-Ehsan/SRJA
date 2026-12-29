"""Optional fresh reproduction of a final SRJA-family case. Never runs a comparator."""
import argparse
import json
import numpy as np
from project_common import ROOT, RUNS, completed_runs, read_json, dump, require


def restore(state):
    from srja import SRJA,Config
    c=SRJA(state['channels'],Config(**state['config']),0,
           backoff_decay=state['backoff_decay'],busy_threshold=state['busy_threshold'],
           failure_threshold=state['failure_threshold'],lease=state['lease_enabled'],
           gradient=state['gradient_enabled'])
    for field in ['weights','successes','failures']:
        setattr(c,field,np.array(state[field],dtype=float))
    c.last_clock=state['last_clock']; c.ack_observations=state['actual_ack_observations']
    for field in ['lease_channel','backoff_level','backoff_clock','lease_failures','lease_acquisitions','lease_releases']:
        setattr(c,field,state[field])
    c.busy_runs=np.array(state['busy_runs'],dtype=int)
    c.last_busy_clock=np.array(state['last_busy_clock'],dtype=int)
    c.rng.bit_generator.state=state['rng_state']
    return c


def play(env,agents):
    for slot in range(env.slots):
        actions=[a.act(env.observation(m)) for m,a in enumerate(agents)]
        step=env.step(actions,[a.transmit_intent for a in agents])
        for a,feedback in zip(agents,step.agent_visible): a.update(feedback)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--day',default='Day1')
    parser.add_argument('--users',type=int,choices=[3,10],default=3)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--method',choices=['srja','srja_zero_model','srja_alternative_update','srja_no_lease'],default='srja')
    parser.add_argument('--run',action='store_true',help='Actually train/evaluate this optional fresh case')
    args=parser.parse_args()
    if not args.run:
        print('No experiment started. Add --run to reproduce a final-method case. Canonical results are never overwritten.')
        return
    require(RUNS.is_dir(),'Fresh reproduction requires the complete GitHub package.')
    from srja import SRJA,Config,EnvironmentAdapter
    from uclada.common import EnvConfig
    from uclada.env import CRNEnvironment,TraceEpisode
    case=next((s for s in completed_runs() if (s['method'],s['day'],s['agents'],s['seed'])==
               (args.method,args.day,args.users,args.seed)),None)
    require(case is not None,'Case is outside the completed final matrix')
    states=read_json(RUNS/case['run_id']/'training_state.json')
    settings=EnvConfig(**{**read_json(ROOT/'config/environment.json'),'agents':args.users})
    trace_path=ROOT/'data/processed'/__import__('pathlib').Path(case['trace_path']).name
    with np.load(trace_path,allow_pickle=False) as data:
        train=data['occupancy'][:4000]; evaluation=data['occupancy'][42000:46000]
    day=int(args.day[3:]); agents=[]
    for m,state in enumerate(states):
        c=SRJA(9,Config(**state['config']),day*10000+args.seed*100+m,
               backoff_decay=state['backoff_decay'],busy_threshold=state['busy_threshold'],
               failure_threshold=state['failure_threshold'],lease=state['lease_enabled'],gradient=state['gradient_enabled'])
        agents.append(EnvironmentAdapter(c))
    env=CRNEnvironment(TraceEpisode(train,'final-method-training','threshold_measurement_proxy',{}),
                       settings,20261014+day*10000+args.seed*10+1)
    play(env,agents)
    for m,a in enumerate(agents): a.controller.begin_evaluation(42000,day*10000+args.seed*100+m+500000)
    env=CRNEnvironment(TraceEpisode(evaluation,'final-method-reproduction','threshold_measurement_proxy',{}),
                       settings,20261014+day*10000+args.seed*10+3)
    play(env,agents); metrics=env.metrics()
    fields=['n_success','n_attempted','n_pu_overlap','n_su_contention','n_sensing_defer','n_access_defer','n_abstain','n_switched']
    require(all(metrics[k]==case['metrics'][k] for k in fields),'Fresh reproduction differs from canonical counts')
    output=ROOT/'reproductions'/case['run_id']; output.mkdir(parents=True,exist_ok=True)
    dump(output/'summary.json',{'case':case['run_id'],'status':'EXACT_MATCH','metrics':metrics,
                               'canonical_results_overwritten':False,'comparator_trials':0})
    __import__('pandas').DataFrame(env.rows).to_parquet(output/'events.parquet',index=False)
    print(json.dumps({'status':'EXACT_MATCH','case':case['run_id'],'output':str(output.relative_to(ROOT))}))


if __name__=='__main__': main()
