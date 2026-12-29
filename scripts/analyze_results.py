"""Recompute final scientific tables from preserved results; no RF trials run.

Canonical recorded tables are immutable. The default command checks all values;
--output-dir writes regenerated copies to a separate location.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from project_common import ROOT, TABLES, PRIMARY, dump, read_json, require, sha

GENERATED = {}
GENERATED_FINDINGS = {}


def save_frame(name, frame):
    GENERATED[name] = frame.copy()


def write_csv(name, content):
    save_frame(name, pd.DataFrame(content))


def interval(v, family=1):
    v = np.asarray(v, dtype=float)
    require(v.shape == (17,) and np.isfinite(v).all(), 'Exactly 17 finite recording values required')
    rng = np.random.default_rng(20261226)
    boot = v[rng.integers(17, size=(20000, 17))].mean(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    flo, fhi = np.quantile(boot, [0.025 / family, 1 - 0.025 / family])
    return dict(mean=float(v.mean()), ci95_low=float(low), ci95_high=float(high),
                simultaneous_low=float(flo), simultaneous_high=float(fhi))


def paired(v, family):
    out = interval(v, family)
    signs = 2 * ((np.arange(2**17, dtype=np.uint32)[:, None] >> np.arange(17)) & 1).astype(float) - 1
    out['p_exact_sign'] = float(np.mean(np.abs(signs @ v / 17) >= abs(np.mean(v)) - 1e-14))
    rng = np.random.default_rng(20261226)
    starts = rng.integers(17, size=(20000, 6))
    indices = ((starts[:, :, None] + np.arange(3)) % 17).reshape(20000, -1)[:, :17]
    low, high = np.quantile(np.asarray(v)[indices].mean(axis=1), [.025, .975])
    out.update(calendar_block_low=float(low), calendar_block_high=float(high),
               positive_recordings=int(np.sum(v > 0)), negative_recordings=int(np.sum(v < 0)),
               family_size=family)
    return out


def holm(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i]['p_exact_sign'])
    maximum = 0.0
    for rank, i in enumerate(order):
        maximum = max(maximum, (len(rows) - rank) * rows[i]['p_exact_sign'])
        rows[i]['p_holm'] = min(1.0, maximum)
    return rows


def main():
    sealed = read_json(ROOT / 'provenance/study_record.json')
    completed = json.loads((ROOT / 'results/study_complete.json').read_text())
    require(completed['completed_new_trials'] == 204, 'New study is incomplete')
    archived = pd.read_csv(TABLES / 'comparator_runs.csv')
    registry = pd.read_csv(TABLES / 'comparator_registry.csv')
    row_by_key = {(r.method, r.recording, int(r.agents), int(r.seed)): r
                  for r in registry.itertuples()}
    frame, evidence = [], []
    have_raw = (ROOT / 'results/runs').is_dir()
    for run_id in (completed['run_ids'] if have_raw else []):
        folder = ROOT / 'results/runs' / run_id
        summary_path = folder / 'summary.json'
        result = json.loads(summary_path.read_text())
        require(result['study_lock_sha256'] == sealed['original_study_lock_sha256'], 'New trial lock mismatch')
        metrics = result['metrics']
        m, day, seed = result['agents'], result['day'], result['seed']
        # Common environmental random numbers do not depend on the policy.
        comparable = [r for key, r in row_by_key.items()
                      if key[1:] == (day, m, seed)]
        require(bool(comparable), 'No matching archived environmental stream')
        for r in comparable:
            for field in ['trace_sha256', 'sensing_stream_sha256', 'arrival_stream_sha256']:
                require(result[field] == getattr(r, field), f'Environmental stream mismatch: {day}/{field}')
        training_state = json.loads((folder / 'training_state.json').read_text())
        final_state = json.loads((folder / 'final_state.json').read_text())
        actual = sum(s['actual_ack_observations'] for s in final_state)
        actual -= sum(s['actual_ack_observations'] for s in training_state)
        require(actual == metrics['n_attempted'], 'ACK count differs from actual attempts')
        require(metrics['n_success'] + metrics['n_attempted'] - metrics['n_success']
                + metrics['n_sensing_defer'] + metrics['n_access_defer'] + metrics['n_abstain'] == 4000*m,
                'Decision budget mismatch')
        role = ('primary;supplementary' if seed == 0 and m == 3 else 'primary'
                if m == 10 else 'supplementary') if result['method'] == 'srja' else 'mechanism'
        frame.append({**metrics, 'run_id': run_id, 'method': result['method'], 'day': day,
                      'agents': m, 'seed': seed, 'roles': role, 'result_origin': 'current_method_recorded_trials',
                      'training_agent_seconds': result['training_agent_seconds'],
                      'evaluation_agent_seconds': result['evaluation_agent_seconds']})
        evidence.append(dict(run_id=run_id, summary_sha256=sha(summary_path),
                             **result['artifact_sha256']))
    new = pd.DataFrame(frame) if have_raw else pd.read_csv(TABLES / 'final_runs.csv')
    if have_raw:
        save_frame('final_runs.csv', new)
        save_frame('run_registry.csv', pd.DataFrame(evidence))
    # Calendar ordering uses recorded dates, not the lexicographic Day labels.
    metadata = pd.read_csv(TABLES / 'rf_metadata.csv')
    date_field = 'recording_date' if 'recording_date' in metadata else 'date'
    day_field = 'recording' if 'recording' in metadata else 'day'
    order = metadata.sort_values(date_field)[day_field].tolist()
    require(set(order) == set(new.day), 'RF calendar coverage mismatch')
    main = new[(new['method'] == 'srja') & (new.seed == 0)]
    base = archived[archived.roles.str.contains('primary')]
    main_table, tradeoffs = [], []
    common = pd.concat([base, main], ignore_index=True)
    labels = dict(zip(archived['method'], archived.label))
    labels['srja'] = 'SRJA'
    metrics_to_report = ['normalized_goodput', 'jain_fairness', 'pu_overlap_per_attempt',
                         'su_contention_per_attempt', 'switch_rate', 'transmission_duty']
    for method, group in common.groupby('method'):
        values = group.groupby('day').normalized_goodput.mean().reindex(order).to_numpy()
        stats = interval(values)
        main_table.append(dict(method=method, label=labels[method],
                               M3_g=float(group[group.agents == 3].normalized_goodput.mean()),
                               M10_g=float(group[group.agents == 10].normalized_goodput.mean()),
                               balanced_g=stats['mean'], ci95_low=stats['ci95_low'], ci95_high=stats['ci95_high'],
                               result_origin='current_method_recorded_trials' if method == 'srja' else 'reused_archived_comparator'))
        for m in [3, 10]:
            g = group[group.agents == m]
            tradeoffs.append(dict(method=method, label=labels[method], agents=m,
                                  **{field: float(g[field].mean()) for field in metrics_to_report}))
    main_table.sort(key=lambda r: r['balanced_g'], reverse=True)
    write_csv('main_comparison.csv', main_table)
    write_csv('tradeoffs.csv', tradeoffs)
    full = main.groupby('day').normalized_goodput.mean().reindex(order).to_numpy()
    comparisons = []
    effects = []
    for method in sorted(PRIMARY):
        g = base[base['method'] == method].groupby('day').normalized_goodput.mean().reindex(order).to_numpy()
        delta = full - g
        comparisons.append(dict(comparator=method, label=labels[method], **paired(delta, 7)))
        effects.extend(dict(day=day, comparator=method, difference=float(value)) for day, value in zip(order, delta))
    write_csv('paired_comparisons.csv', holm(comparisons))
    write_csv('recording_effects.csv', effects)
    controls = []
    for method in ['srja_zero_model', 'srja_alternative_update', 'srja_no_lease']:
        g = new[new['method'] == method].groupby('day').normalized_goodput.mean().reindex(order).to_numpy()
        controls.append(dict(control=method, **paired(full - g, 3)))
    write_csv('ablation_comparisons.csv', holm(controls))
    control_loads = []
    for (method, m), group in new[new.seed == 0].groupby(['method', 'agents']):
        stats = interval(group.set_index('day').normalized_goodput.reindex(order).to_numpy())
        control_loads.append(dict(method=method, agents=int(m), **stats))
    write_csv('ablation_loads.csv', control_loads)
    supplement = pd.concat([archived[archived.roles.str.contains('supplementary')],
                            new[(new['method'] == 'srja') & (new.agents == 3)]], ignore_index=True)
    supp_table = []
    for method, group in supplement.groupby('method'):
        require((group.groupby('day').seed.nunique() == 5).all(), 'Supplement requires five seeds per recording')
        values = group.groupby('day').normalized_goodput.mean().reindex(order).to_numpy()
        stats = interval(values)
        supp_table.append(dict(method=method, label=labels[method], mean_g=stats['mean'],
                               ci95_low=stats['ci95_low'], ci95_high=stats['ci95_high'],
                               recordings=17, policy_seeds=5,
                               result_origin='current_method_recorded_trials' if method == 'srja' else 'reused_archived_comparator'))
    supp_table.sort(key=lambda r: r['mean_g'], reverse=True)
    write_csv('light_load_five_seeds.csv', supp_table)
    rank = next(i for i, r in enumerate(main_table, 1) if r['method'] == 'srja')
    own = next(r for r in main_table if r['method'] == 'srja')
    findings = dict(status='COMPLETE', new_trials=204, baseline_trials_executed=0,
                    main_rank=rank, main_methods=8, own_main=own,
                    supplementary_rank=next(i for i, r in enumerate(supp_table, 1) if r['method'] == 'srja'),
                    comparisons=comparisons, controls=controls, calendar_order=order,
                    studied_on_previously_opened_data=True,
                    strongest_claim='Exact conditional unbiasedness under declared sampling assumptions; performance claims restricted to the recorded study.',
                    no_universal_superiority_claim=True)
    GENERATED_FINDINGS.update(findings)
    print(json.dumps(dict(main_rank=rank, own_main=own, new_trials=204, baseline_trials_executed=0), ensure_ascii=False))


def per_load_analysis():
    own = pd.read_csv(TABLES / 'final_runs.csv')
    own = own[(own['method'] == 'srja') & (own.seed == 0)]
    old = pd.read_csv(TABLES / 'comparator_runs.csv')
    old = old[old.roles.str.contains('primary')]
    order = GENERATED_FINDINGS['calendar_order']
    result = []
    for load in [3, 10]:
        value = own[own.agents == load].set_index('day').normalized_goodput.reindex(order).to_numpy()
        for method in sorted(PRIMARY):
            group = old[(old['method'] == method) & (old.agents == load)]
            reference = group.set_index('day').normalized_goodput.reindex(order).to_numpy()
            result.append(dict(agents=load, comparator=method, **paired(value-reference, 14)))
    write_csv('per_load_comparisons.csv', holm(result))




def compare_table(name, frame):
    expected = pd.read_csv(TABLES / name)
    # Compare stable scientific values while allowing CSV container/float roundoff.
    actual = frame.copy()
    actual = pd.read_csv(__import__('io').StringIO(actual.to_csv(index=False)))
    pd.testing.assert_frame_equal(expected, actual, check_dtype=False,
                                  check_exact=False, rtol=1e-12, atol=1e-13)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    main()
    per_load_analysis()
    for name, frame in GENERATED.items():
        compare_table(name, frame)
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, frame in GENERATED.items():
            frame.to_csv(args.output_dir / name, index=False)
        dump(args.output_dir / 'findings.json', GENERATED_FINDINGS)
    print(json.dumps({'status': 'PASS', 'scientific_tables_recomputed': len(GENERATED),
                      'canonical_tables_unchanged': True, 'rf_trials_executed': 0}))
