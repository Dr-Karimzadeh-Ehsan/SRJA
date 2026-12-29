"""Shared paths and evidence I/O for the final SRJA artifact."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'infrastructure'))
TABLES = ROOT / 'results/tables'
RUNS = ROOT / 'results/runs'
PRIMARY = {'lri', 'lr_ep', 'dqn', 'discounted_ts', 'exp3', 'sw_ucb',
           'alohaq2025_channel_adapter'}
SUPPLEMENTARY = (PRIMARY - {'alohaq2025_channel_adapter'}) | {
    'random', 'greedy', 'epsilon_greedy', 'epsilon_decay', 'q_learning'}
EXCLUDED = {'ack_value_la', 'cw_ack_la', 'evidence_la', 'coupled_la', 'context_only'}
METHODS = {'srja', 'srja_zero_model', 'srja_alternative_update', 'srja_no_lease'}


def require(value, message):
    if not value:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def completed_runs():
    completed = read_json(ROOT / 'results/study_complete.json')
    require(completed['completed_new_trials'] == 204, 'The final study must have 204 cases')
    return [read_json(RUNS / identifier / 'summary.json') for identifier in completed['run_ids']]
