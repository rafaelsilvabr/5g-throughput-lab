"""Recompute metrics from saved predictions before reporting scientific results."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from throughput5g.data import sha256
from throughput5g.experiment import metrics, write_json

root = Path(sys.argv[1])
prepared = Path(sys.argv[2])
plan = json.loads((root/'plan.json').read_text())
rows = pd.read_csv(root/'validation.csv')
expected = {(c['id'], seed) for c in plan['conditions'] for seed in plan['seeds']}
assert len(rows) == 27 and set(zip(rows.condition, rows.seed)) == expected
validation = np.load(prepared/'validation.npz')
test = np.load(prepared/'test.npz')
env = json.loads((root/'environment.json').read_text())
for name, digest in env['prepared_sha256'].items():
    assert sha256(prepared/name) == digest, name
for name, digest in env['source_sha256'].items():
    assert sha256(Path('src/throughput5g')/name) == digest, name
for row in rows.to_dict('records'):
    folder = root/f"{row['condition']}_seed{row['seed']}"
    p = pd.read_csv(folder/'validation_predictions.csv')
    np.testing.assert_allclose(p.actual_mbps, validation['y'], rtol=1e-6)
    np.testing.assert_allclose(p.persistence_mbps, validation['persistence'], rtol=1e-6)
    measured = metrics(p.actual_mbps, p.predicted_mbps)
    for key in measured:
        np.testing.assert_allclose(measured[key], row[key], rtol=1e-6, atol=1e-6)
    assert sha256(folder/'model.keras') == row['model_sha256']
    h = pd.read_csv(folder/'history.csv')
    assert row['epochs'] == len(h)
    assert row['best_epoch'] == int(h.val_mae.idxmin())+1
ranking = rows.groupby('condition').mae_mbps.agg(['mean','std']).sort_values(['mean','condition'])
selection = json.loads((root/'selection.json').read_text())
assert ranking.index[0] == selection['condition']
assert selection['seed'] == plan['seeds'][0]
p = pd.read_csv(root/'test_predictions.csv')
np.testing.assert_allclose(p.actual_mbps, test['y'], rtol=1e-6)
result = json.loads((root/'test.json').read_text())
for who, column in [('mlp','predicted_mbps'), ('persistence','persistence_mbps')]:
    measured = metrics(p.actual_mbps, p[column])
    for key in measured:
        np.testing.assert_allclose(measured[key], result[who][key], rtol=1e-6, atol=1e-6)
assert result['n'] == len(test['y']) == 329
write_json(root/'audit.json', {'status':'passed','scientific_runs':27,
    'checks':['27 distinct condition-seed pairs','validation metrics from predictions',
              'mean-validation selection','pre-fixed final seed','model hashes','best epoch histories',
              'prepared data hashes','source hashes','test metrics from predictions'],
    'test_examples':len(p)})
print('AUDIT_PASSED', flush=True)
print((root/'ranking.csv').read_text(), flush=True)
