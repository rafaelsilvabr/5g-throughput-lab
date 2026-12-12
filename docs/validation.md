# Validation and experiment provenance

On December 11, 2026, all **27 training runs** and the final evaluation completed
locally on an Intel Core Ultra 7 155H CPU, using Ubuntu on WSL2. The environment
used Python 3.12.16, TensorFlow 2.20.0, and Keras 3.11.3.

## Tests and data

Seven tests passed locally before the experiment. Six protocol tests check
causal windows, session isolation, missing-second handling, retention of future
fallbacks, metrics, and training-factor coverage. The integration test checks
all nine conditions, serialization, and separation of final testing, using
artificial data solely as a software fixture.

The actual experiment uses real UCC measurements: 21 download sessions split
into 14/3/4 sessions and 904/228/329 train/validation/test windows. The original
ZIP hash, window manifest, and preprocessing statistics accompany the
[published results](../results/published/local_wsl_20261211/REPORT.md).

## Result audit

`tools/audit_results.py` recomputes metrics from saved predictions and checks:

- All 27 distinct condition–seed pairs.
- Per-run metrics, best epochs, and hashes of all 27 model files.
- Selection by mean validation MAE and final seed predefined as 42.
- Source and prepared-data hashes.
- Final MLP and persistence metrics on the same 329 examples.

The original audit passed; its receipt is preserved in
[`audit.json`](../results/published/local_wsl_20261211/audit.json).
Complete installed versions are in `requirements-lock-wsl.txt`.
`requirements-reproduce.txt` replaces only the machine-specific editable path
with `-e .`.

## Reproduce and audit a new run

```bash
python -m pytest -q
python tools/audit_results.py results/runs/my_run data/processed/main
```

The auditor expects the full 27-run plan and a completed final evaluation.
It also needs the local model weights and prepared arrays, which are excluded
from Git. A published snapshot alone is not enough to rerun every audit check.
Follow the [WSL guide](wsl.md) to configure the validated Windows environment.

## Historical source hashes

The published snapshot records the source used for the original experiment at
commit [`ffb14b2`](https://github.com/rafaelsilvabr/5g-throughput-lab/tree/ffb14b2).
Later English translations change source-file bytes even when training behavior
is unchanged. The original `environment.json`, model hashes, metrics, histories,
predictions, and audit receipt are retained without rewriting their provenance.

Audit an original local run against that recorded source revision, using a
separate checkout if needed. For a new run, the pipeline records the current
source hashes automatically. Do not replace historical hashes with current
ones to make an audit pass. The translated report, figure labels, and display
labels are derived study materials, not a new training run.
