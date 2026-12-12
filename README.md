# 5G Throughput Prediction Lab

A hands-on study resource for neural network training and mobile-network time
series. Explore how initialization, learning rate, scheduling, momentum,
optimizers, and regularization affect a small neural network on real measurements.

The model uses the last ten consecutive measurements to predict application
download throughput one second ahead. A prediction is issued when the current
measurement indicates 5G and an active download. Future technology fallbacks
remain in the targets: future information is never used to select an input window.

**Published findings:** 27 models were trained locally on CPU with Ubuntu/WSL2
on December 11, 2026. L2 regularization of 0.0001 achieved the lowest mean
validation MAE: **48.68 ± 4.16 Mbps**. On the held-out test set, the selected MLP
had **31.90 Mbps MAE**, while persistence had **15.35 Mbps MAE**. The simple
temporal baseline performed better in this dataset split. The L2 validation
advantage over the neural baseline was only 0.60%; no statistical superiority
is claimed. See the [audited experiment report](results/published/local_wsl_20261211/REPORT.md).

## How to study this project

Start with the [study guide](docs/study-guide.md), then follow the code from
data preparation to final evaluation. You will learn to:

- Construct causal time-series windows and split collection sessions before preprocessing.
- Run controlled ablations with the same architecture and data partitions.
- Distinguish the training objective, checkpoint criterion, and reported metrics.
- Compare seed variability, prediction error, and measured training cost.
- Select configurations on validation data and evaluate against persistence on held-out data.
- Read an unfavorable neural-network result without overstating its implications.

The [experimental protocol](docs/protocol.md) explains the methodological choices;
the [validation guide](docs/validation.md) describes tests, provenance, and auditing.

## Quick start

Use Python **3.11 or 3.12**. A GPU is optional. Clone the repository and enter it:

```bash
git clone https://github.com/rafaelsilvabr/5g-throughput-lab.git
cd 5g-throughput-lab
```

Create an environment in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux/macOS, use `python3.12 -m venv .venv` followed by
`source .venv/bin/activate`. For the validated Windows setup, follow the
[WSL guide](docs/wsl.md).

Install the dependencies, run the software checks, and try a short training run:

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
throughput5g download
throughput5g prepare
throughput5g train --config configs/smoke.json --output results/runs/smoke-01
```

You can use `python -m throughput5g.cli` instead of `throughput5g`.
The two-epoch smoke run checks that the pipeline executes; it is not a model-selection experiment.
Preparation and run directories must be empty or new as required by each command.
If `data/processed/main` already exists, reuse it and skip `prepare`.

## Run the full experiment

```bash
throughput5g train --config configs/experiments.json --output results/runs/experiments-01
```

This trains **9 conditions × 3 seeds = 27 networks**. Inspect `validation.csv`,
`ranking.csv`, and each run's history. To study an additional combination, copy
the JSON plan, add the condition, and compare it on validation data in a new run
directory before closing model selection. Interactions can reverse gains from
individual ablations; this is not an exhaustive search or a global-optimum guarantee.

Once model-selection decisions are final, run the held-out evaluation:

```bash
throughput5g evaluate --run results/runs/experiments-01
```

The command evaluates the condition with the lowest mean validation MAE, using
the first seed fixed in the plan. It does not choose a seed using test performance.
It compares the MLP with **persistence**, which predicts the next throughput as
the most recent observed throughput. Training does not open the test set, and
evaluation refuses to overwrite `test.json`. New experiments informed by the
published test results should be treated as exploratory or use a new holdout.

## Experiment conditions

| Condition | Change from the neural baseline |
|---|---|
| `baseline` | Glorot, RMSprop without momentum, constant LR 0.001, no regularization |
| `init_he` | He initialization in the hidden layers |
| `lr_small` | Initial LR 0.0001 |
| `schedule_exp` | Exponential decay to 10% of the initial LR over the maximum update budget |
| `schedule_cosine` | Cosine decay to 10% of the initial LR over the maximum update budget |
| `momentum_09` | RMSprop momentum 0.9 |
| `optimizer_adam` | Adam with default moments |
| `regularization_dropout` | Dropout 0.2 after each hidden layer |
| `regularization_l2` | L2 penalty 0.0001 on hidden-layer kernels |

Momentum here belongs to RMSprop. The MLP has hidden layers of 64 and 32 ReLU
units and a linear output. Inputs are standardized; the target is scaled using
training statistics and predictions are converted back to Mbps. Negative
predictions are clipped to zero for validation ranking and final test metrics.
Learning curves show the unclipped MAE reported by `fit`, converted to Mbps.

## Data and scope

Source: [UCC — Beyond Throughput, The Next Generation](https://github.com/uccmisl/5Gdataset),
published by Raca et al. at ACM MMSys 2020. Only file-download sessions from the
public ZIP are used, excluding streaming and ns-3 simulations. The downloader
checks a pinned SHA-256 digest and does not extract arbitrary ZIP members.

Inputs are historical throughput, RSRP, RSRQ, SNR, CQI, speed, and indicators for
5G and active downloading. Source throughput is in kbps and is converted to
Mbps. Radio indicators are those recorded by the collection application; they
are not all assumed to be native NR-link measurements.

Whole sessions are assigned to approximately 70%/15%/15% train/validation/test
partitions. Windows never cross sessions, missing seconds, or partition
boundaries. Split seed 42 is independent of the training seeds. Imputation and
standardization are fitted on training data only.

The dataset covers one operator and a historical collection. Session separation
does not guarantee independent routes or days. Results do not represent every
5G deployment, and application throughput is not maximum radio-channel capacity.

## Repository map

```text
configs/                      Full experiment and smoke-run plans
src/throughput5g/data.py       Download, cleaning, session splits, and windows
src/throughput5g/model.py      MLP, initializers, regularizers, and optimizers
src/throughput5g/experiment.py  Training, selection, and final evaluation
src/throughput5g/cli.py         Command-line entry point
tests/                        Causality, partitioning, and training checks
tools/                        Result auditing and report generation
docs/                         Study guide, protocol, and reproduction guides
data/raw/                     Original archive, excluded from Git
data/processed/               Windows and preprocessing statistics, excluded from Git
results/runs/                 Local results and models, excluded from Git
results/published/            Audited metrics, histories, predictions, and figures
```

Original project code is available under the [MIT license](LICENSE).
The dataset is not bundled and remains subject to its source terms.
See [third-party attribution](THIRD_PARTY.md).
