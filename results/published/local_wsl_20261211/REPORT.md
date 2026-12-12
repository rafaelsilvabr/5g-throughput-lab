# Results from 27 training runs

Local CPU-only execution on Ubuntu/WSL2. Data source: UCC 5Gdataset file-download sessions.

Best condition by mean validation MAE: **L2 0.0001** (`regularization_l2`).

| Condition | Mean MAE (Mbps) | Sample SD across seeds | Mean RMSE (Mbps) | Mean fit (s) |
|---|---:|---:|---:|---:|
| L2 0.0001 | 48.6807 | 4.1567 | 71.4015 | 1.88 |
| Baseline | 48.9746 | 4.6613 | 71.5599 | 1.78 |
| Dropout 0.2 | 49.1753 | 3.5460 | 71.7630 | 2.42 |
| Cosine | 49.3413 | 3.5924 | 72.0869 | 1.71 |
| Momentum 0.9 | 49.6668 | 0.1871 | 72.2422 | 1.61 |
| Adam | 50.1821 | 3.1130 | 74.3523 | 2.06 |
| Exponential | 50.2180 | 2.7822 | 73.8114 | 1.66 |
| He | 51.4013 | 2.5510 | 74.6437 | 1.85 |
| LR 0.0001 | 56.0742 | 2.6372 | 81.6017 | 2.74 |

Partitions: 904 training, 228 validation, and 329 test examples across 14/3/4 sessions. Seeds: 42, 123, and 2026. The architecture has 80 inputs, hidden layers of 64 and 32 ReLU units, and a linear output (7,297 parameters).

## Selected configuration

```json
{
  "initializer": "glorot",
  "learning_rate": 0.001,
  "schedule": "constant",
  "optimizer": "rmsprop",
  "momentum": 0.0,
  "dropout": 0.0,
  "l2": 0.0001
}
```

## Final test

The condition was selected on validation data. Final seed **42** was fixed before testing.

| Model | MAE (Mbps) | RMSE (Mbps) | R² |
|---|---:|---:|---:|
| Selected MLP | 31.9024 | 50.7775 | 0.5714 |
| Persistence | 15.3484 | 37.3095 | 0.7686 |

Relative MAE reduction against persistence: **-107.85%** (a negative value indicates worse performance).

Accumulated model.fit time across 27 networks: 53.11 s. Includes validation and tracing; excludes construction, preparation, and export. CPU: Intel(R) Core(TM) Ultra 7 155H.

## Interpretation

The selected condition is the best of the nine measured configurations under the predefined criterion. Its mean validation MAE improvement over the neural baseline was 0.60%. Compare this difference with the dispersion across seeds. No significance test was performed, and statistical superiority of L2 is not claimed. Ablations do not establish factor independence or a global optimum. No additional search was performed after inspecting the test set.

The MLP did not outperform persistence in test MAE on this dataset split. The best neural condition on validation data does not guarantee superiority over a simple temporal baseline.

Three seeds estimate fitting variability on the same partitions. The final test uses one realization and provides no confidence interval across seeds. One operator, one handset, and sessions that may share days or routes limit external validity. Observed application throughput is not maximum link capacity.

## Artifacts and audit

`audit.json` records checks of all 27 distinct pairs, metrics recomputed from predictions, selection, the final seed, model hashes, histories, source files, and prepared data. Complete models remain in the local run directory, outside Git. CSVs, JSONs, configuration, environment information, and figures are included in this published directory.

![Validation MAE](figures/validation_ranking.png)

![Learning curves](figures/learning_curves.png)

![Test predictions](figures/test_sequence.png)

Learning curves show MAE returned by fit before clipping negative predictions, converted to Mbps. Ranking and final metrics use inference with predictions clipped at zero. The curve minimum can therefore differ from the recorded ranking MAE, even for the same seed.

## Source provenance

The experiment used the source recorded at [commit ffb14b2](https://github.com/rafaelsilvabr/5g-throughput-lab/tree/ffb14b2). English report and figure labels were regenerated from the saved predictions and histories, without retraining. Original numerical records and audit hashes are retained. See the [validation guide](../../../docs/validation.md#historical-source-hashes) before auditing an original local run against a later source revision.
