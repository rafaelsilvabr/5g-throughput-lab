# Experimental protocol

## Question, target, and hypotheses

Predict application throughput one second ahead during file-download sessions,
using only observations available up to the current instant. Study whether He
initialization improves optimization with ReLU, whether learning-rate scheduling
stabilizes fitting, and whether regularization reduces overfitting. Each claim
requires measured evidence. First check whether the MLP outperforms persistence;
a failure to beat a simple baseline is also an informative experimental result.

## Preparation and partitioning

1. Verify the SHA-256 digest of the original ZIP.
2. Read CSV files under `Download`, retaining the session as the grouping identifier.
3. Sort timestamps and keep the last recorded observation for duplicate seconds.
4. Convert placeholders to missing values; mark negative throughput, CQI outside
   0–15, and RSRP below −150 dBm as missing.
5. Split whole sessions with a fixed seed before creating windows.
6. Require ten consecutive historical observations and a target in the next second.
7. Issue predictions when the last input indicates 5G and state D. The target's
   network mode and state are not inclusion criteria, so future fallbacks remain.
8. Fit median imputation and standardization for each window position on training
   data only. Entirely missing columns use SimpleImputer's empty-feature handling
   (`keep_empty_features=True`). Never interpolate using future information.

`metadata.json` records the source, groups, counts, and preprocessing statistics.
`windows.csv` locates each prediction in its original session and timestamps.
The split seed remains the same across conditions and training repetitions.

## Training and selection

All conditions use the same partitions, architecture, batch size, and maximum
epoch budget. The full plan uses up to 60 epochs and patience 8. Early stopping
restores the checkpoint with the lowest validation MAE, excluding the L2 penalty
from that metric. MSE is the fitting loss; regularization contributes an
additional term to the training objective. Glorot/He initialization varies only
in hidden layers; the output layer retains Glorot.

Schedules advance after each minibatch. The maximum update budget defines their
duration; early stopping can end training before decay finishes. RMSprop's
momentum parameter does not apply to Adam, whose moments retain the library
defaults specified by the recorded configuration.

The primary selection metric is MAE in Mbps, averaged over seeds 42, 123, and
2026. Auxiliary measures are RMSE, R², sample standard deviation across seeds,
and `fit` time, including validation and tracing but excluding preparation,
model construction, and export. A single run has undefined seed dispersion,
not zero dispersion.

Comparisons are ablations from a shared baseline. Do not assume isolated effects
are independent or add improvements automatically. Measure any later combination
again on validation data: copy the plan, add the condition, and use a new run
directory. The pipeline refuses to reuse run directories to prevent mixing results.

## Final test

Training reads only train and validation arrays and records prepared-data hashes
to check that evaluation uses the same files. `evaluate` opens the test set only
after selection is complete. It uses the model from the first predefined seed
in the plan, without selecting a favorable realization. The final result is
from one realization, not a test mean or confidence interval across seeds.

Compare the MLP and persistence using MAE/RMSE/R² on the same examples. Preserve
`test.json`, predictions, models, sources, and environment information. Do not
adapt hyperparameters to test results. Subsequent studies that reuse an inspected
test set must be identified as exploratory. Do not run final test evaluation on
the smoke run.

## Limitations and further study

One network, operator, handset, and historical context limit external validity.
Different sessions can share a day or route. Consecutive windows are correlated;
three seeds measure training variability rather than observation independence.
Aggregate metrics can hide errors during sharp throughput drops.

Further studies can split by day or route, examine error by session and future
technology, compare linear/Ridge regression, predict multiple horizons, or test
a recurrent network. Define a fresh evaluation protocol before using these
extensions to draw confirmatory conclusions.

## References

- Raca, D.; Leahy, D.; Sreenan, C. J.; Quinlan, J. J. (2020).
  *Beyond Throughput, The Next Generation: A 5G Dataset with Channel and Context Metrics*.
  [DOI: 10.1145/3339825.3394938](https://doi.org/10.1145/3339825.3394938).
- [TensorFlow — RMSprop](https://www.tensorflow.org/api_docs/python/tf/keras/optimizers/RMSprop).
- [TensorFlow — CosineDecay](https://www.tensorflow.org/api_docs/python/tf/keras/optimizers/schedules/CosineDecay).
