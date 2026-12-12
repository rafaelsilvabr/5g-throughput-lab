# Study guide

This lab connects neural-network training decisions to a concrete networking
question: can a small MLP predict download throughput one second ahead better
than simply reusing the most recent measurement?

Basic Python, arrays, and supervised learning are enough to start. The
[README](../README.md#quick-start) explains installation. You can inspect all
published metrics without training a model first.

## 1. Understand what is being predicted

Throughput is the data-transfer rate observed by the application, measured here
in megabits per second (Mbps). It can reflect radio conditions and other parts
of the communication path. It is not a direct measurement of maximum NR capacity.

Each input contains ten consecutive seconds of eight features: historical
throughput, RSRP, RSRQ, SNR, CQI, speed, 5G status, and download status. RSRP is
reference-signal received power; RSRQ measures reference-signal received quality;
SNR is signal-to-noise ratio; CQI is a reported channel-quality indicator. These
are the indicators recorded by the collection application.

Open [`data.py`](../src/throughput5g/data.py) and follow `load_sessions`,
`split_sessions`, `windows`, and `prepare`. For a history ending at time *t*,
the target is throughput at *t + 1 second*. The input flattens to **10 × 8 = 80
values**. Missing seconds break a window. Whole sessions belong to exactly one
partition, and imputation and scaling learn only from training data.

Check your understanding: why would a random split of overlapping windows make
generalization harder to assess? Why must a future fallback remain in the target
when the current connection is 5G?

## 2. Trace the model and training objective

In [`model.py`](../src/throughput5g/model.py), follow the 80 → 64 → 32 → 1 MLP.
The hidden layers use ReLU and the output is linear. Counting weights and biases
gives `(80 + 1) × 64 + (64 + 1) × 32 + (32 + 1) × 1 = 7,297` parameters.

In [`experiment.py`](../src/throughput5g/experiment.py), distinguish three roles:

- MSE guides optimization, with an additional L2 penalty when configured.
- Unclipped validation MAE selects the restored checkpoint during `fit`.
- MAE in Mbps, after clipping negative predictions to zero, ranks configurations
  across seeds and evaluates the final predictions.

The learning curves therefore need not have a minimum equal to the ranking
table's MAE. The published curves also show one seed, while ranking averages three.

## 3. Compare one training choice at a time

Read [`experiments.json`](../configs/experiments.json). Identify the shared
baseline and the single factor changed by each condition. Compare Glorot and He,
two initial learning rates, constant/exponential/cosine schedules, RMSprop
momentum 0 and 0.9, RMSprop and Adam, and no regularization/Dropout/L2.

Run the smoke configuration first. Then execute the full plan, keeping the same
data partitions and architecture. Use a new output directory for each study.
Three seeds give a view of training variability on one fixed split; they do not
provide three independent dataset evaluations.

An ablation answers how a change behaves relative to this baseline. It does not
establish that several individually useful changes will work well together.

## 4. Read the published evidence

Open the [experiment report](../results/published/local_wsl_20261211/REPORT.md),
[`ranking.csv`](../results/published/local_wsl_20261211/ranking.csv), and
[`validation.csv`](../results/published/local_wsl_20261211/validation.csv).
Locate L2's mean validation MAE of 48.68 Mbps and compare its 4.16 Mbps seed
standard deviation with the neural baseline's mean of 48.97 Mbps. The numerical
advantage is small and does not establish statistical superiority.

Next read [`test.json`](../results/published/local_wsl_20261211/test.json).
Persistence predicts `next throughput = latest observed throughput` and has no
trainable parameters. Its test MAE is 15.35 Mbps, compared with the selected
MLP's 31.90 Mbps. The best neural configuration on validation is therefore
different from the best strategy in the final test comparison.

MAE is average absolute error; RMSE gives greater weight to large errors.
R² is relative to a mean-target predictor and can be negative. None is
classification accuracy. A figure from one session illustrates behavior;
aggregate metrics cover all 329 test examples.

## 5. Design your own extension

Pick one question and state its metric and evaluation protocol before running it:

- Does a linear or Ridge model beat persistence using the same input history?
- How does error differ between sessions or during future technology fallbacks?
- What changes when the history length or prediction horizon changes?
- Does a measured combination of two training changes improve validation MAE?
- How do conclusions change with a split by day or route, if those groups can be established?

Keep a separate configuration and run directory. Compare equivalent examples,
record seeds and environment versions, and account for repeated experimentation.
Because the published test results are already visible, extensions that reuse
that holdout are exploratory; use a new holdout for a new confirmatory claim.

The [protocol](protocol.md) documents the assumptions, and the
[validation guide](validation.md) explains how predictions and hashes support
reproducibility.
