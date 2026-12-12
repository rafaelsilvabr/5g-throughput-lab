# Run locally with WSL

The published experiment ran locally on CPU using Ubuntu on WSL2. The pinned
dependencies require Python 3.11 or 3.12; a default Python 3.14 installation is
outside the project's supported range.

After installing [uv from its official source](https://docs.astral.sh/uv/getting-started/installation/),
open Ubuntu and enter the cloned repository. Create a separate Linux environment:

```bash
uv venv --python 3.12 "$HOME/.local/share/5g-throughput-lab/venv"
source "$HOME/.local/share/5g-throughput-lab/venv/bin/activate"
uv pip install -e '.[dev]'
```

To use the published experiment's transitive dependency versions, install the
reproduction requirements from the repository root:

```bash
uv pip install -r results/published/local_wsl_20261211/requirements-reproduce.txt
```

Set the same CPU profile before importing TensorFlow:

```bash
export TF_NUM_INTRAOP_THREADS=4
export TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=4
export TF_ENABLE_ONEDNN_OPTS=0
export CUDA_VISIBLE_DEVICES=-1
python -m pytest -q
throughput5g download
throughput5g prepare
throughput5g train --config configs/experiments.json --output results/runs/my_run
throughput5g evaluate --run results/runs/my_run
python tools/audit_results.py results/runs/my_run data/processed/main
python tools/publish_results.py results/runs/my_run data/processed/main results/published/my_run
```

If data has already been prepared, retain the existing partition and skip
`prepare`. For a new preparation, set `--output` to an empty directory and pass
that path through `--data` when training and evaluating. Run and publication
directories must be new. Evaluation refuses to overwrite an existing final test.

Models, raw data, and environments remain outside Git. CPU, library, and version
differences can change numerical results and timings. Seeds and deterministic
operations reduce variation without guaranteeing equality across platforms.
