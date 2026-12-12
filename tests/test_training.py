"""Integration checks with artificial data used only to verify the software pipeline."""
import json

import numpy as np
import pytest

from throughput5g.experiment import evaluate, load_plan, run


def test_all_conditions_train_and_test_is_separate(tmp_path):
    prepared = tmp_path/"prepared"
    prepared.mkdir()
    rng = np.random.default_rng(12)
    for split, n in [("train", 24), ("validation", 12), ("test", 12)]:
        x = rng.normal(size=(n, 16)).astype("float32")
        y = (3+x[:, 0]).astype("float32")
        np.savez(prepared/f"{split}.npz", x=x, y=y, persistence=np.full(n, 3.))
    (prepared/"metadata.json").write_text(json.dumps({"target_mean": 3., "target_std": 1.}))
    plan = load_plan("configs/experiments.json")
    plan.update(seeds=[42], epochs=1, batch_size=12, patience=1)
    config = tmp_path/"plan.json"
    config.write_text(json.dumps(plan))
    output = tmp_path/"run"
    run(prepared, config, output)
    assert not (output/"test.json").exists()
    assert json.loads((output/"COMPLETE.json").read_text())["runs"] == 9
    evaluate(prepared, output)
    result = json.loads((output/"test.json").read_text())
    assert np.isfinite(result["mlp"]["mae_mbps"])
    with pytest.raises(FileExistsError):
        evaluate(prepared, output)
