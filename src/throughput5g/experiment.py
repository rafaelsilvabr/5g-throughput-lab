"""Search uses validation; final evaluation is a separate, explicit command."""
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
import platform
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .data import sha256


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def metrics(y, prediction):
    return {"mae_mbps": float(mean_absolute_error(y, prediction)),
            "rmse_mbps": float(np.sqrt(mean_squared_error(y, prediction))),
            "r2": float(r2_score(y, prediction))}


def load_plan(path):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if len(set(plan["seeds"])) != len(plan["seeds"]):
        raise ValueError("Duplicate seeds")
    ids = [item["id"] for item in plan["conditions"]]
    if len(set(ids)) != len(ids) or any(not v.replace("_", "").isalnum() for v in ids):
        raise ValueError("Invalid or duplicate condition identifiers")
    return plan


def run(prepared, config, output):
    import tensorflow as tf
    from .model import build
    plan = load_plan(config)
    output, prepared = Path(output), Path(prepared)
    output.mkdir(parents=True, exist_ok=False)
    metadata = json.loads((prepared/"metadata.json").read_text())
    # Do not open test.npz here.
    train, val = np.load(prepared/"train.npz"), np.load(prepared/"validation.npz")
    mean, std = metadata["target_mean"], metadata["target_std"]
    write_json(output/"plan.json", plan)
    write_json(output/"environment.json", {"started_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "tensorflow": tf.__version__,
        "platform": platform.platform(), "devices": [d.name for d in tf.config.list_physical_devices()],
        "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
        "versions": {name: importlib.metadata.version(name) for name in
                     ["tensorflow", "keras", "numpy", "pandas", "scikit-learn"]},
        "runtime_environment": {name: os.environ.get(name) for name in
                                ["TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS", "TF_ENABLE_ONEDNN_OPTS"]},
        "prepared_sha256": {p.name: sha256(p) for p in prepared.iterdir() if p.is_file()},
        "source_sha256": {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")}})
    tf.config.experimental.enable_op_determinism()
    records = []
    for item in plan["conditions"]:
        condition = dict(plan["baseline"], **{k:v for k,v in item.items() if k != "id"})
        for seed in plan["seeds"]:
            tf.keras.backend.clear_session()
            folder = output/f"{item['id']}_seed{seed}"
            folder.mkdir()
            steps = math.ceil(len(train["y"])/plan["batch_size"]) * plan["epochs"]
            model = build(train["x"].shape[1], condition, seed, steps)
            callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_mae", patience=plan["patience"],
                            mode="min", restore_best_weights=True), tf.keras.callbacks.TerminateOnNaN()]
            # Explicit datasets cap thread usage on small CPU environments.
            options = tf.data.Options(); options.threading.private_threadpool_size = 1
            ds = tf.data.Dataset.from_tensor_slices((train["x"], (train["y"]-mean)/std))
            ds = ds.shuffle(len(train["y"]), seed=seed).batch(plan["batch_size"]).with_options(options)
            vs = tf.data.Dataset.from_tensor_slices((val["x"], (val["y"]-mean)/std)).batch(plan["batch_size"]).with_options(options)
            start = time.perf_counter()
            history = model.fit(ds, validation_data=vs, epochs=plan["epochs"], callbacks=callbacks, verbose=2)
            seconds = time.perf_counter()-start
            if not np.isfinite(history.history["val_mae"]).all():
                raise RuntimeError("Non-finite training: the run is incomplete and no selection is made.")
            model.save(folder/"model.keras")
            prediction = np.maximum(0, model(val["x"], training=False).numpy().reshape(-1)*std+mean)
            row = {"condition": item["id"], "seed": seed, "epochs": len(history.history["loss"]),
                   "best_epoch": int(np.argmin(history.history["val_mae"]))+1,
                   "model_sha256": sha256(folder/"model.keras"),
                   "fit_seconds": seconds, **metrics(val["y"], prediction)}
            records.append(row)
            write_json(folder/"condition.json", condition)
            write_json(folder/"validation.json", row)
            pd.DataFrame(history.history).to_csv(folder/"history.csv", index_label="epoch_zero_based")
            pd.DataFrame({"actual_mbps": val["y"], "predicted_mbps": prediction,
                          "persistence_mbps": val["persistence"]}).to_csv(folder/"validation_predictions.csv", index=False)
            print(f"COMPLETED {item['id']} seed={seed}: validation MAE={row['mae_mbps']:.6f} Mbps", flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(output/"validation.csv", index=False)
    ranking = frame.groupby("condition").agg(mae_mean=("mae_mbps", "mean"), mae_std=("mae_mbps", "std"),
                rmse_mean=("rmse_mbps", "mean"), fit_seconds_mean=("fit_seconds", "mean")).sort_values(["mae_mean", "condition"])
    ranking.to_csv(output/"ranking.csv")
    winner = str(ranking.index[0])
    # Use the predefined final seed without choosing the most favorable one.
    write_json(output/"selection.json", {"condition": winner, "seed": plan["seeds"][0],
               "criterion": "minimum mean validation MAE across seeds; ties by condition id",
               "mean": mean, "std": std, "validation_persistence": metrics(val["y"], val["persistence"])})
    write_json(output/"COMPLETE.json", {"conditions": len(ranking), "runs": len(records),
               "completed_utc": datetime.now(timezone.utc).isoformat()})


def evaluate(prepared, run_folder):
    import tensorflow as tf
    folder, prepared = Path(run_folder), Path(prepared)
    if not (folder/"COMPLETE.json").exists():
        raise ValueError("Experiment search is incomplete")
    if (folder/"test.json").exists():
        raise FileExistsError("Final test already recorded; refusing to overwrite it.")
    env = json.loads((folder/"environment.json").read_text())
    for name, digest in env["prepared_sha256"].items():
        if sha256(prepared/name) != digest:
            raise ValueError(f"Data differs from the files used for selection: {name}")
    selected = json.loads((folder/"selection.json").read_text())
    model = tf.keras.models.load_model(folder/f"{selected['condition']}_seed{selected['seed']}"/"model.keras", compile=False)
    test = np.load(prepared/"test.npz")
    prediction = np.maximum(0, model(test["x"], training=False).numpy().reshape(-1)*selected["std"]+selected["mean"])
    write_json(folder/"test.json", {"condition": selected["condition"], "seed": selected["seed"],
        "mlp": metrics(test["y"], prediction), "persistence": metrics(test["y"], test["persistence"]), "n": len(prediction)})
    pd.DataFrame({"actual_mbps": test["y"], "predicted_mbps": prediction,
                  "persistence_mbps": test["persistence"]}).to_csv(folder/"test_predictions.csv", index=False)
