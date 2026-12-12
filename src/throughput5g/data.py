"""Verified download, causal windows, and splits by collection session.

No window crosses a session boundary or a missing interval. The target is the
measurement one second after the last input, in Mbps (the source uses kbps).
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

URL = "https://raw.githubusercontent.com/uccmisl/5Gdataset/master/5G-production-dataset.zip"
SHA256 = "abc729d696b5e0ba34a9c6ed35a851f2868d2b5071be5efb8a49691c23bb1a9b"
FEATURES = ["DL_bitrate", "RSRP", "RSRQ", "SNR", "CQI", "Speed", "is_5g", "is_downloading"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download(destination):
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=120) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise ValueError("SHA-256 differs from the audited source; do not use these data.")
        path.write_bytes(content)
    if sha256(path) != SHA256:
        raise ValueError("The local archive does not match the audited dataset.")
    return path


def load_sessions(archive):
    """Use file downloads; streaming demand is determined by the application."""
    if sha256(archive) != SHA256:
        raise ValueError("Dataset verification failed.")
    sessions = {}
    with zipfile.ZipFile(archive) as bundle:
        for name in sorted(bundle.namelist()):
            if "/Download/" not in name or not name.endswith(".csv") or name.startswith("__MACOSX/"):
                continue
            frame = pd.read_csv(io.BytesIO(bundle.read(name)), na_values=["-", ""])
            frame["timestamp"] = pd.to_datetime(frame.Timestamp, format="%Y.%m.%d_%H.%M.%S", errors="raise")
            # For duplicate seconds, keep the last recorded observation.
            frame = frame.sort_values("timestamp", kind="stable").drop_duplicates("timestamp", keep="last")
            for column in FEATURES[:6]:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
            frame.loc[frame.RSRP < -150, "RSRP"] = np.nan
            frame.loc[~frame.CQI.between(0, 15), "CQI"] = np.nan
            frame.loc[frame.DL_bitrate < 0, "DL_bitrate"] = np.nan
            frame["DL_bitrate"] /= 1000.0
            frame["is_5g"] = frame.NetworkMode.astype(str).str.upper().eq("5G").astype(float)
            frame["is_downloading"] = frame.State.eq("D").astype(float)
            sessions[name] = frame.reset_index(drop=True)
    if len(sessions) < 6:
        raise ValueError("At least six download sessions are required.")
    return sessions


def split_sessions(names, seed=42):
    names = np.array(sorted(names))
    if len(names) < 6:
        raise ValueError("Too few sessions for three disjoint partitions.")
    np.random.default_rng(seed).shuffle(names)
    n_train, n_val = int(len(names) * .70), max(1, int(len(names) * .15))
    return {"train": names[:n_train].tolist(), "validation": names[n_train:n_train+n_val].tolist(),
            "test": names[n_train+n_val:].tolist()}


def windows(frame, history=10):
    if history < 1:
        raise ValueError("history must be positive")
    x, y, rows = [], [], []
    for target in range(history, len(frame)):
        chunk = frame.iloc[target-history:target+1]
        # Issue a prediction when the CURRENT connection is 5G and downloading is active.
        # Do not inspect the future network mode: fallbacks remain in the targets.
        current = chunk.iloc[-2]
        if current.is_5g != 1 or current.is_downloading != 1:
            continue
        if not chunk.timestamp.diff().iloc[1:].eq(pd.Timedelta(seconds=1)).all():
            continue
        value = chunk.iloc[-1].DL_bitrate
        if not np.isfinite(value):
            continue
        x.append(chunk.iloc[:-1][FEATURES].to_numpy(dtype=np.float32).reshape(-1))
        y.append(value)
        rows.append({"input_end": str(current.timestamp), "target_time": str(chunk.iloc[-1].timestamp)})
    return np.asarray(x, dtype=np.float32).reshape(-1, history*len(FEATURES)), np.asarray(y, dtype=np.float32), rows


def prepare(archive, output, history=10, seed=42):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use an empty preparation directory.")
    sessions = load_sessions(archive)
    splits = split_sessions(sessions, seed)
    arrays, manifest = {}, []
    for split, names in splits.items():
        xs, ys = [], []
        for name in names:
            x, y, rows = windows(sessions[name], history)
            xs.append(x); ys.append(y)
            manifest.extend(dict(session=name, split=split, **row) for row in rows)
        arrays[split] = (np.concatenate(xs), np.concatenate(ys))
        if not len(arrays[split][1]):
            raise ValueError(f"Partition {split} has no valid windows.")
    # Fit all preprocessing parameters using training data only.
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    x_train, y_train = arrays["train"]
    scaler.fit(imputer.fit_transform(x_train))
    output.mkdir(parents=True, exist_ok=True)
    for split, (x, y) in arrays.items():
        np.savez_compressed(output/f"{split}.npz", x=scaler.transform(imputer.transform(x)).astype("float32"),
                            y=y, persistence=np.nan_to_num(x[:, -len(FEATURES)], nan=float(np.median(y_train))))
    pd.DataFrame(manifest).to_csv(output/"windows.csv", index=False)
    metadata = {"source_url": URL, "archive_sha256": SHA256, "split_seed": seed, "history": history,
                "features": FEATURES, "sessions": splits, "counts": {k: len(v[1]) for k,v in arrays.items()},
                "target_mean": float(y_train.mean()), "target_std": float(max(y_train.std(), 1e-6)),
                "imputer_statistics": imputer.statistics_.tolist(), "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist()}
    (output/"metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"counts": metadata["counts"], "sessions": {k: len(v) for k,v in splits.items()}}, indent=2))
