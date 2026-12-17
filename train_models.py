"""Fit the nutrition scaler, KNN reference space and MiniBatch K-Means from the master."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from build_dataset import MASTER, COLS, digest

MODEL = Path(__file__).with_name("nutrition_models.npz")
SEED = 42
FORMAT = 1


@threadpool_limits.wrap(limits=1)
def train(path=MASTER, output=MODEL):
    from data_validation import validate_foods

    frame = pd.read_csv(path, usecols=["name", "source", "source_row", *COLS])
    validate_foods(frame)
    x = frame[COLS].to_numpy(dtype="float32", copy=True)
    del frame
    if len(x) < 12 or not np.isfinite(x).all():
        raise ValueError("A cleaned master with enough finite foods is required.")
    rng = np.random.default_rng(SEED)
    scaler = StandardScaler().fit(x)
    x = np.ascontiguousarray(scaler.transform(x))
    order = rng.permutation(len(x))
    sample_n = min(2200, len(x) // 4)
    report, selection, fit = np.split(order, [sample_n, sample_n * 2])
    candidates = {}
    pilot = x[fit[:18000]]
    for k in range(3, min(10, len(pilot))):
        candidate = MiniBatchKMeans(
            k, random_state=SEED, n_init=3, batch_size=2048
        ).fit(pilot)
        labels = candidate.predict(x[selection])
        if 1 < len(np.unique(labels)) < len(selection):
            candidates[k] = float(silhouette_score(x[selection], labels))
    best = max(candidates, key=candidates.get)
    cluster = MiniBatchKMeans(best, random_state=SEED, n_init=3, batch_size=4096).fit(
        pilot
    )
    for _ in range(3):
        epoch = rng.permutation(len(x))
        for start in range(0, len(x), 4096):
            cluster.partial_fit(x[epoch[start : start + 4096]])
    labels = cluster.predict(x).astype(np.uint8)
    knn = NearestNeighbors(algorithm="kd_tree", n_neighbors=2).fit(x)
    dist = knn.kneighbors(x[report], return_distance=True)[0][:, 1]
    results = {
        "records": len(x),
        "features": COLS,
        "chosen_k": best,
        "clusters": len(np.unique(labels)),
        "silhouette_score": float(silhouette_score(x[report], labels[report])),
        "davies_bouldin_index": float(davies_bouldin_score(x[report], labels[report])),
        "nearest_neighbor_mean_distance": float(dist.mean()),
        "evaluation_sample": len(report),
        "selection_sample": len(selection),
        "seed": SEED,
        "selection_silhouettes": candidates,
        "cluster_sizes": np.bincount(labels, minlength=best).tolist(),
        "master_sha256": digest(path),
        "format": FORMAT,
    }
    with NamedTemporaryFile(dir=Path(output).parent, suffix=".npz", delete=False) as f:
        temp = Path(f.name)
    try:
        np.savez_compressed(
            temp,
            features=x,
            labels=labels,
            centers=cluster.cluster_centers_,
            mean=scaler.mean_,
            scale=scaler.scale_,
            report=json.dumps(results),
        )
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return results


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
