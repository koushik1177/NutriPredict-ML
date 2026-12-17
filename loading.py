"""USDA-only nutrition lookup, category-constrained KNN and fitted MiniBatch K-Means."""

from functools import lru_cache
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from build_dataset import MASTER as DATA, COLS, digest, key
from train_models import MODEL, train, FORMAT
from catalogue import Catalogue, product_name

fingerprint = digest(DATA)


def load_models() -> tuple[np.ndarray, np.ndarray, dict]:
    """Load arrays for the current master, retraining on fingerprint mismatch."""
    if MODEL.is_file():
        with np.load(MODEL, allow_pickle=False) as data:
            metrics = json.loads(str(data["report"]))
            if metrics["master_sha256"] == fingerprint and metrics["format"] == FORMAT:
                return data["features"], data["labels"], metrics
    train()
    with np.load(MODEL, allow_pickle=False) as data:
        return data["features"], data["labels"], json.loads(str(data["report"]))


features, cluster_labels, metrics = load_models()
numeric = [*COLS, "sodium_mg", "cholesterol_mg"]
foods = pd.read_csv(
    DATA,
    usecols=["source_row", "name", "brand", "category", "source", *numeric],
    dtype={
        **dict.fromkeys(numeric, "float64"),
        "category": "category",
        "source": "category",
        "source_row": "int32",
    },
    keep_default_na=False,
    na_values={k: [""] for k in numeric},
)
foods["brand"] = foods.brand.astype("category")
catalogue = Catalogue(foods, fingerprint, DATA.parent / ".cache")
group_indices = foods.groupby("category", observed=True).indices
sources = {str(k): int(v) for k, v in foods.source.value_counts().items()}
audit_path = DATA.with_suffix(".audit.json")
audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}
stats = {
    "records": len(foods),
    "sources": sources,
    "families": len(group_indices),
    "master_sha256": fingerprint,
}
if audit.get("master_sha256") == fingerprint:
    stats["cleaning"] = audit["counts"]
    stats["supplement"] = audit.get("supplement", {})


@lru_cache(maxsize=32)
def group_index(family: str) -> tuple[NearestNeighbors, np.ndarray]:
    """Build and cache a neighbor index for a culinary family."""
    ids = group_indices[family]
    return NearestNeighbors(algorithm="kd_tree").fit(features[ids]), ids


COMMON_ALIASES = {
    "panner": "paneer",
    "panir": "paneer",
    "chapatis": "chapati",
    "rotis": "roti",
    "phulka": "roti",
    "daal": "dal",
    "dhal": "dal",
    "biriyani": "biryani",
    "briyani": "biryani",
    "dosai": "dosa",
    "dosas": "dosa",
    "idly": "idli",
    "idlis": "idli",
    "chana": "chole",
    "rajma": "kidney beans",
    "chiken": "chicken",
    "omlet": "omelet",
    "omlette": "omelet",
    "piza": "pizza",
    "sandwhich": "sandwich",
}


def normalize_query(name: str) -> str:
    """Normalize common food-name variants for indexed lookup."""
    return " ".join(COMMON_ALIASES.get(w, w) for w in key(name).split())


def partial_foods(name: str) -> list[str]:
    terms = dict.fromkeys(normalize_query(name).split()[:8])
    ignored = {"and", "with", "of", "the", "grams", "cup", "cups"}
    candidates = []
    for term in terms:
        if len(term) < 3 or term in ignored or term.isdigit():
            continue
        for idx in catalogue.search(term, 2, prefix=False):
            candidate = foods.name.iat[idx]
            if candidate not in candidates:
                candidates.append(candidate)
    return candidates[:8]


def match_food(name: str) -> pd.Series | None:
    """Resolve exact catalogue records before applying spelling correction."""
    exact = catalogue.exact(name)
    if exact is not None:
        return foods.iloc[exact]
    query = normalize_query(name)
    ids = catalogue.search(query, 1, prefix=False)
    if not ids:
        # Preserve description lookup for quantities and common connecting words.
        parts = [
            w
            for w in query.split()
            if not w.isdigit()
            and w not in {"a", "an", "of", "g", "grams", "cup", "cups", "with", "and"}
        ]
        if parts and " ".join(parts) != query:
            ids = catalogue.search(" ".join(parts), 1, prefix=False)
    if not ids:
        correction = catalogue.correct_word(query)
        if correction:
            ids = catalogue.search(correction, 1, prefix=False)
    return foods.iloc[ids[0]] if ids else None
