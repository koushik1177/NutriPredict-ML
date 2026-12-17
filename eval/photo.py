"""Evaluate the bundled classifier on verified held-out-source images."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from sklearn.metrics import f1_score
from photo_recognition import classify, load_classifier

HERE = Path(__file__).resolve().parent
# Frozen correspondence between benchmark classes and English classifier labels.
ALIASES = {
    "burger": {
        "hamburger",
        "cheeseburger",
        "veggie burger",
        "buffalo burger",
        "chili burger",
    },
    "pizza": {
        "chicago-style pizza",
        "st. louis-style pizza",
        "new york-style pizza",
        "new haven-style pizza",
        "california-style pizza",
        "detroit-style pizza",
        "quad city-style pizza",
        "neapolitan pizza",
    },
    "beignets": {"beignet"},
    "pancakes": {"pancake"},
    "crab cakes": {"crab cake"},
    "cup cakes": {"cupcake"},
    "spring rolls": {"spring roll"},
    "pakode": {"pakora"},
    "kaathi rolls": {"kati roll"},
    "paani puri": {"panipuri", "pani puri"},
    "oysters": {"oysters rockefeller", "oysters bienville", "oysters en brochette"},
    "ravioli": {"toasted ravioli"},
}


def normalized(label):
    label = label.lower().replace("_", " ").strip()
    return next((key for key, values in ALIASES.items() if label in values), label)


def fetch(record, dest):
    query = urlencode(
        dict(
            dataset=record["dataset"],
            config="default",
            split=record["split"],
            offset=record["row"],
            length=1,
        )
    )
    with urlopen(
        "https://datasets-server.huggingface.co/rows?" + query, timeout=30
    ) as stream:
        data = json.load(stream)
    row = data["rows"][0]
    assert (
        row["row_idx"] == record["row"]
        and data["features"][1]["type"]["names"][row["row"]["label"]] == record["class"]
    )
    with urlopen(row["row"]["image"]["src"], timeout=40) as stream:
        raw = stream.read()
    if sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("Source bytes changed")
    dest.write_bytes(raw)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fetch", action="store_true")
    opts = parser.parse_args()
    rows = json.loads((HERE / "photos.json").read_text())
    opts.folder.mkdir(exist_ok=True, parents=True)
    labels = {normalized(x) for x in load_classifier()[1]}
    results = []
    for row in rows:
        p = opts.folder / row["file"]
        if opts.fetch and not p.exists():
            fetch(row, p)
        raw = p.read_bytes()
        if sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(p)
        true = normalized(row["class"])
        result = classify(raw, [])
        det = result["scenePrediction"]
        preds = [normalized(x) for x in det["topLabels"]]
        results.append(
            dict(
                dataset=row["dataset"],
                file=row["file"],
                truth=true,
                top5=preds,
                review=det["uncertain"],
                auto_regions=len(result["detections"]),
                first_region=normalized(result["detections"][0]["label"] or ""),
                supported=true in labels,
            )
        )
    lines = [
        "# Photo recognition evaluation",
        "",
        "Google AIY Food V1; whole-image prediction using the original, mirrored, and center-cropped views. Regional component predictions are evaluated separately in the release report. The Indian-food benchmark uses up to four images per class from the first 100 test rows. Food-101 uses four consecutive validation rows at each of 14 fixed offsets. The manifest pins labels, row IDs and file hashes. The pretrained model was unchanged. Its original training overlap is unknown. Unsupported target classes remain in the main denominator. Top-1 and Top-5 use the frozen English label correspondence in eval/photo.py. Macro F1 averages the represented ground-truth classes. Small class counts and dataset selection limit generalization.",
        "",
        "| Set | Images | Classes | Top-1 | Top-5 | Macro F1 | In vocabulary | Sent for review |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in ["rajistics/indian_food_images", "ethz/food101", "Combined"]:
        subset = [
            r for r in results if dataset == "Combined" or r["dataset"] == dataset
        ]
        n = len(subset)
        truth = [r["truth"] for r in subset]
        pred = [r["top5"][0] for r in subset]
        f1 = f1_score(
            truth, pred, labels=sorted(set(truth)), average="macro", zero_division=0
        )
        lines.append(
            f"| {dataset} | {n} | {len(set(truth))} | {sum(a == b for a, b in zip(truth, pred)) / n:.1%} | {sum(r['truth'] in r['top5'] for r in subset) / n:.1%} | {f1:.3f} | {sum(r['supported'] for r in subset)}/{n} | {sum(r['review'] for r in subset)}/{n} |"
        )
    docs = HERE.parents[1] / "docs"
    text = "\n".join(lines) + "\n"
    (docs / "PHOTO_EVALUATION.md").write_text(text)
    (HERE.parents[1] / "reports/photo-predictions.json").write_text(
        json.dumps(results, indent=1) + "\n"
    )
    print(text)


if __name__ == "__main__":
    main()
