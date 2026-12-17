"""Small component-level check on real meals. Interpret separately from single-label accuracy."""

import argparse
import json
from pathlib import Path
from photo_recognition import classify

# Visually annotated components in the pinned evaluation images. Sauces with
# uncertain ingredients are omitted. Composite dish names cannot count twice.
GROUPS = {
    "flatbread": {"naan", "flatbread", "garlic naan", "butter naan"},
    "rice": {"rice", "steamed rice", "white rice"},
    "chickpea curry": {"chana masala", "chole", "chickpea curry"},
    "fried bread": {"bhatura", "bhatoora", "puri", "poori"},
    "pork chop": {"pork chop"},
    "fries": {"french fries", "potato wedges", "steak fries"},
    "idli": {"idli"},
    "sambar": {"sambar", "sambhar"},
    "dosa": {"dosa", "masala dosa"},
    "bread roll": {"bread roll", "pav", "bun", "dinner roll"},
    "vegetable curry": {"bhaji", "vegetable curry"},
}
MEALS = {
    "butter_naan_4.jpg": ["flatbread", "rice"],
    "chole_bhature_32.jpg": ["chickpea curry", "fried bread"],
    "chole_bhature_92.jpg": ["chickpea curry", "fried bread"],
    "food101-pork_chop_1500.jpg": ["pork chop", "fries"],
    "idli_17.jpg": ["idli", "sambar"],
    "idli_51.jpg": ["idli", "sambar"],
    "masala_dosa_59.jpg": ["dosa", "sambar"],
    "pav_bhaji_19.jpg": ["bread roll", "vegetable curry"],
}


def main(folder):
    out = []
    for name, expected in MEALS.items():
        ds = classify((folder / name).read_bytes(), [])["detections"]
        labels = {(d["label"] or "").casefold() for d in ds}
        hits = [group for group in expected if labels & GROUPS[group]]
        out.append(
            dict(file=name, expected=expected, predictions=sorted(labels), matched=hits)
        )
    print(json.dumps(out, indent=2))
    print(
        "Components recovered:",
        sum(len(r["matched"]) for r in out),
        "/",
        sum(map(len, MEALS.values())),
    )
    print(
        "Both recovered:",
        sum(len(r["matched"]) == len(r["expected"]) for r in out),
        "/",
        len(out),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
