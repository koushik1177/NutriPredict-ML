"""Append screened Indian dishes from USDA's unit-labelled FNDDS export.

Usage after building the original USDA master: python extend_catalogue.py RELEASE.zip
"""

import csv
from io import TextIOWrapper
import json
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
from build_dataset import MASTER, key, family_of, digest
from data_validation import validate_foods
import pandas as pd

RELEASE = "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_survey_food_csv_2024-10-31.zip"
SHA = "5ccc25ec2777a8982fbb61378a42f415316173eb11e48c9a8ba4cb19f5a4f29c"
DISH = re.compile(
    r"\b(indian|naan|biryani|paneer|chappatti|chapati|roti|dosa|idli|samosa|tikka|korma|dal|dhal|tandoori|paratha|pakora|bhaji|sambar|papad|puri|chutney|ghee|lentil curry|chicken curry|fish curry|beef curry|vegetable curry)\b",
    re.I,
)
NUTRIENTS = {
    "calories": ("1008", "KCAL"),
    "protein": ("1003", "G"),
    "carbs": ("1005", "G"),
    "fat": ("1004", "G"),
    "fiber": ("1079", "G"),
    "cholesterol_mg": ("1253", "MG"),
    "sodium_mg": ("1093", "MG"),
    "calcium_mg": ("1087", "MG"),
    "iron_mg": ("1089", "MG"),
    "saturated_fat_g": ("1258", "G"),
    "trans_fat_g": ("1257", "G"),
}


def extend(archive: Path) -> None:
    if digest(archive) != SHA:
        raise ValueError("Unexpected USDA release fingerprint")
    auditfile = MASTER.with_suffix(".audit.json")
    audit = json.loads(auditfile.read_text())
    if digest(MASTER) != audit["master_sha256"]:
        raise ValueError("Master differs from audit")
    if audit.get("supplement", {}).get("selection_version") == 2:
        print("Survey supplement already applied")
        return

    def table(z, name):
        path = next(n for n in z.namelist() if n.endswith("/" + name + ".csv"))
        yield from csv.DictReader(TextIOWrapper(z.open(path), encoding="utf-8-sig"))

    with ZipFile(archive) as z:
        dictionary = {r["id"]: r for r in table(z, "nutrient")}
        units = {i: r["unit_name"].upper() for i, r in dictionary.items()}
        for id_, unit in NUTRIENTS.values():
            if units[id_] != unit:
                raise ValueError(f"Unexpected unit for {id_}")
        dishes = {
            r["fdc_id"]: r["description"]
            for r in table(z, "food")
            if DISH.search(r["description"])
        }
        values = {i: {} for i in dishes}
        # This pinned survey release encodes nutrient_nbr in food_nutrient.nutrient_id.
        ids = {dictionary[v[0]]["nutrient_nbr"]: k for k, v in NUTRIENTS.items()}
        for r in table(z, "food_nutrient"):
            if r["fdc_id"] in dishes and r["nutrient_id"] in ids:
                values[r["fdc_id"]][ids[r["nutrient_id"]]] = float(r["amount"])
    base = pd.read_csv(MASTER, usecols=["name", "source_row"])
    names = set(base.name.map(key))
    existing = set(base.source_row)
    added = []
    for id_, name in dishes.items():
        if key(name) in names:
            continue
        if int(id_) in existing:
            raise ValueError("Source key collision")
        record = {
            "source_row": int(id_),
            "name": name,
            "brand": "",
            "source": "survey_fndds_food",
            "category": family_of(name),
            "energy_basis": "reported_kcal",
            **values[id_],
        }
        validate_foods(pd.DataFrame([record]))
        added.append(record)
        names.add(key(name))
    previous = audit["master_sha256"]
    with MASTER.open() as original:
        columns = next(csv.reader(original))
    previous_ids = audit.get("supplement", {}).get("fdc_ids", [])
    with NamedTemporaryFile(dir=MASTER.parent, delete=False) as tmp:
        with MASTER.open("rb") as stream:
            shutil.copyfileobj(stream, tmp)
    staged = Path(tmp.name)
    try:
        with staged.open("a", newline="") as stream:
            csv.DictWriter(stream, fieldnames=columns).writerows(added)
        validate_foods(pd.read_csv(staged))
        audit["supplement"] = {
            "url": RELEASE,
            "archive_sha256": SHA,
            "base_master_sha256": audit.get("supplement", {}).get("base_master_sha256", previous),
            "selection_version": 2,
            "source": "survey_fndds_food",
            "record_count": len(added) + len(previous_ids),
            "fdc_ids": previous_ids + [r["source_row"] for r in added],
        }
        audit["master_sha256"] = digest(staged)
        staged.replace(MASTER)
        auditfile.write_text(json.dumps(audit, indent=2) + "\n")
    finally:
        staged.unlink(missing_ok=True)
    print(
        f"Preserved {len(base)} original rows. Added {len(added)} verified USDA survey records."
    )


if __name__ == "__main__":
    import sys

    extend(Path(sys.argv[1]))
