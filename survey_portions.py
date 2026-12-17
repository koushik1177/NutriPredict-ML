"""Build household reference weights from the pinned USDA survey, for exact dish names."""

import csv
import json
import re
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile
from build_dataset import digest, key
from extend_catalogue import SHA

OUTPUT = Path(__file__).with_name("household_portions.json")


def build(archive):
    if digest(archive) != SHA:
        raise ValueError("Unexpected FNDDS archive")
    with ZipFile(archive) as z:

        def rows(table):
            member = next(n for n in z.namelist() if n.endswith("/" + table + ".csv"))
            return csv.DictReader(TextIOWrapper(z.open(member), encoding="utf-8-sig"))

        dishes = {r["fdc_id"]: key(r["description"]) for r in rows("food")}
        options = {}
        for r in rows("food_portion"):
            desc, grams = r["portion_description"], float(r["gram_weight"] or 0)
            if not 1 <= grams <= 2000 or not desc.startswith("1 "):
                continue
            if re.search(
                r"inch|oz|ounce|gram|tsp|tbsp|tablespoon|teaspoon|lb|pound|quart|ml",
                desc,
                re.I,
            ) and not re.search(r"\(approx", desc):
                continue
            options.setdefault(dishes[r["fdc_id"]], []).append(
                (int(r["seq_num"]), desc, grams, r["fdc_id"])
            )
    result = {}
    for name, choices in options.items():
        _, desc, grams, fid = min(choices)
        result[name] = {"grams": grams, "measure": desc, "fdcId": fid}
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True))
    print("USDA household measures:", len(result))


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]))
