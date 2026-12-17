"""Clean one uploaded USDA export. The SR archive verifies units only; it never supplies foods."""

import argparse
from collections import Counter
import hashlib
import html
import json
import math
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

import pandas as pd

BASE = Path(__file__).resolve().parent
MASTER = BASE / "usda_master.csv"
COLS = ["calories", "protein", "carbs", "fat", "fiber"]
FIELDS = {
    "Energy": "calories",
    "Protein": "protein",
    "Carbohydrate, by difference": "carbs",
    "Total lipid (fat)": "fat",
    "Fiber, total dietary": "fiber",
    "Cholesterol": "cholesterol_mg",
    "Sodium, Na": "sodium_mg",
    "Calcium, Ca": "calcium_mg",
    "Iron, Fe": "iron_mg",
    "Fatty acids, total saturated": "saturated_fat_g",
    "Fatty acids, total trans": "trans_fat_g",
}


def digest(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_text(value):
    return " ".join(
        unicodedata.normalize("NFKC", html.unescape(str(value))).split()
    ).strip(" ,;")


def key(value):
    return " ".join(re.findall(r"[^\W_]+", value.casefold(), re.UNICODE))


# Name-derived culinary families. More specific finished dishes precede their ingredients.
FAMILIES = {
    "seasoning": r"seasonings?|spices?|dry rub|bouillon",
    "sauce": r"sauce|gravy|marinade|ketchup|mustard|pesto|salsa|dressing",
    "soup": r"soup|chowder|bisque|stew",
    "milkshake": r"milkshakes?|smoothies?|(?:protein|nutritional|meal replacement) shakes?",
    "ice cream": r"ice cream|gelato|sorbet|frozen yogurt",
    "dessert": r"cookies?|cakes?|brownies?|cupcakes?|dessert|cheesecake|pudding",
    "candy": r"candy|candies|gummy|gummies|chocolate bar|caramels?",
    "snack": r"chips|crackers?|popcorn|pretzels?",
    "pizza": r"pizzas?",
    "biryani": r"biryani|biriyani",
    "hot dog": r"hot dogs?|frankfurters?",
    "sandwich": r"sandwich(?:es)?|burgers?|hamburgers?|wraps?",
    "curry": r"curr(?:y|ies)|tikka|masala|korma",
    "salad": r"salads?",
    "pasta meal": r"lasagn[ae]|ravioli|macaroni and cheese",
    "cereal": r"cereals?|granola|muesli|oatmeal|porridge",
    "yogurt": r"yogurts?|yoghurt|skyr",
    "pancake": r"pancakes?|waffles?|crepes?|dosa|idli",
    "bread": r"breads?|buns?|bagels?|tortillas?|chapati|naan|roti|muffins?",
    "pasta": r"pasta|macaroni|spaghetti|noodles?|penne|linguine|rotini",
    "rice": r"rice|risotto",
    "potato": r"potato(?:es)?|yams?",
    "beans": r"beans?|lentils?|chickpeas?|peas|edamame|dal",
    "cheese": r"cheese|paneer|cheddar|mozzarella",
    "eggs": r"eggs?|omelet(?:te)?",
    "poultry": r"chicken|turkey|poultry|duck",
    "fish": r"fish|salmon|tuna|cod|tilapia|sardines?|shrimp",
    "meat": r"beef|pork|lamb|sausage|frankfurters?|steak|bacon|ham",
    "fruit": r"apples?|bananas?|berries|peaches|mango|oranges?|grapes?|pineapple|strawberr(?:y|ies)",
    "vegetables": r"broccoli|carrots?|spinach|cauliflower|asparagus|cabbage|kale|peppers?|zucchini|tomatoes",
    "nuts": r"almonds?|peanuts?|pistachios?|cashews?|walnuts?|pecans?",
    "oil": r"oils?|shortening|lard",
    "beverage": r"juice|beverage|soda|lemonade|water|tea|coffee|milk",
}
FAMILY_RE = [
    (family, re.compile(r"\b(?:" + terms + r")\b", re.I))
    for family, terms in FAMILIES.items()
]


def family_of(product):
    for family, pattern in FAMILY_RE:
        if pattern.search(product):
            return family
    words = re.findall(r"[a-z]+", product.lower())
    head = next(
        (
            w
            for w in words
            if w
            not in {
                "organic",
                "fresh",
                "frozen",
                "natural",
                "original",
                "plain",
                "the",
                "with",
                "premium",
            }
        ),
        "",
    )
    return "other/" + head


def sr_energy_units(path):
    with ZipFile(path) as z:

        def read(name, cols):
            return pd.read_csv(
                z.open(next(x for x in z.namelist() if x.endswith("/" + name))),
                usecols=cols,
            )

        names = (
            read("food.csv", ["fdc_id", "description"]).set_index("fdc_id").description
        )
        values = read("food_nutrient.csv", ["fdc_id", "nutrient_id", "amount"])
        values = values[values.nutrient_id.isin([1008, 1062])]
        lookup = {}
        for row in values.itertuples(index=False):
            label = clean_text(names[row.fdc_id]).casefold()
            lookup.setdefault((label, float(row.amount)), set()).add(row.nutrient_id)
        return lookup


# Branded rows have no serving basis/density fields. Exclude recognizably liquid products
# for which the branded 100 mL convention cannot be distinguished from 100 g.
LIQUID = re.compile(
    r"\b(?:juice|milk|drink|beverage|soda|water|smoothie|lemonade|tea|coffee|wine|beer|broth|syrup|oil|vinegar|kefir|kombucha|nectar|creamer)\b",
    re.I,
)
SOLID = re.compile(
    r"\b(?:powder(?:ed)?|dry|instant mix|chips?|cookies?|cakes?|chocolate|bread|cand(?:y|ies)|cheese|beans?|grounds?|tea bags?|ice cream|crackers?|cereal|granola|bars?|packed in|in oil|water packed)\b",
    re.I,
)


def ambiguous_liquid(product):
    head = product.split(",")[0]
    # Distinguish a beverage from an ingredient or packing medium in a named solid food.
    solid_dish = re.search(
        r"\b(?:chicken|tuna|sardines|salmon|pasta|noodles|pizza|nuts|almonds|pickles|oatmeal|tofu|rice cake|biscuit|dough|powder|mix|water chestnuts|milk chocolate)\b",
        head,
        re.I,
    )
    explicit_liquid = re.search(
        r"\b(?:drinks?|beverages?|smoothies?|chocolate milk|kefir|lemonade|soda|nectar|cold brew|iced coffee|iced tea)\b",
        head,
        re.I,
    )
    if explicit_liquid and not re.search(
        r"\b(?:powder|mix|candy|drops|ice cream|bar|cookie)\b", head, re.I
    ):
        return True
    return bool(LIQUID.search(head) and not (solid_dish or SOLID.search(head)))


def build(raw, sr_zip, output=MASTER):
    import csv

    audit = Counter()
    energy_units = sr_energy_units(sr_zip)
    seen = set()
    output = Path(output)
    temp = output.with_suffix(".tmp")
    with (
        open(raw, encoding="utf-8-sig", newline="") as src,
        temp.open("w", encoding="utf-8", newline="") as dst,
    ):
        reader = csv.DictReader(src)
        if set(FIELDS) - set(reader.fieldnames) or not {
            "data_type",
            "food_item",
        } <= set(reader.fieldnames):
            raise ValueError("Unexpected USDA export schema.")
        writer = csv.DictWriter(
            dst,
            fieldnames=[
                "source_row",
                "name",
                "brand",
                "category",
                "source",
                "energy_basis",
                *FIELDS.values(),
            ],
        )
        writer.writeheader()
        for line, r in enumerate(reader, 1):
            audit["input"] += 1
            source = r["data_type"].strip()
            name = clean_text(r["food_item"])
            brand, sep, product = (
                name.partition(" - ") if source == "branded_food" else ("", "", name)
            )
            if not sep:
                brand, product = "", name
            if source == "branded_food" and name.endswith(" -"):
                audit["invalid_name_or_source"] += 1
                continue
            product = clean_text(product).lstrip("-, ").strip()
            if (
                not product
                or not re.search(r"[^\W\d_]", product)
                or key(product) in ("unknown", "none", "na", "n a", "not available")
                or source not in ("sr_legacy_food", "branded_food")
            ):
                audit["invalid_name_or_source"] += 1
                continue
            name = f"{brand} - {product}" if brand else product
            try:
                n = {
                    dest: float(r[col]) if r[col].strip() else None
                    for col, dest in FIELDS.items()
                }
            except (TypeError, ValueError):
                audit["invalid_numeric"] += 1
                continue
            if any(n[c] is None for c in COLS) or any(
                v is not None and (not math.isfinite(v) or v < 0) for v in n.values()
            ):
                audit["invalid_numeric"] += 1
                continue
            e, p, c, f, b = (n[k] for k in COLS)
            if max(p, c, f, b) > 100 or p + c + f > 105 or b > c + 2:
                audit["invalid_macro_mass"] += 1
                continue
            if (
                any((n[k] or 0) > 100000 for k in n if k.endswith("_mg"))
                or (n["sodium_mg"] or 0) > 41000
                or sum(n[k] or 0 for k in ("saturated_fat_g", "trans_fat_g")) > f + 2
            ):
                audit["invalid_secondary_nutrient"] += 1
                continue
            if source == "branded_food" and (
                ambiguous_liquid(product)
                or re.search(r"(?i)(?:per|/)\s*100\s*m[lL]\b", product)
            ):
                audit["unresolved_liquid_basis"] += 1
                continue
            basis = "reported_kcal"
            if source == "sr_legacy_food":
                units = energy_units.get((name.casefold(), e), set())
                if 1008 not in units and 1062 not in units:
                    audit["unresolved_sr_energy"] += 1
                    continue
                if 1008 not in units:
                    n["calories"] = round(e / 4.184, 3)
                    basis = "verified_kJ_to_kcal"
            # A broad plausibility interval allows label rounding and low-energy fibre.
            # A mismatch is rejected; energy is never recomputed from macros.
            e = n["calories"]
            low = 4 * p + 9 * f + 2 * max(0, c - b)
            high = 4 * p + 9 * f + 4 * c
            if e > 910 or (
                source == "branded_food"
                and (e + max(12, 0.23 * low) < low or e > high + max(35, 0.30 * high))
            ):
                audit["invalid_or_unresolved_energy"] += 1
                continue
            norm = key(name)
            if norm in seen:
                audit["duplicate_name"] += 1
                continue
            seen.add(norm)
            writer.writerow(
                dict(
                    source_row=line,
                    name=name,
                    brand=brand,
                    category=family_of(product),
                    source=source,
                    energy_basis=basis,
                    **n,
                )
            )
            audit["retained"] += 1
            audit[basis] += 1
    temp.replace(output)
    report = {
        "input_file": Path(raw).name,
        "input_sha256": digest(raw),
        "master_sha256": digest(output),
        "sr_unit_reference_sha256": digest(sr_zip),
        "counts": dict(audit),
    }
    output.with_suffix(".audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw")
    parser.add_argument("sr_unit_reference")
    parser.add_argument("--out", default=MASTER)
    args = parser.parse_args()
    print(json.dumps(build(args.raw, args.sr_unit_reference, args.out), indent=2))
