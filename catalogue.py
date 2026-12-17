"""Disk-backed text index, separate from the application's SQLite database."""

from functools import lru_cache
import re
import sqlite3
from tempfile import NamedTemporaryFile
import threading
from pathlib import Path
from build_dataset import key


def product_name(name, brand):
    return name.split(" - ", 1)[-1] if brand else name


class Catalogue:
    def __init__(self, foods, digest, directory):
        self.foods = foods
        self.local = threading.local()
        folder = Path(directory)
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"search-v2-{digest}.sqlite"
        if self.path.is_file():
            return
        with NamedTemporaryFile(dir=folder, delete=False) as f:
            temp = Path(f.name)
        try:
            db = sqlite3.connect(temp)
            try:
                db.executescript("""
                    PRAGMA journal_mode=OFF;
                    PRAGMA synchronous=OFF;
                    CREATE TABLE ref (id INTEGER PRIMARY KEY, name TEXT UNIQUE, product TEXT, head TEXT, generic INTEGER);
                    CREATE VIRTUAL TABLE legacy USING fts5(words,content='',prefix='2 3');
                    CREATE VIRTUAL TABLE branded USING fts5(words,content='',prefix='2 3');
                    CREATE VIRTUAL TABLE words USING fts5vocab(branded,'row');
                """)
                for start in range(0, len(foods), 4096):
                    batch = []
                    tokens = {0: [], 1: []}
                    for idx, r in enumerate(
                        foods.iloc[start : start + 4096].itertuples(), start + 1
                    ):
                        name = key(r.name)
                        product = product_name(r.name, r.brand)
                        generic = int(
                            r.source in {"sr_legacy_food", "survey_fndds_food"}
                        )
                        batch.append(
                            (
                                idx,
                                name,
                                key(product),
                                key(product.split(",")[0]),
                                generic,
                            )
                        )
                        tokens[generic].append((idx, name))
                    db.executemany("INSERT INTO ref VALUES(?,?,?,?,?)", batch)
                    for table, values in [
                        ("legacy", tokens[1]),
                        ("branded", tokens[0]),
                    ]:
                        db.executemany(
                            f"INSERT INTO {table}(rowid,words) VALUES(?,?)", values
                        )
                db.executescript(
                    "CREATE INDEX by_product ON ref(product); CREATE INDEX by_head ON ref(head,generic);"
                )
                db.commit()
            finally:
                db.close()
            temp.replace(self.path)
        finally:
            temp.unlink(missing_ok=True)

    def db(self):
        if not hasattr(self.local, "db"):
            self.local.db = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
        return self.local.db

    @lru_cache(maxsize=4096)
    def exact(self, name):
        row = (
            self.db()
            .execute("SELECT id FROM ref WHERE name=?", (key(name),))
            .fetchone()
        )
        return row[0] - 1 if row else None

    def photo_match(self, name):
        norm = key(name)
        idx = self.exact(name)
        if idx is not None:
            return idx
        rows = (
            self.db()
            .execute("SELECT id FROM ref WHERE head=? AND generic=1 LIMIT 2", (norm,))
            .fetchall()
        )
        if len(rows) == 1:
            return rows[0][0] - 1
        return None

    def photo_product(self, label):
        """Find a named product for a conditional estimate without matching ingredients."""
        name = key(label)
        words = set(name.split())
        # A branded entry may repeat flavour words after a comma. Reject suffixes
        # introducing another ingredient, preparation or product type.
        for idx, product in self.db().execute(
            "SELECT id, product FROM ref WHERE head=? AND generic=0 "
            "ORDER BY (product=?) DESC, length(product), id",
            (name, name),
        ):
            if set(product.split()) <= words:
                return idx - 1
        return None

    @lru_cache(maxsize=256)
    def correct_word(self, word):
        import difflib

        if len(word) < 5 or " " in word:
            return None
        prefix = word[:2]
        words = self.db().execute(
            "SELECT term FROM words WHERE term>=? AND term<? AND doc>=2 ORDER BY doc DESC LIMIT 512",
            (prefix, prefix + "\uffff"),
        )
        matches = difflib.get_close_matches(
            word, (r[0] for r in words), n=1, cutoff=0.84
        )
        return matches[0] if matches else None

    @lru_cache(maxsize=1024)
    def search(self, query, limit=25, prefix=True):
        norm = key(query)
        terms = norm.split()[:16]
        if not terms:
            return ()
        exact = self.exact(query)
        ids = [] if exact is None else [exact]
        db = self.db()
        candidates = set()
        candidates.update(
            r[0] - 1
            for r in db.execute("SELECT id FROM ref WHERE product=? LIMIT 60", (norm,))
        )
        # Complete words first so "roti" cannot be interpreted as "rotisserie".
        expr = " AND ".join('"' + w + '"' for w in terms)
        for table in ("legacy", "branded"):
            candidates.update(
                r[0] - 1
                for r in db.execute(
                    f"SELECT rowid FROM {table} WHERE {table} MATCH ? LIMIT 180",
                    (expr,),
                )
            )
            if prefix and len(candidates) < limit * 3:
                candidates.update(
                    r[0] - 1
                    for r in db.execute(
                        f"SELECT rowid FROM {table} WHERE {table} MATCH ? LIMIT 100",
                        (expr + "*",),
                    )
                )
        ranked = []
        for idx in candidates:
            name = self.foods.name.iat[idx]
            brand = self.foods.brand.iat[idx]
            product = key(product_name(name, brand))
            words = set(product.split())
            full = all(w in words for w in terms)
            family = str(self.foods.category.iat[idx])
            # Exact dish words outrank incidental ingredients, and recipes outrank seasoning mixes.
            priority = (
                product != norm,
                words != set(terms),
                not full,
                family not in terms,
                bool(
                    re.search(r"\b(sauce|seasoning|spices?|mix|flavored)\b", product)
                    and family not in terms
                ),
                not product.startswith(terms[0] + " "),
                bool(brand),
                len(product),
                idx,
            )
            ranked.append((priority, idx, product, brand))
        seen_product = set()
        brand_counts = {}
        if exact is not None:
            name = self.foods.name.iat[exact]
            brand = self.foods.brand.iat[exact]
            seen_product.add(key(product_name(name, brand)))
            brand_counts[brand] = 1
        for _, idx, product, brand in sorted(ranked):
            if (
                idx in ids
                or product in seen_product
                or (brand and brand_counts.get(brand, 0) >= 2)
            ):
                continue
            seen_product.add(product)
            brand_counts[brand] = brand_counts.get(brand, 0) + 1
            ids.append(idx)
            if len(ids) >= limit:
                break
        return tuple(ids[:limit])
