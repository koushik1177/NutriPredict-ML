"""Compare returned swaps and uniform random peers on a deterministic sample."""

from pathlib import Path
import numpy as np
from loading import foods, catalogue, group_indices, fingerprint
from recommend import alternatives
from scoring import COLS, nutrients


def satisfies(goal, delta):
    c, p, _, _, f = delta
    if goal == "weight_loss":
        return c < 0
    if goal == "muscle_gain":
        return p > 0
    if goal == "weight_gain":
        return c > 0 and p >= 0
    return c <= 0 and min(p, f) >= 0 and max(p, f) > 0


def main():
    rng = np.random.default_rng(42)
    sample = rng.choice(len(foods), 100, replace=False)
    lines = [
        "# Food swap evaluation",
        "",
        f"Catalogue SHA-256 `{fingerprint}`. Seed 42. The same 100 uniformly sampled foods are queried for each goal at 100 g. The random baseline draws up to five other records per food without replacement from its culinary family. Coverage counts queries with any returned food. Constraints are independently recalculated from rounded nutrient measurements. Human preference and clinical outcomes were not measured.",
        "",
        "| Goal | Method | Coverage /100 | Swaps | Goal met | Same family | Δ kcal | Δ protein g | Δ carbs g | Δ fat g | Δ fiber g |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for goal in ("balanced", "weight_loss", "weight_gain", "muscle_gain"):
        groups = {"KNN": [], "Random": []}
        coverage = dict.fromkeys(groups, 0)
        for idx in sample:
            row = foods.iloc[idx]
            refs = [catalogue.exact(x["suggested"]) for x in alternatives(row, goal)]
            pool = group_indices[row.category]
            pool = pool[pool != idx]
            for method, ids in [
                ("KNN", refs),
                ("Random", rng.choice(pool, min(5, len(pool)), replace=False)),
            ]:
                coverage[method] += int(len(ids) > 0)
                base = nutrients(row)
                for i in ids:
                    peer = foods.iloc[i]
                    n = nutrients(peer)
                    d = [round(n[k] - base[k], 1) for k in COLS]
                    groups[method].append(
                        [satisfies(goal, d), peer.category == row.category, *d]
                    )
        for method, rows in groups.items():
            a = np.mean(rows, axis=0)
            lines.append(
                "| "
                + " | ".join(
                    [
                        goal,
                        method,
                        str(coverage[method]),
                        str(len(rows)),
                        f"{100 * a[0]:.1f}%",
                        f"{100 * a[1]:.1f}%",
                        *[f"{v:+.2f}" for v in a[2:]],
                    ]
                )
                + " |"
            )
    text = "\n".join(lines) + "\n"
    print(text)
    (Path(__file__).resolve().parents[2] / "docs/EVALUATION.md").write_text(text)


if __name__ == "__main__":
    main()
