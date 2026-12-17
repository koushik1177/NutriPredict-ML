"""Fixed comparison workload for the local planner."""

import json
import time
import numpy as np
from planner import make_plan


def measure():
    errors, times = [], []
    for goal in ("balanced", "muscle_gain", "weight_loss", "weight_gain"):
        for kcal in (1600, 2000, 2400):
            start = time.perf_counter()
            plan = make_plan(3, goal, ["peanut"], kcal)
            times.append(time.perf_counter() - start)
            for day in plan["dailyPlans"]:
                errors.append(
                    [
                        abs(day["dailyTotals"][name] / target - 1) * 100
                        for name, target in plan["nutrientTargets"].items()
                    ]
                )
    return {
        "days": len(errors),
        "mean_absolute_percent_error": dict(
            zip(("calories", "protein", "carbs", "fat"), np.mean(errors, axis=0))
        ),
        "median_request_ms": 1000 * float(np.median(times)),
    }


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
