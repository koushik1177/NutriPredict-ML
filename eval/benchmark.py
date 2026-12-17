"""Measure local end-to-end latency through the frontend proxy and process RSS."""

import sys, time, resource, platform, statistics, uuid, os, json
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler
from urllib.parse import urlencode

t0 = time.perf_counter()
from loading import foods

loaded = time.perf_counter() - t0
from photo_recognition import load_classifier

t0 = time.perf_counter()
load_classifier()
photo_load = time.perf_counter() - t0
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
    1024**2 if sys.platform == "darwin" else 1024
)
api = build_opener(ProxyHandler({}))
base = os.getenv("APP_URL", "http://127.0.0.1:3000") + "/api"
headers = {"Content-Type": "application/json"}


def call(path, data=None):
    req = Request(
        base + path,
        headers=headers,
        data=None if data is None else json.dumps(data).encode(),
    )
    with api.open(req, timeout=60) as r:
        return json.load(r)


token = call(
    "/auth/register",
    {
        "name": "Bench",
        "email": uuid.uuid4().hex + "@example.test",
        "password": uuid.uuid4().hex,
    },
)["token"]
headers["Authorization"] = "Bearer " + token
names = foods.sample(30, random_state=42).name.tolist()
jobs = [
    (
        "Food search (distinct)",
        lambda n: call("/ai/photo-foods?" + urlencode({"q": n, "limit": 8})),
        names,
    ),
    (
        "Food search (warm repeat)",
        lambda n: call("/ai/photo-foods?q=rice&limit=8"),
        ["rice"] * 30,
    ),
    ("KNN alternatives", lambda n: call("/ai/food-swaps", {"foodItem": n}), names),
    (
        "Meal analysis",
        lambda n: call("/ai/analyze-meal-text", {"mealDescription": n}),
        names,
    ),
    (
        "7-day plan",
        lambda _: call("/ai/generate-meal-plan", {"duration": 7}),
        [None] * 10,
    ),
]
lines = [
    "# Local performance",
    "",
    f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, {len(foods):,} records. One sequential client through the web proxy. The index already existed. These timings describe this machine and workload.",
    "",
    f"Nutrition module load {loaded:.3f} s. Photo model allocation {photo_load:.3f} s. Peak ML probe process RSS after both loads {rss:.1f} MiB. This excludes Node and browser memory.",
    "",
    "| Request | n | Median ms | p95 ms |",
    "|---|---:|---:|---:|",
]
for label, fn, inputs in jobs:
    samples = []
    for item in inputs:
        t = time.perf_counter()
        fn(item)
        samples.append((time.perf_counter() - t) * 1000)
    lines.append(
        f"| {label} | {len(samples)} | {statistics.median(samples):.2f} | {statistics.quantiles(samples, n=100, method='inclusive')[94]:.2f} |"
    )
text = "\n".join(lines) + "\n"
print(text)
(Path(__file__).resolve().parents[2] / "docs/BENCHMARKS.md").write_text(text)
