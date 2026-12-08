"""Deterministic benchmark for sec19-consistency-staleness-avail.

Runs one freshness workload at the chosen data scale, prints the verdict
quality and the planner size, and compares both with the acceptance thresholds.
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sec19_consistency_staleness_avail as mod

QUALITY_MIN = 0.86
SIZE_MAX = 640
BUDGET_MS = 200

SCENES = {
    "small": {"keys": 48, "obs": 8},
    "large": {"keys": 220, "obs": 8},
}


def make_workload(seed, keys=220, obs=8, low=20.0, high=420.0, jitter=0.22, queries=70):
    rnd = random.Random(seed)
    samples = []
    worst = {}
    for key in range(keys):
        centre = rnd.uniform(low, high)
        for _ in range(obs):
            lag = int(max(1, rnd.gauss(centre, centre * jitter + 4.0)))
            samples.append((key, lag))
            if lag > worst.get(key, -1):
                worst[key] = lag
    rnd.shuffle(samples)
    qs = [rnd.randrange(keys) for _ in range(queries)]
    truth = [1 if worst.get(key, 0) > BUDGET_MS else 0 for key in qs]
    return {"samples": samples, "queries": qs, "truth": truth}


def quality_of(preds, truth):
    tp = sum(1 for pred, want in zip(preds, truth) if pred and want)
    tn = sum(1 for pred, want in zip(preds, truth) if not pred and not want)
    fp = sum(1 for pred, want in zip(preds, truth) if pred and not want)
    fn = sum(1 for pred, want in zip(preds, truth) if not pred and want)
    hit = tp / (tp + fn) if tp + fn else 1.0
    spare = tn / (tn + fp) if tn + fp else 1.0
    return 0.5 * hit + 0.5 * spare


def check_preds(preds, workload):
    assert len(preds) == len(workload["queries"]), "answer count must match query count"
    for value in preds:
        assert value in (0, 1), "verdict must be 0 or 1"


def run(scale, seed):
    workload = make_workload(seed, **SCENES[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    size = len(data)
    passed = quality >= QUALITY_MIN and size <= SIZE_MAX
    print("scale=%-5s quality=%.4f (min %.2f) size=%d bytes (max %d) pass=%s"
          % (scale, quality, QUALITY_MIN, size, SIZE_MAX, passed))
    return passed


def main():
    parser = argparse.ArgumentParser(description="run the deterministic benchmark")
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    results = [run(scale, args.seed) for scale in scales]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())