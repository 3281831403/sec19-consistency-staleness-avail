"""Public acceptance tests for sec19-consistency-staleness-avail.

Every test builds its own deterministic workload, fits the planner, serializes
it, restores it and scores through the restored copy. Functional checks run
first; the two objectives are then asserted together: the verdict quality and
the serialized planner size.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sec19_consistency_staleness_avail as mod

QUALITY_MIN = 0.86
SIZE_MAX = 640
BUDGET_MS = 200


def make_workload(seed, keys=220, obs=8, low=20.0, high=420.0, jitter=0.22, repeat=1,
                  profile="uniform", queries=70):
    rnd = random.Random(seed)
    samples = []
    worst = {}
    for key in range(keys):
        if profile == "uniform":
            centre = rnd.uniform(low, high)
        elif profile == "skew":
            centre = low + (high - low) * (rnd.random() ** 2.2)
        elif profile == "bimodal":
            centre = rnd.choice([low + 40.0, high - 40.0]) + rnd.uniform(-18.0, 18.0)
        elif profile == "heavy":
            centre = low + rnd.expovariate(1.0 / 110.0)
        else:
            centre = rnd.uniform(low, high)
        for _ in range(obs):
            lag = int(max(1, rnd.gauss(centre, centre * jitter + 4.0)))
            samples.append((key, lag))
            if lag > worst.get(key, -1):
                worst[key] = lag
    rnd.shuffle(samples)
    qs = [rnd.randrange(keys) for _ in range(queries)]
    if repeat > 1:
        qs = qs + qs[:15]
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


def check_functional():
    probe = {"samples": [(0, 640), (1, 12), (2, 320)], "queries": [0, 1, 2, 9],
             "truth": [1, 0, 1, 0]}
    model = mod.fit(probe["samples"])
    preds = mod.score(mod.deserialize(mod.serialize(model)), probe["queries"])
    check_preds(preds, probe)
    assert preds == probe["truth"], f"canonical verdicts wrong: {preds}"


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_balanced_verdicts_uniform():
    check_functional()
    assert_balanced(1901)


def test_skewed_replica_mix():
    check_functional()
    assert_balanced(1902, keys=240, profile="skew")


def test_bimodal_freshness():
    check_functional()
    assert_balanced(1903, keys=200, profile="bimodal")


def test_roundtrip_is_stable_and_deterministic():
    check_functional()
    workload = make_workload(1904, keys=210)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored planner must score identically"
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_heavy_tail_with_repeats():
    check_functional()
    assert_balanced(1905, keys=240, obs=10, profile="heavy", repeat=2)