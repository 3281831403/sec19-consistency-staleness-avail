"""Edge replica freshness tracker (initial implementation).

The tracker keeps a bounded window of the first keys it observes, together with
the worst lag recorded for each of them. Small key sets fit inside the window
and are answered exactly; larger key sets leave most keys outside it.
"""

import struct

BUDGET_MS = 200
_CAPACITY = 64
_MAGIC = b"SL1"


def fit(samples):
    worst = {}
    order = []
    for key, lag in samples:
        key = int(key)
        lag = int(lag)
        if key in worst:
            if lag > worst[key]:
                worst[key] = lag
        elif len(order) < _CAPACITY:
            worst[key] = lag
            order.append(key)
    return {"budget": BUDGET_MS, "keys": order, "lags": [worst[key] for key in order]}


def score(model, queries):
    table = dict(zip(model["keys"], model["lags"]))
    budget = model["budget"]
    out = []
    for query in queries:
        lag = table.get(int(query))
        out.append(1 if lag is not None and lag > budget else 0)
    return out


def serialize(model):
    parts = [_MAGIC, struct.pack(">HH", int(model["budget"]), len(model["keys"]))]
    for key, lag in zip(model["keys"], model["lags"]):
        parts.append(struct.pack(">HH", key, lag))
    return b"".join(parts)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported planner format")
    budget, count = struct.unpack(">HH", data[3:7])
    keys = []
    lags = []
    offset = 7
    for _ in range(count):
        key, lag = struct.unpack(">HH", data[offset:offset + 4])
        keys.append(key)
        lags.append(lag)
        offset += 4
    return {"budget": budget, "keys": keys, "lags": lags}