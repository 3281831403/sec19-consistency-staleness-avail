"""Edge replica freshness planner.

The planner turns per-key lag observations into a binary freshness verdict:
a key whose worst recorded lag crosses ``BUDGET_MS`` must be served from a
strongly consistent read (``1``); otherwise the cheap replica is fine
(``0``).

The original implementation kept a fixed-capacity table of the first 64 keys
and answered every other key as fresh.  That was exact for a few dozen keys
but silently dropped most of the key space once it grew to 200+, which is why
the balanced accuracy collapsed while the serialized size barely moved.

This implementation stores the decision itself rather than full
``(key, lag)`` pairs.  Two canonical wire encodings are supported and the
smaller one is chosen at fit time:

* ``dense`` -- one packed bit per key over the contiguous key-id span
  (``ceil(span / 8)`` bytes, so the size grows as ``keys / 8`` instead of
  ``4 * keys``);
* ``sparse`` -- a varint-encoded sorted list of the stale key ids, used for
  wide or sparse key id spaces.

Any query key absent from the encoded domain resolves to ``0`` (cheap
replica), matching the workload convention for unseen keys.  The format is
deterministic and uses only the Python standard library.
"""

import struct

BUDGET_MS = 200

_MAGIC = b"SLF1"
_ENC_DENSE = 0
_ENC_SPARSE = 1


# ---------------------------------------------------------------------------
# Minimal variable-length integer codec (deterministic, no external deps).
# ---------------------------------------------------------------------------

def _uvar_encode(value):
    """Unsigned LEB128 for a non-negative Python int."""
    if value < 0:
        raise ValueError("unsigned varint cannot encode negative value")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _uvar_decode(data, pos):
    result = 0
    shift = 0
    while True:
        if pos >= len(data):
            raise ValueError("truncated varint")
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7
        if shift > 63:
            raise ValueError("varint too large")


def _svar_encode(value):
    """Signed varint via zigzag mapping, works for arbitrary ints."""
    if value >= 0:
        zigzag = value << 1
    else:
        zigzag = (-value << 1) - 1
    return _uvar_encode(zigzag)


def _svar_decode(data, pos):
    zigzag, pos = _uvar_decode(data, pos)
    if zigzag & 1:
        return -((zigzag >> 1) + 1), pos
    return zigzag >> 1, pos


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

def _worst_lags(samples):
    """Return ``{key: max observed lag}`` in first-seen semantics."""
    worst = {}
    for key, lag in samples:
        key = int(key)
        lag = int(lag)
        previous = worst.get(key)
        if previous is None or lag > previous:
            worst[key] = lag
    return worst


def _dense_size(lo, span):
    # 7-byte fixed prefix + signed lo varint + unsigned span varint + bitmap
    return 7 + len(_svar_encode(lo)) + len(_uvar_encode(span)) + (span + 7) // 8


def _sparse_size(stale):
    # 7-byte fixed prefix + stale count varint + one signed varint per key
    return 7 + len(_uvar_encode(len(stale))) + sum(
        len(_svar_encode(key)) for key in stale
    )


def fit(samples, budget=BUDGET_MS):
    """Build a compact freshness model from ``(key, lag_ms)`` observations."""
    budget = int(budget)
    worst = _worst_lags(samples)
    stale = tuple(sorted(key for key, lag in worst.items() if lag > budget))

    if not worst:
        return {
            "budget": budget,
            "encoding": _ENC_SPARSE,
            "lo": 0,
            "span": 0,
            "bitmap": b"",
            "stale": (),
        }

    lo = min(worst)
    hi = max(worst)
    span = hi - lo + 1

    if _dense_size(lo, span) <= _sparse_size(stale):
        bitmap = bytearray((span + 7) // 8)
        for key in stale:
            index = key - lo
            bitmap[index >> 3] |= 1 << (index & 7)
        return {
            "budget": budget,
            "encoding": _ENC_DENSE,
            "lo": lo,
            "span": span,
            "bitmap": bytes(bitmap),
            "stale": stale,
        }

    return {
        "budget": budget,
        "encoding": _ENC_SPARSE,
        "lo": 0,
        "span": 0,
        "bitmap": b"",
        "stale": stale,
    }


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score(model, queries):
    """Return one binary verdict (``0``/``1``) per query, in query order."""
    encoding = int(model.get("encoding", _ENC_SPARSE))
    if encoding == _ENC_DENSE:
        lo = int(model["lo"])
        span = int(model["span"])
        bitmap = model["bitmap"]
        verdicts = []
        for query in queries:
            index = int(query) - lo
            if 0 <= index < span:
                verdicts.append((bitmap[index >> 3] >> (index & 7)) & 1)
            else:
                # Key outside the encoded observed domain: never observed
                # stale, so the cheap replica is safe.
                verdicts.append(0)
        return verdicts

    stale = {int(key) for key in model.get("stale", ())}
    return [1 if int(query) in stale else 0 for query in queries]


# ---------------------------------------------------------------------------
# Persistence (deterministic binary format)
# ---------------------------------------------------------------------------

def serialize(model):
    """Encode the model to deterministic bytes (the cost metric)."""
    budget = int(model["budget"])
    encoding = int(model.get("encoding", _ENC_SPARSE))
    prefix = struct.pack(">4sBH", _MAGIC, encoding, budget)

    if encoding == _ENC_DENSE:
        lo = int(model["lo"])
        span = int(model["span"])
        bitmap = bytes(model["bitmap"])
        return prefix + _svar_encode(lo) + _uvar_encode(span) + bitmap

    stale = tuple(int(key) for key in model.get("stale", ()))
    payload = [_uvar_encode(len(stale))]
    payload.extend(_svar_encode(key) for key in stale)
    return prefix + b"".join(payload)


def deserialize(data):
    """Decode bytes produced by :func:`serialize` back into a model."""
    data = bytes(data)
    if len(data) < 7 or data[:4] != _MAGIC:
        raise ValueError("unsupported planner format")

    encoding = data[4]
    budget = struct.unpack(">H", data[5:7])[0]
    pos = 7

    if encoding == _ENC_DENSE:
        lo, pos = _svar_decode(data, pos)
        span, pos = _uvar_decode(data, pos)
        if span < 0:
            raise ValueError("invalid dense span")
        bitmap_len = (span + 7) // 8
        bitmap = data[pos:pos + bitmap_len]
        if len(bitmap) != bitmap_len:
            raise ValueError("truncated dense bitmap")
        return {
            "budget": budget,
            "encoding": _ENC_DENSE,
            "lo": lo,
            "span": span,
            "bitmap": bitmap,
            "stale": (),
        }

    if encoding == _ENC_SPARSE:
        count, pos = _uvar_decode(data, pos)
        stale = []
        for _ in range(count):
            key, pos = _svar_decode(data, pos)
            stale.append(key)
        if pos != len(data):
            raise ValueError("trailing bytes in sparse planner")
        return {
            "budget": budget,
            "encoding": _ENC_SPARSE,
            "lo": 0,
            "span": 0,
            "bitmap": b"",
            "stale": tuple(stale),
        }

    raise ValueError("unknown planner encoding: %r" % (encoding,))
