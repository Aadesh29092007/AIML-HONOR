import random

from sla_audit.geohash import decode, encode


def test_known_vectors():
    assert encode(57.64911, 10.40744, 11) == "u4pruydqqvj"
    assert encode(42.6, -5.6, 5) == "ezs42"


def test_roundtrip():
    rng = random.Random(0)
    for _ in range(500):
        lat, lon = rng.uniform(-89, 89), rng.uniform(-179, 179)
        la, lo, el, eo = decode(encode(lat, lon, 8))
        assert abs(la - lat) <= el + 1e-12 and abs(lo - lon) <= eo + 1e-12
