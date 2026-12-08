"""Geohash encoding: pure-Python reference + native Spark SQL column expression."""
from __future__ import annotations

BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"
_DECODE = {c: i for i, c in enumerate(BASE32)}


def encode(lat: float, lon: float, precision: int = 7) -> str:
    """Standard geohash (Niemeyer) by interval bisection."""
    lat_lo, lat_hi, lon_lo, lon_hi = -90.0, 90.0, -180.0, 180.0
    bits, bit, ch, even, out = (16, 8, 4, 2, 1), 0, 0, True, []
    while len(out) < precision:
        if even:
            mid = (lon_lo + lon_hi) / 2
            if lon >= mid:
                ch |= bits[bit]; lon_lo = mid
            else:
                lon_hi = mid
        else:
            mid = (lat_lo + lat_hi) / 2
            if lat >= mid:
                ch |= bits[bit]; lat_lo = mid
            else:
                lat_hi = mid
        even = not even
        if bit < 4:
            bit += 1
        else:
            out.append(BASE32[ch]); bit, ch = 0, 0
    return "".join(out)


def decode(gh: str) -> tuple[float, float, float, float]:
    """Return (lat, lon, lat_err, lon_err) of the cell centre."""
    lat_lo, lat_hi, lon_lo, lon_hi, even = -90.0, 90.0, -180.0, 180.0, True
    for c in gh:
        v = _DECODE[c]
        for mask in (16, 8, 4, 2, 1):
            if even:
                mid = (lon_lo + lon_hi) / 2
                if v & mask: lon_lo = mid
                else: lon_hi = mid
            else:
                mid = (lat_lo + lat_hi) / 2
                if v & mask: lat_lo = mid
                else: lat_hi = mid
            even = not even
    return (lat_lo + lat_hi) / 2, (lon_lo + lon_hi) / 2, (lat_hi - lat_lo) / 2, (lon_hi - lon_lo) / 2


def geohash_sql(lat: str, lon: str, precision: int = 7) -> str:
    """Spark SQL expression string computing a geohash entirely in the JVM.

    Quantise lon/lat to integers with ceil(5p/2) / floor(5p/2) bits, interleave
    the bits (lon on even positions, MSB first) and map each 5-bit group to the
    base-32 alphabet with ``substring``.
    """
    if not 1 <= precision <= 12:
        raise ValueError("precision must be in 1..12")
    total = 5 * precision
    lon_bits, lat_bits = (total + 1) // 2, total // 2
    lon_q = f"least(cast(floor(({lon} + 180D) / 360D * {2 ** lon_bits}D) as bigint), {2 ** lon_bits - 1}L)"
    lat_q = f"least(cast(floor(({lat} + 90D) / 180D * {2 ** lat_bits}D) as bigint), {2 ** lat_bits - 1}L)"
    terms = []
    for j in range(total):
        src, k = (lon_q, lon_bits - 1 - j // 2) if j % 2 == 0 else (lat_q, lat_bits - 1 - j // 2)
        terms.append(f"shiftleft(shiftright({src}, {k}) & 1L, {total - 1 - j})")
    code = " | ".join(terms)
    chars = [f"substring('{BASE32}', cast((shiftright(_c, {5 * (precision - 1 - i)}) & 31L) + 1 as int), 1)"
             for i in range(precision)]
    # bind the interleaved code once with a lambda-free trick: transform over a 1-element array
    return f"element_at(transform(array({code}), _c -> concat({', '.join(chars)})), 1)"


def geohash_col(lat: str = "lat", lon: str = "lon", precision: int = 7):
    from pyspark.sql import functions as F
    return F.expr(geohash_sql(lat, lon, precision))
