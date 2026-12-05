# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""Splitting families. All arithmetic is mod M = 2**bits on uint64 arrays."""
import numpy as np
import pandas as pd
from . import prf
from .prf import U64


def _m(bits):
    return U64((1 << bits) - 1) if bits < 64 else None


def _mod(a, bits):
    return a & _m(bits) if bits < 64 else a


# ---------------- storage-only family (with DTE, honey behaviour) -------------
def so_split(values, seed, col, dte, rng, rid=None):
    s = dte.encode(values, rng)                          # seed-space value in Z_M
    k = prf.mask(seed, col, len(s), dte.bits, rid)
    r = (rng.integers(0, dte.M, size=len(s), dtype=np.int64)).astype(U64)
    c2 = _mod(s + k - r, dte.bits)                       # uint64 wraparound is mod 2**64
    return r, c2


def so_reconstruct(c1, c2, seed, col, dte, rid=None):
    k = prf.mask(seed, col, len(c1), dte.bits, rid)
    s = _mod(c2 + c1 - k, dte.bits)
    return dte.decode(s)


# ---------------- sum family, variant A (no encoder, exact sums) ---------------
def _G(seed, col, idx):
    return prf.prf64(seed, "G", col, np.asarray(idx, dtype=U64))


def sum_split(values, seed, col, rng, bits=64, rid=None):
    n = len(values)
    u = np.asarray(values).astype(np.int64).astype(U64)
    rid = np.arange(n, dtype=U64) if rid is None else np.asarray(rid, dtype=U64)
    k = _G(seed, col, rid + U64(1)) - _G(seed, col, rid)  # telescoping masks over consecutive row ids
    r = np.frombuffer(rng.bytes(8 * n), dtype=np.uint64).copy()
    c2 = u + k - r
    return r, c2


def sum_reconstruct(c1, c2, seed, col, rid=None):
    n = len(c1)
    rid = np.arange(n, dtype=U64) if rid is None else np.asarray(rid, dtype=U64)
    return (c2 + c1 - (_G(seed, col, rid + U64(1)) - _G(seed, col, rid))).astype(np.int64)


def server_range_sum(c1, c2, lo, hi):
    """What the server computes: sum of both stored columns over rows lo..hi-1."""
    return (int(c1[lo:hi].sum(dtype=U64)) + int(c2[lo:hi].sum(dtype=U64))) & ((1 << 64) - 1)


def sum_query(server_value, seed, col, lo, hi):
    """Admin unmasks the server's answer: subtract G(hi) - G(lo)."""
    g = _G(seed, col, np.array([lo, hi]))
    val = (int(server_value) - (int(g[1]) - int(g[0]))) & ((1 << 64) - 1)
    return val - (1 << 64) if val >= (1 << 63) else val


# ---------------- equality family ---------------------------------------------
def eq_split(values, seed, col, dte, rng, buckets=4, rid=None):
    """tag column for equality matching plus the two storage-only share columns.

    Frequency smoothing: each row uses one of `buckets` tags for its value, so the
    most frequent value no longer appears as one tag with the largest count.
    The bucket counts per value are still visible, and that is stated leakage.
    """
    n = len(values)
    r, c2 = so_split(values, seed, col, dte, rng, rid)
    codes = np.searchsorted(dte.values, np.asarray(values)).astype(U64)
    j = prf.prf64(seed, "smooth", col, np.arange(n, dtype=U64) if rid is None else np.asarray(rid, dtype=U64)) % U64(buckets)
    tag = prf.prf64(seed, "tag", col, codes, j) & U64(0xFFFFFFFF)
    return tag, r, c2


def eq_tags_for_value(v, seed, col, dte, buckets=4):
    code = np.searchsorted(dte.values, np.asarray([v])).astype(U64)
    return {int(prf.prf64(seed, "tag", col, code, np.array([j], dtype=U64))[0] & U64(0xFFFFFFFF))
            for j in range(buckets)}


# ---------------- spread variant: the seed-space value is cut into q chunks ------
def spread_split(values, seed, col, dte, rng, q, ctx=None, rid=None):
    """Store q columns; column j holds chunk j of the encoded value, masked by a PRF
    mask of the same width. No random share is stored; each column is a keyed one-time pad
    of its chunk. dte.bits must be divisible by q.
    ctx (optional uint64 array of context ids): the mask and the encoder randomness are
    keyed by the context instead of the row, so rows that share a context (and a value)
    store equal shares, and a wrong seed decodes them to one common value."""
    assert dte.bits % q == 0
    w = dte.bits // q
    m = U64((1 << w) - 1)
    n = len(values)
    if ctx is not None:
        v = np.asarray(values); c = np.asarray(ctx)
        first = pd.Series(v).groupby(c).nunique()
        assert (first == 1).all(), "value must be constant within each context"
    s = dte.encode(values, rng, groups=ctx)
    rows = (np.arange(n, dtype=U64) if rid is None else np.asarray(rid, dtype=U64)) if ctx is None else np.asarray(ctx, dtype=U64)
    cols = []
    for j in range(q):
        sj = (s >> U64(w * j)) & m
        kj = prf.prf64(seed, "spread", f"{col}|{j}", rows) & m
        cols.append((sj + kj) & m)
    return cols


def spread_reconstruct(cols, seed, col, dte, q, ctx=None, rid=None):
    w = dte.bits // q
    m = U64((1 << w) - 1)
    n = len(cols[0])
    rows = (np.arange(n, dtype=U64) if rid is None else np.asarray(rid, dtype=U64)) if ctx is None else np.asarray(ctx, dtype=U64)
    s = np.zeros(n, dtype=U64)
    for j in range(q):
        kj = prf.prf64(seed, "spread", f"{col}|{j}", rows) & m
        s |= ((cols[j] - kj) & m) << U64(w * j)
    return dte.decode(s)
