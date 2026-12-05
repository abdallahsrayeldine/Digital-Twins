# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""PRF layer: AES-128 on (x, y) blocks under a key derived from (seed, label, column).

All functions are vectorised over numpy uint64 arrays and give random access,
so row i's mask can be recomputed without generating rows 0..i-1.
"""
import hashlib
import hmac
import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

U64 = np.uint64


def _key(seed: bytes, label: str, col: str) -> bytes:
    return hmac.new(seed, f"{label}|{col}".encode(), hashlib.sha256).digest()[:16]


def prf64(seed: bytes, label: str, col: str, x, y=0) -> np.ndarray:
    """64-bit PRF output for each element of x (uint64) and a scalar or array y."""
    x = np.asarray(x, dtype=U64)
    y = np.broadcast_to(np.asarray(y, dtype=U64), x.shape)
    blocks = np.empty((x.size, 2), dtype="<u8")
    blocks[:, 0] = x.ravel()
    blocks[:, 1] = y.ravel()
    enc = Cipher(algorithms.AES(_key(seed, label, col)), modes.ECB()).encryptor()
    out = np.frombuffer(enc.update(blocks.tobytes()), dtype="<u8").reshape(-1, 2)
    return out[:, 0].astype(U64).reshape(x.shape)


def mask(seed: bytes, col: str, n: int, modulus_bits: int, rid=None) -> np.ndarray:
    """Per-row mask k_i in Z_M, M = 2**modulus_bits, keyed by the stored row id (D9).
    rid defaults to 0..n-1."""
    x = np.arange(n, dtype=U64) if rid is None else np.asarray(rid, dtype=U64)
    k = prf64(seed, "mask", col, x)
    return k & U64((1 << modulus_bits) - 1) if modulus_bits < 64 else k


def rng_for(seed_int: int) -> np.random.Generator:
    """Randomness that is NOT derived from the admin seed (the stored random shares)."""
    return np.random.default_rng(seed_int)
