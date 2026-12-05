# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""Attacker-side helpers (no value table needed)."""
import numpy as np
from . import prf
from .prf import U64
from .relation import ctx_ids


def seedspace(stored, ad, seed, col, per_context=True):
    """Unmask the stored shares of a spread column under a guessed seed to the seed-space value s in Z_M."""
    names = ad.names[col]; q = len(names); w = ad.dte[col].bits // q; m = U64((1 << w) - 1)
    rid = stored[ad.row_id].to_numpy().astype(U64)
    rows = ctx_ids(stored[ad.context[col]]) if col in ad.context else rid
    s = np.zeros(len(stored), dtype=U64)
    for j, nme in enumerate(names):
        kj = prf.prf64(seed, "spread", f"{col}|{j}", rows) & m
        s |= ((stored[nme].to_numpy(dtype=U64) - kj) & m) << U64(w * j)
    if per_context and col in ad.context:
        _, first = np.unique(rows, return_index=True); return s, first
    return s, np.arange(len(s))
