# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""Whole-relation splitting. Stored columns get ordinary-looking names."""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from . import prf, families as F
from .encoders import DTE, RankDTE, CondRankDTE

NAME_POOL = ["ref_no", "batch_id", "adj_amount", "ts_offset", "code_x", "line_ref",
             "seq_id", "audit_val", "region_ix", "doc_tag", "unit_adj", "cost_ref",
             "ledger_no", "chk_val", "mem_ix", "alloc_ref", "term_code", "cycle_id", "bin_no", "tier_ref", "flag_val", "ext_ref", "pool_id", "slot_no"]


@dataclass
class Admin:
    schema: dict
    dte: dict = field(default_factory=dict)
    names: dict = field(default_factory=dict)
    row_id: str = "row_id"                      # stored row-id column (D9)
    scale: dict = field(default_factory=dict)
    dtype: dict = field(default_factory=dict)
    conditions: dict = field(default_factory=dict)   # column -> list of level tuples (D12)
    context: dict = field(default_factory=dict)   # column -> name of the plaintext context column


def _encode_ints(series, col, scale):
    if scale.get(col, 1) != 1:
        return np.round(series.to_numpy() * scale[col]).astype(np.int64)
    return series.to_numpy().astype(np.int64)


def ctx_ids(series):
    """Stable uint64 id per context value (unkeyed hash; the secrecy comes from the PRF key)."""
    return pd.util.hash_array(series.to_numpy()).astype(np.uint64)


def _keycol(name, store, plain):
    """Conditioning column by name; 'Col:log2' is the log2 bucket of an (earlier decoded or plaintext) numeric column."""
    base, _, tf = name.partition(":")
    arr = np.asarray(store[base]) if base in store else plain[base].to_numpy()
    if tf == "log2": return np.floor(np.log2(np.maximum(np.abs(arr), 1))).astype(np.int64)
    if tf == "lg3": return np.floor(np.log2(np.maximum(np.abs(arr), 1)) / 3).astype(np.int64)             # three-octave buckets
    if tf == "q4": return np.floor(4 * np.log2(np.maximum(np.abs(arr), 1))).astype(np.int64)      # quarter-octave buckets
    return arr


def split_relation(df, schema, seed, rng_seed=None, buckets=4, scale=None, bits=32, context=None, row_id="row_id", dte_kind="exact", conditions=None, min_support=30, min_distinct=2, aux_seed=None, value_order="random"):
    """schema: {column: 'so' | 'eq' | 'sum'}. Returns (stored_df, Admin).
    value_order (D18): "random" (default, D18 adopted) gives every group a secret random value order.
    aux_seed (D17): independent key for the equality and sum families, whose stored columns are seed verifiers (E9c); with it the honey
    seed is not confirmable from those columns. Default None keeps the single-seed behaviour."""
    scale = scale or {}
    # Non-PRF randomness (exact-rank points, secret value order, random shares, column names). Production use: rng_seed=None draws 128 bits of OS entropy
    # that are never stored. An int rng_seed is TEST MODE (reproducible experiments); a small int can be enumerated by an attacker (E11b).
    if rng_seed is None:
        _ss = np.random.SeedSequence(); _c = _ss.spawn(2); rng = np.random.default_rng(_c[0]); name_rng = np.random.default_rng(_c[1])
    else:
        rng = prf.rng_for(rng_seed); name_rng = np.random.default_rng([int(rng_seed), 0x4E414D45])
    context = context or {}
    conditions = conditions or {}; known = {}
    admin = Admin(schema=schema, scale=scale, context=dict(context), row_id=row_id, conditions=dict(conditions))
    stored = df.drop(columns=list(schema)).copy()
    if row_id not in stored.columns:                      # D9: masks keyed by a stored row id
        stored[row_id] = np.arange(len(stored), dtype=np.int64)
    rid = stored[row_id].to_numpy().astype(np.uint64)
    # share-column names come from randomness independent of the honey seed and the aux key (E11: seed-keyed names verified the seed);
    # the mapping lives only in the Admin record (admin.names)
    order = name_rng.permutation(len(NAME_POOL))
    take = iter(order)
    for col, fam in schema.items():
        ks = aux_seed if (aux_seed is not None and fam in ("eq", "sum")) else seed
        v = _encode_ints(df[col], col, scale)
        admin.dtype[col] = df[col].dtype
        if fam == "sum":
            c1, c2 = F.sum_split(v, ks, col, rng, rid=rid)
            cols = [c1, c2]
        else:
            b = bits[col] if isinstance(bits, dict) else bits
            if fam.startswith("spread"):
                q = int(fam[6:]); b = 32 if q == 2 else 33
            if col in conditions:                          # D12 chained conditional encoder
                need = sorted({c for lev in conditions[col] for c in lev})
                kf = pd.DataFrame({c: _keycol(c, known, df) for c in need})
                dte = CondRankDTE(b, conditions[col], min_support, min_distinct, random_order=(value_order == "random")); dte.keys = kf; dte.fit(v)
            elif dte_kind == "rank":                         # D11 candidate (b); context columns fitted on one value per context
                fitv = v if col not in context else v[np.unique(ctx_ids(df[context[col]]), return_index=True)[1]]
                dte = RankDTE(b, random_order=(value_order == "random")).fit(fitv)
            else:
                dte = DTE(b).fit(v)
            admin.dte[col] = dte
            if fam.startswith("spread"):
                cols = F.spread_split(v, seed, col, dte, rng, q, ctx=ctx_ids(df[context[col]]) if col in context else None, rid=rid)
            elif fam == "so":
                cols = list(F.so_split(v, seed, col, dte, rng, rid))
            elif fam == "eq":
                cols = list(F.eq_split(v, ks, col, dte, rng, buckets, rid))
            else:
                raise ValueError(fam)
        known[col] = v
        if col in conditions: dte.keys = None
        names = [NAME_POOL[next(take)] for _ in cols]
        admin.names[col] = names
        for nme, arr in zip(names, cols):
            stored[nme] = arr
    return stored, admin


def reconstruct_relation(stored, admin, seed, aux_seed=None):
    out = stored.copy()
    rid = out[admin.row_id].to_numpy().astype(np.uint64)
    ints = {}
    for col, fam in admin.schema.items():
        ks = aux_seed if (aux_seed is not None and fam in ("eq", "sum")) else seed
        names = admin.names[col]
        if col in admin.conditions:                    # D12: condition on plaintext columns and on earlier decoded columns
            need = sorted({c for lev in admin.conditions[col] for c in lev})
            admin.dte[col].keys = pd.DataFrame({c: _keycol(c, ints, out) for c in need})
        arrs = [out[n].to_numpy(dtype=np.uint64) for n in names]
        if fam == "sum":
            v = F.sum_reconstruct(arrs[0], arrs[1], ks, col, rid)
        elif fam.startswith("spread"):
            cx = ctx_ids(out[admin.context[col]]) if col in admin.context else None
            v = F.spread_reconstruct(arrs, seed, col, admin.dte[col], int(fam[6:]), ctx=cx, rid=rid)
        else:
            c1, c2 = (arrs[0], arrs[1]) if fam == "so" else (arrs[1], arrs[2])
            v = F.so_reconstruct(c1, c2, ks, col, admin.dte[col], rid)
        ints[col] = np.asarray(v)
        if col in admin.conditions: admin.dte[col].keys = None
        out = out.drop(columns=names)
        sc = admin.scale.get(col, 1)
        out[col] = v / sc if sc != 1 else v
    return out
