# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""Distribution-transforming encoder (DTE) over Z_M, M = 2**bits.

fit() splits Z_M into one interval per distinct value, with width proportional
to the value's frequency. encode() draws a uniform seed inside the value's
interval; decode() maps any seed in Z_M back to the value whose interval holds it.
A wrong (uniform) seed therefore decodes to a value drawn from the fitted
distribution, which is the honey behaviour.
"""
import numpy as np
import pandas as pd


class DTE:
    def __init__(self, bits: int = 32):
        self.bits = bits
        self.M = 1 << bits

    def fit(self, column):
        col = np.asarray(column)
        vals, counts = np.unique(col, return_counts=True)
        if len(vals) > self.M:
            raise ValueError("too many distinct values for this modulus")
        # integer widths proportional to counts, each at least 1, summing to M
        w = np.maximum(1, np.floor(counts / counts.sum() * self.M)).astype(np.int64)
        w[np.argmax(w)] += self.M - w.sum()
        self.values = vals
        self.upper = np.cumsum(w)            # exclusive upper bounds
        self.lower = self.upper - w
        self.p = counts / counts.sum()
        return self

    def encode(self, v, rng, groups=None):
        """groups: optional array; rows with the same group value get the SAME seed draw
        (their values must then be equal). Used for context-keyed columns."""
        idx = np.searchsorted(self.values, np.asarray(v))
        lo, hi = self.lower[idx], self.upper[idx]
        if groups is None:
            u = rng.random(len(idx))
        else:
            _, inv = np.unique(np.asarray(groups), return_inverse=True)
            u = rng.random(inv.max() + 1)[inv]
        return (lo + (u * (hi - lo)).astype(np.int64)).astype(np.uint64)

    def decode(self, s):
        s = np.asarray(s, dtype=np.uint64).astype(np.int64)
        idx = np.searchsorted(self.upper, s, side="right")
        return self.values[np.minimum(idx, len(self.values) - 1)]

    def prob(self, v):
        idx = np.searchsorted(self.values, np.asarray(v))
        return self.p[idx]


class RankDTE(DTE):
    random_order = False
    pos_values = None
    def __init__(self, bits: int = 32, random_order: bool = False):
        super().__init__(bits); self.random_order = random_order

    """Prototype (D11 candidate b): exact rank assignment.
    Draw one iid uniform seed per unit (a row, or a context when groups is given) from Z_M, sort the draws, and hand the n_1
    smallest to the first value, the next n_2 to the second value, and so on. The multiset of seeds is then literally an iid
    uniform sample. Interval boundaries are placed uniformly inside the gap between the last seed of one value and the first
    of the next, so decode() still maps any seed to a value. encode() must be called once, with the fitted column."""
    def fit(self, column):
        self.values = np.unique(np.asarray(column))
        if len(self.values) > self.M:
            raise ValueError("too many distinct values for this modulus")
        return self

    def encode(self, v, rng, groups=None):
        v = np.asarray(v)
        if groups is None:
            unit_first = np.arange(len(v)); inv = unit_first
        else:
            _, unit_first, inv = np.unique(np.asarray(groups), return_index=True, return_inverse=True)
        uv = v[unit_first]; n = len(uv)
        code = np.searchsorted(self.values, uv)
        perm = rng.permutation(len(self.values)) if self.random_order else None      # D18: secret random value order
        key = code if perm is None else perm[code]
        d = np.unique(rng.integers(0, self.M, size=n, dtype=np.int64))
        while len(d) < n:                                           # redraw collisions
            d = np.unique(np.concatenate([d, rng.integers(0, self.M, size=n - len(d), dtype=np.int64)]))
        order = np.argsort(key + rng.random(n) * 0.5, kind="stable")    # by value (or by its secret random rank), random order inside a value
        s_unit = np.empty(n, dtype=np.int64); s_unit[order] = d       # i-th smallest draw -> i-th unit in value order
        counts_code = np.bincount(code, minlength=len(self.values)); counts = counts_code if perm is None else np.bincount(key, minlength=len(self.values))
        last = np.cumsum(counts) - 1                                    # position (in sorted draws) of each value's last seed
        upper = np.empty(len(self.values), dtype=np.int64)
        for_i = last[:-1]
        gap_lo, gap_hi = d[for_i] + 1, d[for_i + 1]                     # a boundary may sit anywhere in (d_last, d_next]
        upper[:-1] = gap_lo + (rng.random(len(for_i)) * (gap_hi - gap_lo + 0)).astype(np.int64)
        upper[-1] = self.M
        upper = np.maximum.accumulate(upper)
        self.upper = upper; self.lower = np.concatenate([[0], upper[:-1]]); self.p = counts_code / counts_code.sum()
        self.pos_values = self.values if perm is None else self.values[np.argsort(perm)]      # interval position -> value
        return s_unit[inv].astype(np.uint64)

    def decode(self, s):
        s = np.asarray(s, dtype=np.uint64).astype(np.int64)
        idx = np.searchsorted(self.upper, s, side="right"); pv = self.values if self.pos_values is None else self.pos_values
        return pv[np.minimum(idx, len(pv) - 1)]


class CondRankDTE:
    """D12: conditional exact-rank encoder with minimum-support back-off.

    levels: list of tuples of conditioning-column names, finest first; the last level must be () (global).
    For every unit, the effective group is the finest level whose group has >= min_support units and >= min_distinct distinct
    values. Inside an effective group the encoder is the exact-rank assignment of RankDTE, so the seed-space values of every
    group are an iid uniform sample and do not depend on the conditioning columns. decode() looks the group up from the
    conditioning values of each row (which, for a wrong seed, may be earlier decoded columns) and reads that group's table.
    The conditioning frame is supplied through .keys (a DataFrame with one row per stored row) before encode/decode."""
    def __init__(self, bits, levels, min_support=30, min_distinct=2, random_order=False):
        assert tuple(levels[-1]) == (), "last level must be the empty tuple"
        self.random_order = random_order
        self.bits, self.M = bits, 1 << bits
        self.levels = [tuple(l) for l in levels]; self.min_support = min_support; self.min_distinct = min_distinct
        self.keys = None

    def fit(self, column):                          # API compatibility; everything happens in encode()
        self.values = np.unique(np.asarray(column)); return self

    def _group_ids(self, frame, level):
        if not level:
            return np.zeros(len(frame), dtype=np.int64), None
        mi = pd.MultiIndex.from_frame(frame[list(level)]) if len(level) > 1 else pd.Index(frame[level[0]])
        codes, uniq = pd.factorize(mi)
        return codes, uniq

    def encode(self, v, rng, groups=None):
        v = np.asarray(v)
        if groups is None:
            unit_first = np.arange(len(v)); inv = unit_first
        else:
            _, unit_first, inv = np.unique(np.asarray(groups), return_index=True, return_inverse=True)
        uv = v[unit_first]; kf = self.keys.iloc[unit_first].reset_index(drop=True); n = len(uv)
        eg = np.full(n, -1, dtype=np.int64); nxt = 0; self.level_index = []; self.level_eg = []
        for li, lev in enumerate(self.levels):
            codes, uniq = self._group_ids(kf, lev)
            cnt = np.bincount(codes); nd = pd.Series(uv).groupby(codes).nunique().to_numpy()
            ok = (cnt >= self.min_support) & (nd >= self.min_distinct) if lev else np.ones(len(cnt), bool)
            egid = np.where(ok, np.arange(len(cnt)) + nxt, -1)
            take = (eg < 0) & ok[codes]
            eg[take] = egid[codes[take]]
            self.level_index.append(uniq[ok] if uniq is not None else None)
            self.level_eg.append(egid[ok]); nxt += len(cnt)
        # remap effective group ids to 0..G-1
        ueg, eg = np.unique(eg, return_inverse=True)
        remap = {int(o): i for i, o in enumerate(ueg)}
        self.level_eg = [np.array([remap.get(int(x), -1) for x in a], dtype=np.int64) for a in self.level_eg]
        code_all = np.searchsorted(self.values, uv)
        s_unit = np.empty(n, dtype=np.int64); tab_up, tab_val = [], []
        if self.random_order:                                         # D18: an independent secret random value order inside every group
            pair, pinv = np.unique(eg * len(self.values) + code_all, return_inverse=True); vkey = rng.random(len(pair))[pinv]
        else:
            vkey = code_all
        order_all = np.lexsort((rng.random(n), vkey, eg))            # by group, then value (or its secret rank), random inside a value
        bounds = np.searchsorted(eg[order_all], np.arange(len(ueg) + 1))
        for g in range(len(ueg)):
            idx = order_all[bounds[g]:bounds[g + 1]]; m = len(idx)
            d = np.unique(rng.integers(0, self.M, size=m, dtype=np.int64))
            while len(d) < m:
                d = np.unique(np.concatenate([d, rng.integers(0, self.M, size=m - len(d), dtype=np.int64)]))
            s_unit[idx] = d                                            # i-th smallest draw -> i-th unit in value order
            c = code_all[idx]; chg = np.nonzero(c[1:] != c[:-1])[0]    # last position of each value except the final one
            up = np.empty(len(chg) + 1, dtype=np.int64)
            lo, hi = d[chg] + 1, d[chg + 1]
            up[:-1] = lo + (rng.random(len(chg)) * (hi - lo)).astype(np.int64); up[-1] = self.M
            tab_up.append(g * self.M + up); tab_val.append(self.values[np.concatenate([c[chg], c[-1:]])])
        self.T_up = np.concatenate(tab_up); self.T_val = np.concatenate(tab_val)
        self.n_groups = len(ueg)
        return s_unit[inv].astype(np.uint64)

    def effective_group(self, frame):
        eg = np.full(len(frame), -1, dtype=np.int64)
        for lev, idx, ids in zip(self.levels, self.level_index, self.level_eg):
            if not lev:
                eg[eg < 0] = ids[0]; continue
            mi = pd.MultiIndex.from_frame(frame[list(lev)]) if len(lev) > 1 else pd.Index(frame[lev[0]])
            pos = idx.get_indexer(mi)
            hit = (pos >= 0) & (eg < 0)
            eg[hit] = ids[pos[hit]]
        return eg

    def decode(self, s):
        s = np.asarray(s, dtype=np.uint64).astype(np.int64)
        eg = self.effective_group(self.keys)
        j = np.searchsorted(self.T_up, eg * self.M + s, side="right")
        return self.T_val[np.minimum(j, len(self.T_val) - 1)]
