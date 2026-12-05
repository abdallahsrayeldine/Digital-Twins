# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""D5 test: SHRINK the share space vs SPREAD the secret over 2-3 columns.

Criteria fixed before running (all must hold for a variant to 'work'):
  C1 exact round trip on the full cleaned data;
  C2 honey fidelity: total-variation distance (TV) between the wrong-seed decoded
     column and the real column <= noise floor + 0.01 for each of Quantity, Price and
     Customer ID. The noise floor is the TV of a fresh sample of the true distribution
     of the same size. (The first run used a fixed 0.02 threshold, which ignores sampling
     noise: Customer ID has a noise floor of 0.027, so even the unshrunk baseline failed.
     The threshold was corrected, and the corrected rule is the one used here.)
  C3 columns per attribute is 2 or 3;
  C4 outlier detector: AUC of separating stored share columns from ordinary columns
     <= 0.65, using normalised entropy and distinct-count ratio (each scored separately);
  C5 Column Finder (distinct-count match to the attribute's public distinct count):
     top-1 hit rate on a share column of the right attribute <= chance + 0.10.
Ordinary pool: the non-sensitive columns plus natural derived columns of a sales table.
"""
import numpy as np, pandas as pd, json
from sklearn.metrics import roc_auc_score
from skas.relation import split_relation, reconstruct_relation

df = pd.read_pickle("data/retail_clean.pkl")
SENS = ["Quantity", "Price", "Customer ID"]
SCALE = {"Price": 1000}
SEED, WRONG = b"admin-seed-D5", b"wrong-seed-D5"
n = len(df)
_rng = np.random.default_rng(0)
FLOOR = {}
for _c in SENS:
    _p = df[_c].value_counts(normalize=True).to_numpy()
    FLOOR[_c] = float(0.5 * np.abs(_rng.multinomial(n, _p) / n - _p).sum())


def tv(a, b):
    pa, pb = a.value_counts(normalize=True), b.value_counts(normalize=True)
    idx = pa.index.union(pb.index)
    return 0.5 * float((pa.reindex(idx).fillna(0) - pb.reindex(idx).fillna(0)).abs().sum())


def col_stats(x):
    vc = pd.Series(x).value_counts()
    p = vc.to_numpy() / vc.sum()
    d = len(vc)
    H = -(p * np.log(p)).sum() / np.log(d) if d > 1 else 0.0
    return d, float(H)


def ordinary(stored):
    cols = {c: stored[c] for c in ["Invoice", "StockCode", "Description", "InvoiceDate", "Country"]}
    d = stored["InvoiceDate"]
    cols["hour"] = d.dt.hour; cols["weekday"] = d.dt.weekday; cols["month"] = d.dt.month
    cols["line_no"] = stored.groupby("Invoice").cumcount()
    return cols


def variant_runs():
    for b in (11, 12, 15, 16):                       # shrink: M = 2**b for every sensitive column
        # a share space cannot be smaller than the number of distinct values (one slot each)
        yield f"shrink_{b}bit", {c: "so" for c in SENS}, {c: max(b, int(np.ceil(np.log2(df[c].nunique())))) for c in SENS}
    yield "shrink_auto", {c: "so" for c in SENS}, {c: int(np.ceil(np.log2(4 * df[c].nunique()))) for c in SENS}
    yield "spread_2cols", {c: "spread2" for c in SENS}, 32
    yield "spread_3cols", {c: "spread3" for c in SENS}, 33
    yield "raw_32bit(baseline)", {c: "so" for c in SENS}, 32


rows = []
for name, schema, bits in variant_runs():
    st, ad = split_relation(df, schema, SEED, scale=SCALE, bits=bits)
    back = reconstruct_relation(st, ad, SEED)
    c1 = all(np.allclose(back[c].to_numpy(), df[c].to_numpy()) for c in SENS)
    bad = reconstruct_relation(st, ad, WRONG)
    tvs = {c: tv(df[c].round(6), bad[c].round(6)) for c in SENS}
    shares = {c: [st[x] for x in ad.names[c]] for c in SENS}
    ordc = ordinary(st)
    feats = {}
    for k, v in ordc.items(): feats[k] = (0,) + col_stats(v.to_numpy() if hasattr(v, "to_numpy") else v)
    for c in SENS:
        for j, s in enumerate(shares[c]): feats[f"{c}#{j}"] = (1,) + col_stats(s.to_numpy())
    lab = np.array([f[0] for f in feats.values()])
    H = np.array([f[2] for f in feats.values()]); D = np.array([f[1] for f in feats.values()])
    auc_H = roc_auc_score(lab, H); auc_D = roc_auc_score(lab, np.log(D / n))
    auc_D = max(auc_D, 1 - auc_D)                     # attacker may flip the sign of the cue
    # Column Finder: attacker knows each attribute's public distinct count
    cf_hits, chance = [], []
    allcols = {k: f[1] for k, f in feats.items()}
    for c in SENS:
        target = df[c].nunique()
        best = min(allcols, key=lambda k: abs(np.log(allcols[k] / target)))
        cf_hits.append(best.startswith(c + "#"))
        chance.append(len(shares[c]) / len(allcols))
    rows.append({
        "variant": name, "bits_used": json.dumps(bits if isinstance(bits, dict) else {"all": bits}), "C1_roundtrip": c1,
        "cols_per_attr": len(shares["Quantity"]),
        "TV_Quantity": round(tvs["Quantity"], 4), "TV_Price": round(tvs["Price"], 4), "TV_CustomerID": round(tvs["Customer ID"], 4), "noise_floor_TV": json.dumps({k: round(v, 4) for k, v in FLOOR.items()}),
        "C2_honey_ok": all(tvs[c] <= FLOOR[c] + 0.01 for c in SENS),
        "C3_2or3_cols": len(shares["Quantity"]) in (2, 3),
        "median_distinct_per_share": int(np.median([feats[k][1] for k in feats if "#" in k])),
        "AUC_entropy": round(auc_H, 3), "AUC_distinct": round(auc_D, 3),
        "C4_outlier_ok": max(auc_H, auc_D) <= 0.65,
        "col_finder_hits_of_3": int(sum(cf_hits)), "col_finder_chance_sum": round(sum(chance), 2),
        "C5_colfinder_ok": sum(cf_hits) / 3 <= sum(chance) / 3 + 0.10,
    })
    print(rows[-1], flush=True)
out = pd.DataFrame(rows)
out["works"] = out.C1_roundtrip & out.C2_honey_ok & out.C3_2or3_cols & out.C4_outlier_ok & out.C5_colfinder_ok
out.to_csv("results/d5_variants.csv", index=False)
print(out.drop(columns=[]).to_string(index=False))
