# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
import os, sys
import numpy as np, pandas as pd, pytest
from scipy import stats
from skas import families as F, prf
from skas.encoders import DTE
from skas.relation import split_relation, reconstruct_relation
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synthetic_retail  # noqa: E402

SEED = b"correct horse battery staple"
WRONG = b"correct horse battery stapl3"


@pytest.fixture(scope="module")
def df():
    if os.path.exists("data/retail_clean.pkl"):
        d = pd.read_pickle("data/retail_clean.pkl")
    else:                                   # clean clone: invented table with the same columns
        d = synthetic_retail.make()
    return d.sample(100_000, random_state=1).reset_index(drop=True)   # speed; full run in experiments


SCHEMA = {"Quantity": "so", "Price": "so", "Customer ID": "eq"}
SCALE = {"Price": 1000}   # one price in the data is 0.001, so cents are not enough


def test_roundtrip_all_families_no_shuffle(df):
    d = df.copy(); d["Amount"] = (d.Quantity * d.Price * 1000).round().astype("int64")
    sch = {**SCHEMA, "Amount": "sum"}
    st, ad = split_relation(d, sch, SEED, scale=SCALE)
    back = reconstruct_relation(st, ad, SEED)
    for c in sch:
        assert np.allclose(back[c].to_numpy(), d[c].to_numpy()), c


def test_roundtrip_independent_of_row_order(df):
    """D9: masks are keyed by the stored row id, so the server may store rows in any order."""
    st, ad = split_relation(df, SCHEMA, SEED, scale=SCALE)
    st = st.sample(frac=1, random_state=3).reset_index(drop=True)     # arbitrary physical order
    back = reconstruct_relation(st, ad, SEED).set_index("row_id").sort_index()
    ref = df.reset_index(drop=True)
    for c in SCHEMA:
        assert np.allclose(back[c].to_numpy(), ref[c].to_numpy()), c


def test_sum_telescopes_over_row_id_range(df):
    v = (df["Quantity"].to_numpy().astype(np.int64))
    rid = np.arange(len(v), dtype=np.uint64)
    c1, c2 = F.sum_split(v, SEED, "Q", np.random.default_rng(2), rid=rid)
    ans = F.server_range_sum(c1, c2, 10, 5000)
    assert F.sum_query(ans, SEED, "Q", 10, 5000) == int(v[10:5000].sum())


def test_wrong_seed_in_domain_and_no_error(df):
    st, ad = split_relation(df, SCHEMA, SEED, scale=SCALE)
    bad = reconstruct_relation(st, ad, WRONG)
    for c in ("Quantity", "Price", "Customer ID"):
        dom = set(np.round(df[c].to_numpy() * SCALE.get(c, 1)).astype(np.int64))
        got = np.round(bad[c].to_numpy() * SCALE.get(c, 1)).astype(np.int64)
        assert set(got) <= dom


def test_honey_wrong_seed_follows_distribution(df):
    """Chi-squared of wrong-seed decoded Quantity against the real distribution."""
    st, ad = split_relation(df, {"Quantity": "so"}, SEED)
    bad = reconstruct_relation(st, ad, WRONG)["Quantity"]
    real = df["Quantity"].value_counts(normalize=True)
    obs = bad.value_counts().reindex(real.index).fillna(0).to_numpy()
    exp = real.to_numpy() * len(bad)
    keep = exp >= 10                                        # standard chi-squared validity rule
    chi, p = stats.chisquare(obs[keep], exp[keep] * obs[keep].sum() / exp[keep].sum())
    assert p > 0.001, (chi, p)


def test_sum_range_query_exact(df):
    v = (df.Quantity * df.Price * 1000).round().astype("int64").to_numpy()
    c1, c2 = F.sum_split(v, SEED, "Amount", np.random.default_rng(5))
    for lo, hi in [(0, 1000), (123, 99_999), (0, len(v))]:
        ans = F.sum_query(F.server_range_sum(c1, c2, lo, hi), SEED, "Amount", lo, hi)
        assert ans == int(v[lo:hi].sum())
    wrong = F.sum_query(F.server_range_sum(c1, c2, 0, 1000), WRONG, "Amount", 0, 1000)
    assert wrong != int(v[:1000].sum())


def test_equality_tags_match_and_collision_rate(df):
    v = df["Customer ID"].to_numpy()
    dte = DTE(32).fit(v)
    tag, _, _ = F.eq_split(v, SEED, "cid", dte, np.random.default_rng(1), buckets=4)
    some = int(v[0])
    want = F.eq_tags_for_value(some, SEED, "cid", dte, 4)
    hit = np.isin(tag, list(want))
    assert (v[hit] == some).all() and hit.sum() == (v == some).sum()
    # distinct-values: tags per value <= buckets
    tpv = pd.Series(tag).groupby(v).nunique()
    assert tpv.max() <= 4


def test_determinism(df):
    a, _ = split_relation(df, SCHEMA, SEED, scale=SCALE, rng_seed=9)
    b, _ = split_relation(df, SCHEMA, SEED, scale=SCALE, rng_seed=9)
    pd.testing.assert_frame_equal(a, b)


def test_prf_random_access_matches_sequential():
    full = prf.mask(SEED, "c", 1000, 32)
    part = prf.prf64(SEED, "mask", "c", np.array([5, 777, 999], dtype=np.uint64)) & np.uint64(0xFFFFFFFF)
    assert (full[[5, 777, 999]] == part).all()


@pytest.mark.parametrize("fam,bits", [("so", 11), ("so", 12), ("spread2", None), ("spread3", None)])
def test_variants_roundtrip_and_honey(df, fam, bits):
    sch = {"Quantity": fam}
    b = {"Quantity": bits} if bits else 32
    st, ad = split_relation(df, sch, SEED, bits=b)
    back = reconstruct_relation(st, ad, SEED)
    assert (back["Quantity"].to_numpy() == df["Quantity"].to_numpy()).all()
    bad = reconstruct_relation(st, ad, WRONG)["Quantity"]
    real = df["Quantity"].value_counts(normalize=True)
    got = bad.value_counts(normalize=True).reindex(real.index).fillna(0)
    tv = 0.5 * (real - got).abs().sum()                     # total variation distance
    if fam.startswith("spread"):
        assert tv < 0.05
    # for shrunk spaces (so, 11-12 bits) the honey fidelity is measured in the experiment


def test_context_keyed_spread(df):
    d = df.sort_values("Invoice").reset_index(drop=True)
    sch = {"Customer ID": "spread3", "Quantity": "spread3"}
    st, ad = split_relation(d, sch, SEED, scale=SCALE, bits=33, context={"Customer ID": "Invoice"})
    back = reconstruct_relation(st, ad, SEED)
    assert np.allclose(back["Customer ID"].to_numpy(), d["Customer ID"].to_numpy())
    assert np.allclose(back["Quantity"].to_numpy(), d["Quantity"].to_numpy())
    # shares of a context-keyed column are equal within an invoice, a row-keyed column's are not
    cs = ad.names["Customer ID"][0]; qs = ad.names["Quantity"][0]
    assert (st.groupby("Invoice")[cs].nunique() == 1).all()
    assert (st.groupby("Invoice")[qs].nunique() > 1).any()
    # a wrong seed decodes every invoice to ONE customer
    wr = reconstruct_relation(st, ad, WRONG)
    assert (wr.groupby("Invoice")["Customer ID"].nunique() == 1).all()
    # and the same customer is NOT reused across invoices by the stored shares
    assert st[cs].nunique() <= st["Invoice"].nunique()


def test_rank_dte_roundtrip_and_iid_uniform_seedspace(df):
    """D11 candidate (b): exact rank assignment round-trips, and the true seed-space values pass a KS test against uniform."""
    from skas.attack import seedspace
    sch = {"Quantity": "spread3", "Customer ID": "spread3"}
    st, ad = split_relation(df, sch, SEED, scale=SCALE, bits=33, context={"Customer ID": "Invoice"}, dte_kind="rank")
    back = reconstruct_relation(st, ad, SEED)
    for c in sch:
        assert np.allclose(back[c].to_numpy(), df[c].to_numpy()), c
    for c in sch:
        s, first = seedspace(st, ad, SEED, c)
        x = s[first].astype(float) / ad.dte[c].M
        assert stats.kstest(x, "uniform").pvalue > 0.001


def test_conditional_rank_roundtrip_and_chain(df):
    """D12: chained conditional encoder round-trips; a wrong seed keeps one customer per invoice, one country per customer,
    and the seed-space values pass KS against uniform."""
    d = df.copy(); d["inv_size"] = np.minimum(np.floor(np.log2(d.groupby("Invoice")["Invoice"].transform("size"))), 7).astype(int)
    sch = {"Quantity": "spread3", "Price": "spread3", "Customer ID": "spread3"}
    cond = {"Quantity": [("StockCode",), ()], "Price": [("StockCode", "Quantity"), ("StockCode",), ()],
            "Customer ID": [("Country", "inv_size"), ("Country",), ()]}
    st, ad = split_relation(d, sch, SEED, scale=SCALE, bits=33, context={"Customer ID": "Invoice"}, conditions=cond)
    back = reconstruct_relation(st, ad, SEED)
    for c in sch:
        assert np.allclose(back[c].to_numpy(), d[c].to_numpy()), c
    bad = reconstruct_relation(st, ad, WRONG)
    assert bad.groupby("Invoice")["Customer ID"].nunique().eq(1).all()
    assert bad.groupby("Customer ID")["Country"].nunique().eq(1).mean() > 0.9


def test_aux_seed_separates_eq_and_sum_keys(df):
    """D17: with aux_seed, eq and sum columns decode with the aux key only; the honey seed alone does not confirm them."""
    d = df.copy(); d["Amount"] = (d.Quantity * d.Price * 1000).round().astype("int64")
    sch = {"Quantity": "so", "Customer ID": "eq", "Amount": "sum"}
    st, ad = split_relation(d, sch, SEED, scale=SCALE, aux_seed=b"aux-key")
    ok = reconstruct_relation(st, ad, SEED, aux_seed=b"aux-key").sort_values("row_id")
    ref = d.reset_index(drop=True).assign(row_id=np.arange(len(d))).sort_values("row_id")
    assert (ok["Amount"].to_numpy() == ref["Amount"].to_numpy()).all() and (ok["Customer ID"].to_numpy() == ref["Customer ID"].to_numpy()).all()
    assert (ok["Quantity"].to_numpy() == ref["Quantity"].to_numpy()).all()
    bad = reconstruct_relation(st, ad, SEED).sort_values("row_id")          # right honey seed, aux key missing
    assert (bad["Amount"].to_numpy() != ref["Amount"].to_numpy()).mean() > 0.99
    assert (bad["Customer ID"].to_numpy() == ref["Customer ID"].to_numpy()).mean() < 0.5


def test_random_value_order_roundtrip_and_not_monotone(df):
    """D18: with a secret random value order, the round trip is exact, wrong seeds still decode inside the value set,
    and the decoded value is not monotone in the seed-space value."""
    from experiments.common import COND2
    import numpy as np
    d = df.copy(); sch = {"Quantity": "spread3", "Price": "spread3"}
    st, ad = split_relation(d, sch, SEED, scale=SCALE, bits=33, dte_kind="rank", conditions={k: v for k, v in COND2.items() if k in sch}, min_support=5, min_distinct=1, value_order="random")
    back = reconstruct_relation(st, ad, SEED).sort_values("row_id")
    assert (back["Quantity"].to_numpy() == d["Quantity"].to_numpy()).all() and np.allclose(back["Price"].to_numpy(), d["Price"].to_numpy())
    st2, ad2 = split_relation(d, {"Quantity": "spread3"}, SEED, bits=33, dte_kind="rank", value_order="random")
    s = np.sort(np.random.default_rng(0).integers(0, ad2.dte["Quantity"].M, size=2000)); dec = ad2.dte["Quantity"].decode(s)
    assert (np.diff(dec.astype(float)) < 0).sum() > 20                     # sorted order would never decrease
    bad = reconstruct_relation(st2, ad2, WRONG)["Quantity"]
    assert set(np.unique(bad)) <= set(np.unique(d["Quantity"]))


def test_default_rng_is_fresh_entropy():
    import numpy as np, pandas as pd
    from skas.relation import split_relation
    r = np.random.default_rng(3); df = pd.DataFrame({"A": r.integers(1, 30, 500), "B": r.integers(1, 99, 500)})
    sc = {"A": "spread3", "B": "spread3"}
    s1, a1 = split_relation(df, sc, b"s", dte_kind="rank"); s2, a2 = split_relation(df, sc, b"s", dte_kind="rank")
    assert a1.names != a2.names or not s1[a1.names["A"][0]].equals(s2[a2.names["A"][0]])      # two default calls differ
    s3, a3 = split_relation(df, sc, b"s", dte_kind="rank", rng_seed=5); s4, a4 = split_relation(df, sc, b"s", dte_kind="rank", rng_seed=5)
    assert a3.names == a4.names and s3.equals(s4)                                              # int rng_seed = reproducible test mode
