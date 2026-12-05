# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""Dataset preparation for the replication battery.
Usage: PYTHONPATH=. python3 experiments/g_prep.py <tpch|diabetes|rossmann|homecredit|olist|instacart>
Raw downloads are read from RAW (default data/raw, layout in SOURCES.md); the cleaned pickles are written to data/."""
import os, sys, numpy as np, pandas as pd
RAW = os.environ.get("RAW", "data/raw")
def fac(s): return pd.factorize(s)[0].astype("int64")
def tpch():
    import duckdb
    c = duckdb.connect(); c.execute("CALL dbgen(sf=0.1)")
    q = """select l_orderkey,l_partkey,l_suppkey,l_linenumber,l_quantity::bigint l_quantity,round(l_extendedprice*100)::bigint l_extendedprice,round(l_discount*100)::bigint l_discount,round(l_tax*100)::bigint l_tax,
           l_returnflag,l_linestatus,l_shipmode,o_custkey,o_orderstatus,o_orderpriority,c_nationkey,c_mktsegment,o_orderdate
           from lineitem join orders on l_orderkey=o_orderkey join customer on o_custkey=c_custkey order by l_orderkey,l_linenumber"""
    d = c.execute(q).df(); dates = d.pop("o_orderdate")
    for k in ["l_returnflag", "l_linestatus", "l_shipmode", "o_orderstatus", "o_orderpriority", "c_mktsegment"]: d[k] = fac(d[k])
    d = d.astype("int64"); print(d.shape); d.to_pickle("data/tpch_li.pkl"); pd.Series(pd.to_datetime(dates).astype("int64") // 86400 // 10**9, name="o_orderdate").to_pickle("data/tpch_dates.pkl"); print(d.nunique().to_string())
def diabetes():
    from ucimlrepo import fetch_ucirepo
    r = fetch_ucirepo(id=296); d = r.data.features.copy(); ids = r.data.ids; d.insert(0, "patient_nbr", ids["patient_nbr"].to_numpy()); d.insert(0, "encounter_id", ids["encounter_id"].to_numpy())
    mode = d.groupby("patient_nbr")["race"].agg(lambda s: s.value_counts().index[0] if s.notna().any() else "?"); d["race"] = d["patient_nbr"].map(mode)   # most frequent value per patient
    for k in d.columns:
        if not pd.api.types.is_numeric_dtype(d[k]): d[k] = fac(d[k].fillna("?").astype(str))
    d = d.fillna(-1).astype("int64"); print(d.shape, d.patient_nbr.nunique()); d.to_pickle("data/diabetes.pkl")
def rossmann():
    t = pd.read_csv(f"{RAW}/ross/train.csv", dtype={"StateHoliday": str}); s = pd.read_csv(f"{RAW}/ross/store.csv"); d = t.merge(s, on="Store", how="left")
    d["Date"] = (pd.to_datetime(d["Date"]).astype("int64") // 86400 // 10**9).astype("int64")
    for k in ["StateHoliday", "StoreType", "Assortment", "PromoInterval"]: d[k] = fac(d[k].fillna("?"))
    d = d.sort_values(["Date", "Store"]).reset_index(drop=True); d = d.fillna(-1)
    d["CompetitionDistance"] = d["CompetitionDistance"].astype("int64"); d = d.astype("int64"); print(d.shape, d.Store.nunique()); d.to_pickle("data/rossmann.pkl")
def homecredit():
    a = pd.read_csv(f"{RAW}/hc/home-credit-default-risk/application_train.csv", usecols=["SK_ID_CURR", "AMT_INCOME_TOTAL", "NAME_CONTRACT_TYPE", "CODE_GENDER", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "OCCUPATION_TYPE", "TARGET"])
    b = pd.read_csv(f"{RAW}/hc/home-credit-default-risk/bureau.csv"); d = b.merge(a, on="SK_ID_CURR", how="inner")
    for k in d.columns:
        if not pd.api.types.is_numeric_dtype(d[k]): d[k] = fac(d[k].fillna("?").astype(str))
    d["AMT_INCOME_TOTAL"] = np.round(d["AMT_INCOME_TOTAL"] * 100).astype("int64")
    for k in ["AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT"]: d[k] = np.round(d[k].fillna(0) * 100).astype("int64")      # missing amounts as 0 (documented)
    d = d.fillna(-1)
    for k in d.columns:
        if d[k].dtype != np.int64: d[k] = np.round(d[k]).astype("int64") if k not in () else d[k]
    d = d.sort_values(["SK_ID_CURR", "SK_ID_BUREAU"]).reset_index(drop=True); print(d.shape, d.SK_ID_CURR.nunique()); d.to_pickle("data/homecredit.pkl")
def olist():
    P = f"{RAW}/olist/"; it = pd.read_csv(P + "olist_order_items_dataset.csv"); o = pd.read_csv(P + "olist_orders_dataset.csv"); c = pd.read_csv(P + "olist_customers_dataset.csv"); p = pd.read_csv(P + "olist_products_dataset.csv")
    d = it.merge(o[["order_id", "customer_id", "order_status"]], on="order_id").merge(c[["customer_id", "customer_unique_id", "customer_state"]], on="customer_id").merge(p[["product_id", "product_category_name", "product_photos_qty", "product_weight_g"]], on="product_id", how="left")
    d = d.sort_values(["order_id", "order_item_id"]).reset_index(drop=True)
    out = pd.DataFrame(dict(order_idx=fac(d.order_id), order_item_id=d.order_item_id.astype("int64"), seller_idx=fac(d.seller_id), product_category=fac(d.product_category_name.fillna("?")), customer_state=fac(d.customer_state), order_status=fac(d.order_status),
                            product_photos_qty=d.product_photos_qty.fillna(-1).astype("int64"), product_weight_g=d.product_weight_g.fillna(-1).astype("int64"), customer_idx=fac(d.customer_unique_id), price=np.round(d.price * 100).astype("int64"), freight_value=np.round(d.freight_value * 100).astype("int64")))
    print(out.shape, out.customer_idx.nunique()); out.to_pickle("data/olist.pkl")
def instacart():
    P = f"{RAW}/instacart/"; o = pd.read_csv(P + "orders.csv"); o = o[o.eval_set == "prior"]; rng = np.random.default_rng(0); users = np.sort(o.user_id.unique()); keep = set(rng.choice(users, 4000, replace=False))
    o = o[o.user_id.isin(keep)]; pr = pd.read_csv(P + "order_products__prior.csv"); pr = pr[pr.order_id.isin(set(o.order_id))]; pd_ = pd.read_csv(P + "products.csv")
    d = pr.merge(o, on="order_id").merge(pd_[["product_id", "aisle_id", "department_id"]], on="product_id"); d = d.sort_values(["order_id", "add_to_cart_order"]).reset_index(drop=True)
    d = d[["order_id", "add_to_cart_order", "product_id", "user_id", "aisle_id", "department_id", "order_dow", "order_hour_of_day", "days_since_prior_order", "reordered", "order_number"]].fillna(-1).astype("int64")
    print(d.shape, d.user_id.nunique()); d.to_pickle("data/instacart.pkl")
if __name__ == "__main__": globals()[sys.argv[1]]()
