# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""Small invented retail-like table, used by the tests when Online Retail II has not been downloaded."""
import numpy as np
import pandas as pd


def make(n=120_000, seed=0):
    rng = np.random.default_rng(seed)
    n_inv = n // 20
    inv = np.sort(rng.integers(0, n_inv, size=n))
    customers = np.arange(12000, 12000 + 1500)
    inv_customer = rng.choice(customers, size=n_inv)
    customer_country = rng.integers(0, 12, size=len(customers))
    stock = rng.zipf(1.3, size=n) % 800
    base_price = np.round(rng.lognormal(0.7, 0.8, size=800), 2) + 0.05
    factor = rng.choice([1.0, 1.0, 1.0, 0.9, 1.25], size=n)
    quantity = np.minimum(rng.zipf(1.6, size=n), 480)
    cust = inv_customer[inv]
    return pd.DataFrame({
        "Invoice": 490000 + inv,
        "StockCode": stock.astype(np.int64),
        "Quantity": quantity.astype(np.int64),
        "Price": np.round(base_price[stock] * factor, 3),
        "Customer ID": cust.astype(np.int64),
        "Country": customer_country[cust - 12000].astype(np.int64),
    })
