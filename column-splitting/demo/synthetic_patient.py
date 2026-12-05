# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""One synthetic patient's longitudinal record. Invented data: no real person, no real clinical statistics.

`dependence` in [0, 1] sets how strongly the measurements follow the diagnosis code on the same visit.
"""
import numpy as np
import pandas as pd

CODES = {0: "routine", 1: "respiratory", 2: "musculoskeletal", 3: "hypertension", 4: "diabetes", 5: "kidney"}
HBA1C_SHIFT = np.array([0, 0, 0, 2, 28, 14])       # tenths of a percent
SBP_SHIFT = np.array([0, 2, 0, 30, 8, 18])         # mmHg


def generate(n=2000, dependence=0.9, data_seed=7, start="1990-01-01", years=34, first_id=0):
    rng = np.random.default_rng(data_seed)
    day = np.sort(rng.integers(0, int(years * 365), size=n))
    age = day / (years * 365.0)                     # 0 at the start of the record, 1 at its end
    # chronic conditions become more frequent later in the record
    weights = np.stack([0.55 - 0.30 * age, 0.15 - 0.05 * age, 0.15 + 0 * age,
                        0.06 + 0.14 * age, 0.06 + 0.16 * age, 0.03 + 0.05 * age], axis=1)
    weights /= weights.sum(axis=1, keepdims=True)
    dx = (rng.random(n)[:, None] > np.cumsum(weights, axis=1)).sum(axis=1)
    # each measurement follows this visit's code with probability `dependence`, otherwise an unrelated code
    other = rng.permutation(dx)
    driver = np.where(rng.random(n) < dependence, dx, other)
    hba1c = np.round(53 + HBA1C_SHIFT[driver] + rng.normal(0, 3, n)).astype(int)
    sbp = np.round(119 + SBP_SHIFT[driver] + rng.normal(0, 6, n)).astype(int)
    return pd.DataFrame({
        "row_id": np.arange(first_id, first_id + n, dtype=np.int64),
        "visit_date": pd.to_datetime(start) + pd.to_timedelta(day, unit="D"),
        "site": rng.choice(["clinic", "lab", "hospital"], size=n, p=[0.6, 0.3, 0.1]),
        "dx_code": dx.astype(np.int64),
        "hba1c_x10": hba1c.astype(np.int64),
        "systolic_bp": sbp.astype(np.int64),
    })
