# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""The synthetic single-patient demo: exact rejoin, and the known dependence failures."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "demo"))
import run_demo as demo  # noqa: E402
from synthetic_patient import generate  # noqa: E402
from skas.attack import seedspace  # noqa: E402
from skas.relation import reconstruct_relation  # noqa: E402

SEED = b"test seed"


def joint_rank(dependence, wrong=100):
    d = generate(n=1000, dependence=dependence)
    st, ad = demo.split(d, SEED, True)
    size = ad.dte["dx_code"].M

    def stat(s):
        return demo.joint_stat(seedspace(st, ad, s, "dx_code")[0], seedspace(st, ad, s, "hba1c_x10")[0], size)

    true = stat(SEED)
    return sum(stat(f"w{i}".encode()) >= true for i in range(wrong))


def test_generator_is_deterministic():
    assert generate(n=100).equals(generate(n=100))


def test_patient_record_rejoins_exactly():
    d = generate(n=500)
    st, ad = demo.split(d, SEED, True)
    back = reconstruct_relation(st, ad, SEED).sort_values("row_id")
    for c in demo.SECRET:
        assert np.array_equal(back[c].to_numpy(), d[c].to_numpy())


def test_dependent_attributes_single_out_the_true_secret():
    assert joint_rank(0.9) == 0


def test_independent_attributes_do_not():
    assert joint_rank(0.0) > 0


def test_one_attribute_and_a_dependent_readable_column_single_out_the_true_secret():
    d = generate(n=2000)
    st, ad = demo.split(d, SEED, True)
    size = ad.dte["dx_code"].M
    period = demo.visit_periods(d)

    def stat(s):
        return demo.column_stat(seedspace(st, ad, s, "dx_code")[0], size, period)

    true = stat(SEED)
    assert sum(stat(f"w{i}".encode()) >= true for i in range(100)) == 0


def test_sample_file_matches_generator():
    import pandas as pd
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "demo", "sample", "synthetic_patient.csv")
    saved = pd.read_csv(path, parse_dates=["visit_date"])
    pd.testing.assert_frame_equal(saved, generate(), check_dtype=False)
