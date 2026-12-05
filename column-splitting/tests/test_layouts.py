# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""Three share columns and one masked column with the same value table hold the same seed-space values (see e19)."""
import os
import sys

import numpy as np
import pytest

from skas import prf
from skas.prf import U64
from skas.relation import split_relation, reconstruct_relation
from skas.attack import seedspace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synthetic_retail  # noqa: E402

SEED = b"layout test seed"


@pytest.fixture(scope="module")
def both():
    d = synthetic_retail.make(n=20_000)
    made = {lay: split_relation(d, {"Quantity": lay}, SEED, rng_seed=7, bits=33, dte_kind="rank",
                                value_order="random") for lay in ("spread3", "spread1")}
    return d, made


def test_both_layouts_rejoin_exactly(both):
    d, made = both
    for stored, admin in made.values():
        assert np.array_equal(reconstruct_relation(stored, admin, SEED).Quantity.to_numpy(), d.Quantity.to_numpy())


@pytest.mark.parametrize("guess", [SEED, b"a wrong seed"])
def test_true_seed_gives_identical_seed_space_values(both, guess):
    _, made = both
    s3 = seedspace(*made["spread3"], SEED, "Quantity")[0]
    s1 = seedspace(*made["spread1"], SEED, "Quantity")[0]
    assert np.array_equal(s3, s1)
    # under a wrong guess both layouts give unrelated pseudorandom values
    if guess != SEED:
        assert not np.array_equal(seedspace(*made["spread3"], guess, "Quantity")[0], s3)


def test_top_piece_alone_gives_the_sixteen_bins(both):
    """one of the three columns is enough for the 16-bin test used by e18 and e19"""
    _, made = both
    stored, admin = made["spread3"]
    full = seedspace(stored, admin, SEED, "Quantity")[0]
    rid = stored[admin.row_id].to_numpy().astype(U64)
    mask = U64((1 << 11) - 1)
    top = (stored[admin.names["Quantity"][2]].to_numpy(dtype=U64) - (prf.prf64(SEED, "spread", "Quantity|2", rid) & mask)) & mask
    assert np.array_equal(top >> U64(7), full >> U64(29))
