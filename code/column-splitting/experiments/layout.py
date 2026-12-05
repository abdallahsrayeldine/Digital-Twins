# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""Which column layout the experiments split with.

SKAS_LAYOUT=spread3 (default): three masked 11-bit share columns per attribute (the layout of the paper).
SKAS_LAYOUT=spread1: one masked 33-bit column per attribute, with the same secret value table.
Cover columns always have the width of the layout's own stored columns.
"""
import os

LAYOUT = os.environ.get("SKAS_LAYOUT", "spread3")
if LAYOUT not in ("spread1", "spread3"):
    raise ValueError(f"SKAS_LAYOUT must be spread1 or spread3, not {LAYOUT!r}")
PIECES = int(LAYOUT[6:])
PIECE_BITS = 33 // PIECES
COVER_HIGH = 1 << PIECE_BITS
SQL_BYTES = 2 if PIECE_BITS <= 16 else 8          # smallest standard integer type that holds a stored column
PACKED_BYTES = (PIECE_BITS + 7) // 8              # whole bytes, if the database stores odd widths
