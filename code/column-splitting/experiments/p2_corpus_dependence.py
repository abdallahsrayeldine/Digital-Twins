# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""Phase 2 follow-up 2: of the random-looking high-cardinality columns, how many are also independent of every other column
(max |Spearman| with any other numeric column < 0.1 on a 20,000-row sample)? Shares and covers are independent by construction."""
import time, warnings, numpy as np, pandas as pd
from ucimlrepo import fetch_ucirepo as _f
warnings.filterwarnings("ignore")
def fetch(i):
    for k in range(5):
        try: return _f(id=i)
        except Exception: time.sleep(3 * (k + 1))
U = pd.read_csv("results/p2_corpus_unique.csv"); U = U[U.value_rank_lag1.abs() < 0.05]; F = pd.read_csv("results/p2_corpus_features.csv")
rows = []
for ds, g in U.groupby("dataset"):
    i = int(F[F.dataset == ds].uci_id.iloc[0]); r = fetch(i); X = r.data.original if r.data.original is not None else pd.concat([r.data.features, r.data.targets], axis=1)
    X = X.iloc[:100000]; X = X.select_dtypes("number").sample(min(20000, len(X)), random_state=0)
    C = X.rank().corr().abs(); C = pd.DataFrame(np.where(np.eye(len(C)) > 0, 0, C.to_numpy()), index=C.index, columns=C.columns)
    for col in g.column:
        c = [k for k in X.columns if str(k) == col]
        if c: rows.append(dict(dataset=ds, column=col, max_abs_spearman=round(float(C[c[0]].max()), 3), n_numeric_cols=X.shape[1]))
D = pd.DataFrame(rows); D.to_csv("results/p2_corpus_dependence.csv", index=False)
print(D.sort_values("max_abs_spearman").to_string(index=False)); print("independent (<0.1):", int((D.max_abs_spearman < 0.1).sum()), "of", len(D))
