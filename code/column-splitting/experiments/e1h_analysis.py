# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E1h analysis only: detector statistics from the saved per-repetition features (results/e1h_features.csv). The 40-repetition feature run finished but the process ended before this step."""
import sys, os, zlib, time, warnings, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, normalized_mutual_info_score as nmi
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from skas.relation import split_relation
from experiments.common import COND2, add_derived
FEATS = ["entropy", "distinct", "ks_uniform", "lag1", "zlib", "inv_const", "max_nmi"]
D = pd.read_csv('results/e1h_features.csv'); R = int(D.rep.nunique())
MK = {"logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), "gradient boosting": lambda: GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0)}
def cv_auc(X, y_col, mk):
    a = []
    for r in range(R):
        tr, te = X[X.rep != r], X[X.rep == r]
        if te[y_col].nunique() < 2: continue
        m = mk().fit(tr[FEATS], tr[y_col]); a.append(roc_auc_score(te[y_col], m.predict_proba(te[FEATS])[:, 1]))
    return float(np.mean(a))
rs = np.random.default_rng(1); res = []
TASKS = {"T1 row shares vs row covers": ("share_row", "cover_row"), "T2 context shares vs context covers": ("share_ctx", "cover_ctx"), "T3a eq wide shares vs 33-bit covers": ("share_wide33", "cover_wide33"), "T3b sum shares vs 64-bit covers": ("share_wide64", "cover_wide64")}
for tname, (pos, neg) in TASKS.items():
    X = D[D.kind.isin([pos, neg])].copy(); X["y"] = (X.kind == pos).astype(int)
    for f in FEATS:
        a = roc_auc_score(X.y, X[f]); res.append(dict(task=tname, detector=f"single: {f}", AUC=round(max(a, 1 - a), 3)))
    for mname, mk in MK.items():
        obs = cv_auc(X, "y", mk); null = []
        for _ in range(60):
            Xp = X.copy(); Xp["y"] = Xp.groupby("rep").y.transform(lambda s: rs.permutation(s.to_numpy())); null.append(cv_auc(Xp, "y", mk))
        res.append(dict(task=tname, detector=f"{mname} LORO-CV", AUC=round(obs, 3), perm_mean=round(float(np.mean(null)), 3), perm_p05=round(float(np.percentile(null, 5)), 3), perm_p95=round(float(np.percentile(null, 95)), 3)))
O = pd.DataFrame(res); print(O.to_string(index=False)); O.to_csv("results/e1h_final_stealth.csv", index=False)
print(D.groupby("kind")[FEATS].mean().round(4).to_string())
