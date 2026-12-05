# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E19 follow-up: the two one-column row-share detector results below p = 0.05, repeated with 499 label permutations.
Usage: PYTHONPATH=. python experiments/e19_recheck.py"""
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from experiments.g_run import FEATS
MODELS = {"logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
          "gradient boosting": lambda: GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0)}
N = 499
def cv(X, y, mname):
    a = []
    for r in np.unique(X.rep):
        tr = (X.rep != r).to_numpy()
        m = MODELS[mname]().fit(X[FEATS][tr], y[tr])
        a.append(roc_auc_score(y[~tr], m.predict_proba(X[FEATS][~tr])[:, 1]))
    return float(np.mean(a))
def main():
    out = []
    for ds, mname in [("retail", "logistic regression"), ("diabetes", "gradient boosting")]:
        D = pd.read_csv(f"results/e19_{ds}_features.csv")
        X = D[(D.layout == "spread1") & D.kind.isin(["share_row", "cover_row"])].reset_index(drop=True)
        y = (X.kind == "share_row").astype(int).to_numpy()
        rs = np.random.default_rng(2)
        perms = []
        for _ in range(N):
            yp = pd.Series(y).groupby(X.rep).transform(lambda s: rs.permutation(s.to_numpy())).to_numpy()
            perms.append(yp)
        obs = cv(X, y, mname)
        null = Parallel(n_jobs=2)(delayed(cv)(X, yp, mname) for yp in perms)
        out.append(dict(dataset=ds, layout="spread1", task="row shares vs row covers", detector=mname, AUC=round(obs, 3),
                        permutations=N, perm_p95=round(float(np.percentile(null, 95)), 3),
                        perm_p_value=round((1 + sum(v >= obs for v in null)) / (N + 1), 3)))
        print(out[-1], flush=True)
    pd.DataFrame(out).to_csv("results/e19_recheck.csv", index=False)
if __name__ == "__main__":
    main()
