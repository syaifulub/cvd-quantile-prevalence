# Computational cost of the representations and learners on the primary dataset (Table S16).
# Run after Parts 1-4 of cvd_group_prevalence.py have been executed in the same namespace
# (needs indiv, groups, CFG, REPS, y_all, n_all, SPLITS, LEARNER_ORDER, fit_predict, kme_features).
import time
import numpy as np, pandas as pd
import threadpoolctl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

threadpoolctl.threadpool_limits(1)


def tmed(f, k=5):
    t = []
    for _ in range(k):
        t0 = time.perf_counter(); f(); t.append(time.perf_counter() - t0)
    return float(np.median(t))


cont = CFG["continuous"]
g = indiv.groupby("gid")[cont]
build = {"Mean/SD": tmed(lambda: g.agg(["mean", "std"])),
         "Moment": tmed(lambda: g.agg(["mean", "std", "skew", pd.Series.kurt])),
         "Quantile": tmed(lambda: g.quantile([.25, .5, .75])),
         "Kernel mean embedding": tmed(lambda: kme_features(indiv, CFG), 3)}
sp = [s for s in SPLITS if s[0] == 0]
rows = []
for rep, Z in REPS.items():
    X = Z.values
    for lr in LEARNER_ORDER:
        def run():
            for _, _, tr, te in sp:
                fit_predict(lr, X[tr], y_all[tr], n_all[tr], X[te], 1001, CFG)
        rows.append(dict(rep=rep, learner=lr, features=X.shape[1], cv_seconds=tmed(run, 3)))
feats = ["age_y", "gender", "height", "weight", "bmi", "ap_hi", "ap_lo", "cholesterol", "gluc", "smoke", "alco", "active"]
Xi, yi, gi = indiv[feats].values.astype(float), indiv["cardio"].values, indiv["gid"].values
gids = groups.index.values


def ind_ref(make):
    def run():
        for _, _, tr, te in sp:
            m = np.isin(gi, gids[tr]); make().fit(Xi[m], yi[m]).predict_proba(Xi[~m])
    return tmed(run, 3)


ref = {"Individual-level logistic regression": ind_ref(lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
       "Individual-level HistGB": ind_ref(lambda: HistGradientBoostingClassifier(random_state=0))}
pd.DataFrame(rows).to_csv(OUT / "timing_cv.csv", index=False)
pd.Series(build).to_csv(OUT / "timing_build.csv"); pd.Series(ref).to_csv(OUT / "timing_ref.csv")
print(build, ref)
