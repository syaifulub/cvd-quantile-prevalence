# NHANES sensitivity analyses: (a) survey-design weights, (b) multiple imputation instead of complete cases.
# Expects the namespace of NHANES_external_validation.ipynb (cells 1, 5, 7, 9) in dict NH.
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from joblib import Parallel, delayed

SENS_REPS = ["Stratum-only", "Mean/SD", "Mean/SD–Categorical", "Median/IQR", "Quantile", "Quantile–Categorical"]


def wquantile(x, w, p):
    o = np.argsort(x); x, w = x[o], w[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(p, c, x)


def build_weighted(NH, d, groups, wcol="w"):
    """Design-weighted stratum summaries and prevalences (weights = WTMEC2YR / number of pooled cycles)."""
    CFG, RACE_LEVELS = NH["CFG"], NH["RACE_LEVELS"]; C = CFG["continuous"]
    rows, comp, yw, neff = [], [], [], []
    for gid in groups.index:
        s = d[d.gid == gid]; w = s[wcol].values; W = w / w.sum()
        r = {}
        for c in C:
            x = s[c].values.astype(float); m = (W * x).sum(); sd = np.sqrt((W * (x - m) ** 2).sum() * len(x) / (len(x) - 1))
            q25, q50, q75 = wquantile(x, w, [.25, .5, .75])
            r.update({f"{c}__mean": m, f"{c}__sd": sd, f"{c}__med": q50, f"{c}__iqr": q75 - q25,
                      f"{c}__q25": q25, f"{c}__q50": q50, f"{c}__q75": q75})
        rows.append(r)
        comp.append({f"{v}__p{cc}": (W * (s[v].values == cc)).sum() for v, cs in CFG["categorical"].items() for cc in cs})
        yw.append((W * s.CVD.values).sum()); neff.append(w.sum() ** 2 / (w ** 2).sum())
    F = pd.DataFrame(rows, index=groups.index); comp = pd.DataFrame(comp, index=groups.index)
    S = groups[["Sex", "age_bin", "Smoker"]].astype(float)
    S = S.join(pd.get_dummies(groups.RaceEthnicity.astype(int)).reindex(columns=RACE_LEVELS, fill_value=0).add_prefix("race_").astype(float))
    pick = lambda suf: F[[f"{c}__{t}" for c in C for t in suf]]
    R = {"Stratum-only": S, "Mean/SD": S.join(pick(["mean", "sd"])), "Mean/SD–Categorical": S.join(pick(["mean", "sd"])).join(comp),
         "Median/IQR": S.join(pick(["med", "iqr"])), "Quantile": S.join(pick(["q25", "q50", "q75"])),
         "Quantile–Categorical": S.join(pick(["q25", "q50", "q75"])).join(comp)}
    return {k: x.reset_index(drop=True) for k, x in R.items()}, np.array(yw), np.array(neff)


def multiply_impute(NH, M=5, seed=0):
    """Plausibility violations set to missing, continuous risk factors imputed by chained equations with posterior draws
    (CVD, age, sex, race, smoking, diabetes and antihypertensive medication as predictors). Returns M imputed frames."""
    CFG = NH["CFG"]; raw = pd.read_csv(NH["DATA"])
    d = raw[raw.Age.between(*CFG["age_range"])].copy()
    for c, (lo, hi) in CFG["plaus"].items():
        d.loc[~d[c].between(lo, hi), c] = np.nan
    d = d.dropna(subset=["SmokingStatus", "Diabetes", "RaceEthnicity", "Sex"]).copy()
    d["Smoker"] = (d.SmokingStatus == 2).astype(int); d["Sex"] = (d.Sex == 1).astype(int)
    cont = [c for c in CFG["continuous"] if c != "Age"]
    race = pd.get_dummies(d.RaceEthnicity.astype(int)).add_prefix("race_").astype(float)
    P = pd.concat([d[cont + ["Age", "Sex", "Smoker", "Diabetes", "BPmeds", "CVD"]].astype(float), race], axis=1)
    lo = np.array([CFG["plaus"][c][0] for c in cont] + [-np.inf] * (P.shape[1] - len(cont)))
    hi = np.array([CFG["plaus"][c][1] for c in cont] + [np.inf] * (P.shape[1] - len(cont)))
    out, miss = [], d[cont].isna().any(axis=1).mean()
    for m in range(M):
        imp = IterativeImputer(sample_posterior=True, max_iter=10, random_state=seed + m, min_value=lo, max_value=hi)
        X = imp.fit_transform(P.values); dm = d.copy(); dm[cont] = X[:, :len(cont)]; out.append(dm)
    return out, float(miss), len(d)


def strata(NH, d):
    CFG = NH["CFG"]; d = d.copy(); w = CFG["age_bin_width"]
    d["age_bin"] = np.floor(d.Age / w) * w + w / 2
    sizes = d.groupby(CFG["stratum"]).size().rename("n_g").reset_index()
    sizes = sizes[sizes.n_g >= CFG["n_min"]].reset_index(drop=True); sizes["gid"] = np.arange(len(sizes))
    d = d.merge(sizes[CFG["stratum"] + ["gid"]], on=CFG["stratum"])
    groups = sizes.set_index("gid"); groups["y"] = d.groupby("gid").CVD.mean()
    return d, groups


def cv_rmse(NH, REPS, y, R, seed0=1001, n_jobs=2):
    strat = pd.qcut(y, 5, labels=False, duplicates="drop")
    splits = [(r, tr, te) for r in range(R) for tr, te in
              StratifiedKFold(5, shuffle=True, random_state=seed0 + r).split(np.zeros(len(y)), strat)]
    def one(rep, lr):
        X = REPS[rep].values; P = np.full((R, len(y)), np.nan)
        for r, tr, te in splits:
            m = NH["LEARNERS"][lr](seed0 + r); m.fit(X[tr], y[tr]); P[r, te] = np.clip(m.predict(X[te]), 0, 1)
        return rep, lr, np.sqrt(np.nanmean((P - y) ** 2, axis=1))
    res = Parallel(n_jobs=n_jobs)(delayed(one)(rep, lr) for rep in REPS for lr in NH["LORDER"])
    return pd.DataFrame([dict(rep=a, learner=b, r=i, RMSE=v) for a, b, x in res for i, v in enumerate(x)])


if __name__ == "__main__":
    # Rebuild the external-validation namespace (cells 1, 5, 7, 9 of NHANES_external_validation.ipynb) and run both analyses.
    import json, re, pickle
    from pathlib import Path
    HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
    OUTD = ROOT / "outputs" / "nhanes_sensitivity"; OUTD.mkdir(parents=True, exist_ok=True)
    nb = json.load(open(HERE / "NHANES_external_validation.ipynb")); NH = {}
    for i in (1, 5, 7, 9):
        code = "".join(nb["cells"][i]["source"])
        if i == 1: code = re.sub(r'DATA\s*=.*', f'DATA = r"{ROOT / "data" / "NHANES_CVD_2011_2018.csv"}"', code, count=1)
        exec(code, NH)
    # (a) survey-design weights on the complete-case strata
    dw = NH["d"].copy(); dw["w"] = dw.WTMEC2YR / 4
    RW, yw, neff = build_weighted(NH, dw, NH["groups"])
    vw = yw * (1 - yw) / np.maximum(neff - 1, 1)
    print("weighted noise floor", round(float(np.sqrt(vw.mean())), 4))
    resW = cv_rmse(NH, RW, yw, R=10); resW.to_csv(OUTD / "nhanes_weighted_raw.csv", index=False)
    # (b) multiple imputation, M = 5, five CV repetitions per imputed dataset
    imps, miss, n = multiply_impute(NH, M=5, seed=0); res = []
    for m, dm in enumerate(imps):
        dmm, gm = strata(NH, dm); Rm = NH["build"](dmm, gm); Rm = {k: Rm[k] for k in SENS_REPS}
        r = cv_rmse(NH, Rm, gm.y.values, R=5); r["m"] = m; res.append(r)
    resM = pd.concat(res); resM.to_csv(OUTD / "nhanes_mi_raw.csv", index=False)
    for name, r in (("weighted", resW), ("multiple imputation", resM)):
        g = r.groupby(["rep", "learner"]).RMSE.mean().unstack().reindex(SENS_REPS)[NH["LORDER"]]
        print(name); print(g.round(4).to_string()); print("mean rank:", g.rank().mean(axis=1).round(2).to_dict())
