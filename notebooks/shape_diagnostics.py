# %% [markdown]
# # When do quartiles add information? Shape and quartile-novelty diagnostics
# Reproduces Sect. "Diagnostic analysis" / "When do quartiles add information?", Fig. 3 and Table S13.
# Run after the three main notebooks (it reads their per-repetition results) with the raw files available:
#   cardio_train.csv (Kaggle), z_alizadeh_sani.xlsx (UCI), data/NHANES_CVD_2011_2018.csv.

# %%
import re
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = HERE.parent
KAGGLE_CSV = ROOT / "cardio_train.csv"
NHANES_CSV = ROOT / "data" / "NHANES_CVD_2011_2018.csv"
ZA_XLSX = HERE / "z_alizadeh_sani.xlsx"
OUT = ROOT / "outputs" / "diagnostics"; OUT.mkdir(parents=True, exist_ok=True)
RES_K = ROOT / "outputs" / "tables" / "per_repetition_metrics_main.csv"
RES_N = ROOT / "outputs" / "nhanes" / "nhanes_per_repetition.csv"
RES_S = ROOT / "outputs" / "semisynthetic" / "sim_raw.csv"
LIN, NPAR = ["Ridge", "Fractional logit", "GP"], ["kNN", "RF", "Extra Trees", "GBM"]

# %% [markdown]
# ## Diagnostic functions

# %%
def stratum_stats(X):
    q = np.quantile(X, [0.25, 0.5, 0.75], axis=-2); m, s = X.mean(-2), X.std(-2, ddof=1); iqr = q[2] - q[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        bow = np.where(iqr > 0, (q[2] + q[0] - 2 * q[1]) / iqr, 0.0); spr = np.where(s > 0, iqr / (1.349 * s), 1.0)
    return dict(mean=m, median=q[1], bowley=bow, spread=spr)

def shape_diagnostics(ind, gid, cols, B=30, seed=0):
    """Noise-corrected share of between-stratum variance in the mean, median, Bowley skewness and IQR/(1.349 SD)."""
    rng = np.random.default_rng(seed); est, var = {}, {}
    for g in np.sort(ind[gid].unique()):
        X = ind.loc[ind[gid] == g, cols].to_numpy(float); n = len(X)
        st, bs = stratum_stats(X), stratum_stats(X[rng.integers(0, n, (B, n))])
        for k in st: est.setdefault(k, []).append(st[k]); var.setdefault(k, []).append(bs[k].var(0, ddof=1))
    est = {k: np.array(v) for k, v in est.items()}; var = {k: np.array(v) for k, v in var.items()}
    rows = []
    for j, c in enumerate(cols):
        r = dict(attribute=c)
        for k in est:
            vb = est[k][:, j].var(ddof=1); vs = var[k][:, j].mean()
            r[f"share_{k}"] = max(0.0, (vb - vs) / vb) if vb > 0 else 0.0
        rows.append(r)
    D = pd.DataFrame(rows); D["shape_info"] = (D.share_bowley + D.share_spread) / 2
    return D

def novelty(ind, gid, cols, B=30, seed=0):
    """Between-stratum variance of Q25/Q75 not linearly predictable from the stratum mean and SD,
    net of within-stratum sampling variance (bootstrap), as a share of the quartile's between-stratum variance."""
    rng = np.random.default_rng(seed); est, bs = [], []
    def st(A):
        q = np.quantile(A, [0.25, 0.75], axis=-2); return np.stack([A.mean(-2), A.std(-2, ddof=1), q[0], q[1]], -2)
    for g in np.sort(ind[gid].unique()):
        X = ind.loc[ind[gid] == g, cols].to_numpy(float); n = len(X)
        est.append(st(X)); bs.append(st(X[rng.integers(0, n, (B, n))]))
    E, Bt = np.array(est), np.array(bs); out = []
    for j, c in enumerate(cols):
        D1 = np.c_[np.ones(len(E)), E[:, 0, j], E[:, 1, j]]; r = dict(attribute=c)
        for qi, qn in ((2, "q25"), (3, "q75")):
            beta = np.linalg.lstsq(D1, E[:, qi, j], rcond=None)[0]; res = E[:, qi, j] - D1 @ beta
            resb = Bt[:, :, qi, j] - (beta[0] + beta[1] * Bt[:, :, 0, j] + beta[2] * Bt[:, :, 1, j]); vt = E[:, qi, j].var(ddof=1)
            r[f"nov_{qn}"] = max(0.0, (res.var(ddof=1) - resb.var(1, ddof=1).mean()) / vt) if vt > 0 else 0.0
            r[f"R2_{qn}"] = 1 - res.var() / E[:, qi, j].var() if vt > 0 else np.nan
        out.append(r)
    D = pd.DataFrame(out); D["novelty"] = (D.nov_q25 + D.nov_q75) / 2
    return D

def advantage(res, keys):
    """Relative RMSE reduction of Quantile over Mean/SD, averaged over repetitions, overall and by learner family."""
    m = res.groupby(keys + ["learner", "rep"]).RMSE.mean().unstack("rep")
    a = ((m["Mean/SD"] - m["Quantile"]) / m["Mean/SD"]).rename("a").reset_index()
    f = lambda L: a[a.learner.isin(L)].groupby(keys).a.mean() if keys else a[a.learner.isin(L)].a.mean()
    return (a.groupby(keys).a.mean() if keys else a.a.mean()), f(LIN), f(NPAR)

# %% [markdown]
# ## Primary dataset (strata exactly as in the main notebook)

# %%
ns = {}; src = (HERE / "cvd_group_prevalence.py").read_text().splitlines()[:349]
src = "\n".join(src).replace("plt.show()", "plt.close('all')")
src = re.sub(r'DATA_PATH\s*=.*', f'DATA_PATH = r"{KAGGLE_CSV}"', src, count=1)
exec(src, ns)
KCOLS = ["height", "weight", "bmi", "ap_hi", "ap_lo"]
SK, NK = shape_diagnostics(ns["indiv"], "gid", KCOLS), novelty(ns["indiv"], "gid", KCOLS)
# per-repetition RMSE: columns rep (representation), learner, r (CV repetition)
def adv_real(path):
    d = pd.read_csv(path)
    p = d[d.rep.isin(["Mean/SD", "Quantile"])].pivot_table(index=["learner", "r"], columns="rep", values="RMSE")
    a = ((p["Mean/SD"] - p["Quantile"]) / p["Mean/SD"]).groupby("learner").mean()
    return a.mean(), a[LIN].mean(), a[NPAR].mean()
AK = adv_real(RES_K)

# %% [markdown]
# ## NHANES (complete-case strata as in the external-validation notebook)

# %%
nb = __import__("json").load(open(HERE / "NHANES_external_validation.ipynb"))
nh = {}
for i in (1, 5, 7, 9):
    code = "".join(nb["cells"][i]["source"])
    if i == 1: code = re.sub(r'DATA\s*=.*', f'DATA = r"{NHANES_CSV}"', code, count=1)
    exec(code, nh)
NCOLS = ["BMI", "Waist", "SBP", "DBP", "HbA1c", "TotalChol", "HDL"]
SN, NN = shape_diagnostics(nh["d"], "gid", NCOLS), novelty(nh["d"], "gid", NCOLS)
AN = adv_real(RES_N)

# %% [markdown]
# ## Semi-synthetic simulation: regenerate the 50 data sets with the original seeds

# %%
sim = {}; s = (HERE / "semisynthetic_zalizadehsani.py").read_text().splitlines()[:172]
s = "\n".join(s).replace('"z_alizadeh_sani.xlsx"', repr(str(ZA_XLSX))).replace("plt.show()", "plt.close('all')")
exec(s, sim)
rows = []
for si, sn in enumerate(sim["SCENARIOS"]):
    for ds in range(10):
        ind, _ = sim["simulate_dataset"](sn, 10_000 * (si + 1) + ds)
        Dn, Ds = novelty(ind, "gid", sim["CONT"], seed=ds), shape_diagnostics(ind, "gid", sim["CONT"], seed=ds)
        rows.append(dict(scenario=sn, dataset=ds, novelty=Dn.novelty.mean(), shape_info=Ds.shape_info.mean(),
                         rel_mean=Ds.share_mean.mean(), rel_median=Ds.share_median.mean()))
SIMD = pd.DataFrame(rows).set_index(["scenario", "dataset"])
sr = pd.read_csv(RES_S)
A, Al, An = advantage(sr, ["scenario", "dataset"])
SIMD["A"], SIMD["A_lin"], SIMD["A_np"] = A, Al, An
SIMD = SIMD.reset_index()

# %% [markdown]
# ## Summary

# %%
real = pd.DataFrame([dict(setting="Kaggle", novelty=NK.novelty.mean(), shape_info=SK.shape_info.mean(), A=AK[0], A_lin=AK[1], A_np=AK[2]),
                     dict(setting="NHANES", novelty=NN.novelty.mean(), shape_info=SN.shape_info.mean(), A=AN[0], A_lin=AN[1], A_np=AN[2])])
print(real.round(3).to_string())
print(SIMD.groupby("scenario")[["novelty", "A", "A_lin", "A_np"]].mean().round(3).to_string())
print("within simulation, Spearman novelty vs A_lin:", spearmanr(SIMD.novelty, SIMD.A_lin))
pd.concat([NK.merge(SK, on="attribute").assign(setting="Kaggle"), NN.merge(SN, on="attribute").assign(setting="NHANES")]).to_csv(OUT / "diagnostics_by_attribute.csv", index=False)
real.to_csv(OUT / "diagnostics_real.csv", index=False); SIMD.to_csv(OUT / "diagnostics_simulation.csv", index=False)

# %% [markdown]
# ## Uncertainty of the novelty (Table S15): outer bootstrap over strata and sensitivity to B

# %%
def stats_arrays(ind, gid, cols, B, seed):
    rng = np.random.default_rng(seed); E, Bt = [], []
    def st(A):
        q = np.quantile(A, [0.25, 0.75], axis=-2); return np.stack([A.mean(-2), A.std(-2, ddof=1), q[0], q[1]], -2)
    for g in np.sort(ind[gid].unique()):
        X = ind.loc[ind[gid] == g, cols].to_numpy(float); n = len(X)
        E.append(st(X)); Bt.append(st(X[rng.integers(0, n, (B, n))]))
    return np.array(E), np.array(Bt)

def novelty_from(E, Bt):
    out = []
    for j in range(E.shape[-1]):
        D1 = np.c_[np.ones(len(E)), E[:, 0, j], E[:, 1, j]]; v = []
        for qi in (2, 3):
            y = E[:, qi, j]; vt = y.var(ddof=1)
            if vt <= 0: v.append(0.0); continue
            beta = np.linalg.lstsq(D1, y, rcond=None)[0]; res = y - D1 @ beta
            resb = Bt[:, :, qi, j] - (beta[0] + beta[1] * Bt[:, :, 0, j] + beta[2] * Bt[:, :, 1, j])
            v.append(max(0.0, (res.var(ddof=1) - resb.var(1, ddof=1).mean()) / vt))
        out.append(np.mean(v))
    return np.array(out)

def outer_ci(E, Bt, R=1000, seed=0, idx=None):
    rng = np.random.default_rng(seed); vals = []
    for _ in range(R):
        i = rng.integers(0, len(E), len(E)); nv = novelty_from(E[i], Bt[i]); vals.append(nv.mean() if idx is None else nv[idx].mean())
    return np.percentile(vals, [2.5, 97.5])

rows = []
for name, ind, cols, bp in [("Kaggle", ns["indiv"], KCOLS, [3, 4]), ("NHANES", nh["d"], NCOLS, [2, 3])]:
    for B in (30, 100, 200):
        for sd in (0, 1, 2):
            E, Bt = stats_arrays(ind, "gid", cols, B, sd); nv = novelty_from(E, Bt)
            r = dict(setting=name, B=B, seed=sd, novelty=nv.mean(), nov_bp=nv[bp].mean())
            if B == 200 and sd == 0:
                r["ci_lo"], r["ci_hi"] = outer_ci(E, Bt); r["bp_lo"], r["bp_hi"] = outer_ci(E, Bt, idx=bp)
            rows.append(r)
pd.DataFrame(rows).to_csv(OUT / "novelty_bootstrap_real.csv", index=False)
rows = []
for si, sn in enumerate(sim["SCENARIOS"]):
    for ds in range(10):
        ind, _ = sim["simulate_dataset"](sn, 10_000 * (si + 1) + ds)
        E, Bt = stats_arrays(ind, "gid", sim["CONT"], 100, ds); lo, hi = outer_ci(E, Bt, R=500, seed=ds)
        rows.append(dict(scenario=sn, dataset=ds, novelty_B100=novelty_from(E, Bt).mean(), ci_lo=lo, ci_hi=hi))
pd.DataFrame(rows).to_csv(OUT / "novelty_bootstrap_sim.csv", index=False)
