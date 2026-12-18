# %% [markdown]
# # Group-level CVD prevalence from aggregated data — representation × learner benchmark (no tuning)
#
# All learners use fixed, pre-specified default settings; no hyperparameter optimization is performed.
# The notebook produces every table, figure, and number needed for the Results and Discussion.
#
# | Part | Content |
# |---|---|
# | 1 | Configuration and learner specification table |
# | 2 | Data, plausibility filtering, population groups, binomial noise floor |
# | 3 | Eight group representations (incl. kernel mean embedding) and seven learners |
# | 4 | Repeated cross-validation of all representation × learner pairs + individual-level references |
# | 5 | Result tables, recovery ratio, statistical tests, group-size tertiles |
# | 6 | Figures |
# | 7 | Block permutation importance and out-of-fold SHAP (GP, RF) |
# | 8 | Sensitivity analyses |
# | 9 | Supplementary: why fixed defaults (RF tuning landscape vs. CV noise) |
# | 10 | Key numbers for writing |
#
# **Run:** put `cardiovascular_disease_dataset_1.csv` next to the notebook and run all cells.
# Total runtime on a single CPU core is roughly 30–60 min; results are cached in `outputs/cache/`.

# %%
import os, json, time, pickle, hashlib, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import sklearn
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
                              HistGradientBoostingClassifier)
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
try:
    display
except NameError:
    display = print
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
print("numpy", np.__version__, "| pandas", pd.__version__, "| scikit-learn", sklearn.__version__)

# %% [markdown]
# ## Part 1 — Configuration

# %%
DATA_PATH = "cardiovascular_disease_dataset_1.csv"
OUT = Path("outputs")
N_JOBS = -1
RUN_SENSITIVITY = True
RUN_TUNING_LANDSCAPE = True

CFG = dict(
    filter=dict(ap_hi=(80, 250), ap_lo=(40, 160), height=(120, 220), weight=(30, 200), hi_gt_lo=True),
    stratum=["gender", "age_bin", "smoke", "active", "gluc"],
    age_bin_width=2, n_min=30,
    continuous=["age_y", "height", "weight", "bmi", "ap_hi", "ap_lo"],
    categorical={"cholesterol": [2, 3], "alco": [1]},
    quantiles=(0.25, 0.50, 0.75),
    kme_dim=100, kme_seed=0,                     # random Fourier features for the kernel mean embedding
    R=10, K_out=5, seed0=1001,
    case_weight="none",                          # "none" | "sqrt" | "n" (learners that accept sample weights)
    scheme="random", age_block_years=6,
    importance_repeats=20, n_boot=10000,
)
TAB, FIG, CACHE = OUT / "tables", OUT / "figures", OUT / "cache"
for d in (TAB, FIG, CACHE):
    d.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ### Helpers

# %%
def tex_escape(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
        s = s.replace(a, b)
    return s.replace("±", r"$\pm$").replace("–", "--").replace("ρ", r"$\rho$")

def save_table(df, name, caption="", label=None, index=True):
    df.to_csv(TAB / f"{name}.csv", index=index)
    d = df.reset_index() if index else df.copy()
    cols = list(d.columns)
    lines = [r"\begin{table}[t]", rf"\caption{{{tex_escape(caption)}}}\label{{{label or 'tab:' + name}}}",
             r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}" + "l" * len(cols) + "}",
             r"\toprule", " & ".join(tex_escape(c) for c in cols) + r" \\", r"\midrule"]
    lines += [" & ".join(tex_escape(v) for v in row.values) + r" \\" for _, row in d.iterrows()]
    lines += [r"\botrule", r"\end{tabular*}", r"\end{table}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines))
    return df

def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight"); fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.show()

def pm(m, s, nd=4):
    return f"{m:.{nd}f} ± {s:.{nd}f}"

# %% [markdown]
# ## Part 2 — Data, filtering, groups, noise floor

# %%
raw = pd.read_csv(DATA_PATH, sep=None, engine="python")
if "id" in raw.columns:
    raw = raw.drop(columns="id")
desc = pd.DataFrame({
    "Records": [len(raw)], "CVD prevalence": [round(raw.cardio.mean(), 4)],
    "Gender 1 / 2": [f"{(raw.gender==1).sum()} / {(raw.gender==2).sum()}"],
    "Age (years), mean ± SD": [pm((raw.age/365.25).mean(), (raw.age/365.25).std(), 1)],
    "Cholesterol 1/2/3": ["/".join(str(raw.cholesterol.eq(c).sum()) for c in (1, 2, 3))],
    "Glucose 1/2/3": ["/".join(str(raw.gluc.eq(c).sum()) for c in (1, 2, 3))],
    "Smoke / Alco / Active (%)": [f"{100*raw.smoke.mean():.1f} / {100*raw.alco.mean():.1f} / {100*raw.active.mean():.1f}"],
}).T.rename(columns={0: "Value"})
save_table(desc, "data_description", "Description of the raw dataset.")
desc

# %%
def prepare(raw, cfg):
    f = cfg["filter"]; d = raw.copy()
    m = (d.ap_hi.between(*f["ap_hi"]) & d.ap_lo.between(*f["ap_lo"]) &
         d.height.between(*f["height"]) & d.weight.between(*f["weight"]))
    if f["hi_gt_lo"]:
        m &= d.ap_hi > d.ap_lo
    d = d[m].copy(); n_filtered = len(d)
    d["age_y"] = d.age / 365.25
    w = cfg["age_bin_width"]; d["age_bin"] = np.floor(d.age_y / w) * w + w / 2
    d["bmi"] = d.weight / (d.height / 100) ** 2
    key = cfg["stratum"]
    sizes = d.groupby(key).size().rename("n_g").reset_index()
    sizes = sizes[sizes.n_g >= cfg["n_min"]].reset_index(drop=True); sizes["gid"] = np.arange(len(sizes))
    d = d.merge(sizes[key + ["gid"]], on=key, how="inner")
    groups = sizes.set_index("gid").copy(); groups["y"] = d.groupby("gid").cardio.mean()
    return d, groups, dict(raw=len(raw), filtered=n_filtered, in_groups=len(d), groups=len(groups))

indiv, groups, flow = prepare(raw, CFG)
y_all, n_all = groups.y.values, groups.n_g.values
save_table(pd.DataFrame([flow]).T.rename(columns={0: "Count"}), "data_flow", "Records retained at each preprocessing step.")
gs = pd.DataFrame({"Statistic": ["Groups", "Group size min / median / max", "Group size mean",
                                 "Prevalence min / median / max", "Prevalence mean (SD)"],
                   "Value": [len(groups), f"{n_all.min()} / {int(np.median(n_all))} / {n_all.max()}", f"{n_all.mean():.1f}",
                             f"{y_all.min():.3f} / {np.median(y_all):.3f} / {y_all.max():.3f}",
                             f"{y_all.mean():.3f} ({y_all.std(ddof=1):.3f})"]})
save_table(gs, "group_summary", "Summary of the retained population groups.", index=False)
groups.reset_index().to_csv(TAB / "supplementary_group_keys.csv", index=False)
print(flow); gs

# %%
def noise_floor(y, n):
    v = y * (1 - y) / (n - 1)
    rmse_f = np.sqrt(v.mean()); wrmse_f = np.sqrt((n * v).sum() / n.sum())
    return dict(RMSE_floor=rmse_f, WRMSE_floor=wrmse_f, R2_max=1 - rmse_f ** 2 / y.var(ddof=0))

FLOOR = noise_floor(y_all, n_all)
save_table(pd.DataFrame([FLOOR]).T.rename(columns={0: "Value"}).round(4), "noise_floor",
           "Irreducible binomial sampling error of the observed prevalences.")
FLOOR

# %%
fig, ax = plt.subplots(1, 3, figsize=(10, 3))
ax[0].hist(n_all, bins=np.logspace(np.log10(30), np.log10(n_all.max()), 20), color="#4C72B0")
ax[0].set_xscale("log"); ax[0].set_xlabel("Group size $n_g$ (log)"); ax[0].set_ylabel("Groups")
ax[1].hist(y_all, bins=20, color="#DD8452"); ax[1].set_xlabel("Observed prevalence $y_g$")
for gval, mk in [(1, "o"), (2, "s")]:
    sub = groups[groups.gender == gval]
    ax[2].scatter(sub.age_bin, sub.y, s=np.sqrt(sub.n_g) * 2, alpha=.5, marker=mk, label=f"gender={gval}")
ax[2].set_xlabel("Age-bin midpoint (years)"); ax[2].set_ylabel("$y_g$"); ax[2].legend(frameon=False)
save_fig(fig, "fig_group_descriptives")

# %% [markdown]
# ## Part 3 — Representations and learners
#
# **Representations.** Every representation contains the stratum descriptor (5 features). The kernel mean embedding
# (KME) is the distribution-regression representation of Szabó et al.: the within-group mean of random Fourier features
# of the standardized non-stratifying individual attributes (Gaussian kernel, median-heuristic bandwidth, fixed seed).
# Standardization constants and the bandwidth use no outcome information.

# %%
REP_ORDER = ["Stratum-only", "Mean/SD", "Mean/SD–Categorical", "Moment", "Moment–Categorical",
             "Quantile", "Quantile–Categorical", "Kernel mean embedding"]
PROPOSED = "Quantile–Categorical"

def kme_features(indiv, cfg):
    cols = cfg["continuous"]
    Z = indiv[cols].astype(float).values
    Z = (Z - Z.mean(0)) / Z.std(0)
    cat = np.column_stack([(indiv[v] == c).astype(float).values for v, cs in cfg["categorical"].items() for c in cs])
    Z = np.column_stack([Z, cat])
    rng = np.random.default_rng(cfg["kme_seed"])
    sub = Z[rng.choice(len(Z), min(2000, len(Z)), replace=False)]
    dist = np.sqrt(((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1))
    sigma = np.median(dist[np.triu_indices(len(sub), 1)])
    W = rng.normal(0, 1 / sigma, (Z.shape[1], cfg["kme_dim"])); b = rng.uniform(0, 2 * np.pi, cfg["kme_dim"])
    phi = np.sqrt(2 / cfg["kme_dim"]) * np.cos(Z @ W + b)
    emb = pd.DataFrame(phi, index=indiv.index, columns=[f"kme__{j:03d}" for j in range(cfg["kme_dim"])])
    emb["gid"] = indiv.gid.values
    return emb.groupby("gid").mean(), sigma

def build_representations(indiv, groups, cfg):
    g = indiv.groupby("gid"); C = cfg["continuous"]
    S = groups[cfg["stratum"]].astype(float)
    mean, sd = g[C].mean().add_suffix("__mean"), g[C].std(ddof=1).add_suffix("__sd")
    sk = g[C].agg(lambda s: stats.skew(s, bias=False)).add_suffix("__skew").fillna(0.0)
    qs = pd.concat([g[C].quantile(q).add_suffix(f"__q{int(round(q*100)):02d}") for q in cfg["quantiles"]], axis=1)
    comp = pd.DataFrame({f"{v}__p{c}": g[v].apply(lambda s, c=c: (s == c).mean())
                         for v, cs in cfg["categorical"].items() for c in cs})
    kme, sigma = kme_features(indiv, cfg)
    reps = {"Stratum-only": S, "Mean/SD": S.join(mean).join(sd), "Mean/SD–Categorical": S.join(mean).join(sd).join(comp),
            "Moment": S.join(mean).join(sd).join(sk), "Moment–Categorical": S.join(mean).join(sd).join(sk).join(comp),
            "Quantile": S.join(qs), "Quantile–Categorical": S.join(qs).join(comp),
            "Kernel mean embedding": S.join(kme)}
    return {k: v.loc[groups.index].reset_index(drop=True) for k, v in reps.items()}, sigma

REPS, KME_SIGMA = build_representations(indiv, groups, CFG)
# derived group-level dataset (all summaries of every stratum) for the data/code repository
_all = pd.concat([REPS[r] for r in REP_ORDER], axis=1); _all = _all.loc[:, ~_all.columns.duplicated()]
pd.concat([groups.reset_index()[["gid"] + CFG["stratum"] + ["n_g", "y"]], _all.drop(columns=CFG["stratum"])], axis=1) \
  .to_csv(TAB / "group_level_dataset.csv", index=False)
rep_tab = pd.DataFrame({"Representation": REP_ORDER, "Features": [REPS[r].shape[1] for r in REP_ORDER]})
save_table(rep_tab, "representations_dimensions", f"Number of features per representation (KME bandwidth σ = {KME_SIGMA:.3f}).", index=False)
rep_tab

# %% [markdown]
# **Learners (all with fixed default settings, no tuning).** Unbounded learners (ridge, kNN, GP) are truncated to [0, 1].
# The fractional-logit model is a logistic regression fitted to group proportions by quasi-likelihood
# (each group contributes a positive row with weight $y_g$ and a negative row with weight $1-y_g$).

# %%
class FractionalLogit(BaseEstimator, RegressorMixin):
    """Quasi-binomial (fractional) logistic regression with L2 penalty (Papke & Wooldridge 1996 style)."""
    def __init__(self, C=1.0):
        self.C = C
    def fit(self, X, y, sample_weight=None):
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        Xd = np.vstack([X, X]); yd = np.r_[np.ones(len(y)), np.zeros(len(y))]; wd = np.r_[w * y, w * (1 - y)]
        self.model_ = LogisticRegression(C=self.C, max_iter=5000).fit(Xd, yd, sample_weight=wd)
        return self
    def predict(self, X):
        return self.model_.predict_proba(X)[:, 1]

LEARNERS = {
    "Ridge": lambda s: Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=1.0))]),
    "Fractional logit": lambda s: Pipeline([("sc", StandardScaler()), ("m", FractionalLogit(C=1.0))]),
    "kNN": lambda s: Pipeline([("sc", StandardScaler()), ("m", KNeighborsRegressor(n_neighbors=5))]),
    "GP": lambda s: Pipeline([("sc", StandardScaler()), ("m", GaussianProcessRegressor(
        kernel=ConstantKernel() * RBF() + WhiteKernel(), normalize_y=True, random_state=s))]),
    "RF": lambda s: Pipeline([("m", RandomForestRegressor(random_state=s, n_jobs=1))]),
    "Extra Trees": lambda s: Pipeline([("m", ExtraTreesRegressor(random_state=s, n_jobs=1))]),
    "GBM": lambda s: Pipeline([("m", GradientBoostingRegressor(random_state=s))]),
}
LEARNER_ORDER = list(LEARNERS)
WEIGHTABLE = {"Ridge", "Fractional logit", "RF", "Extra Trees", "GBM"}

learner_spec = pd.DataFrame([
    ["Ridge", "Linear, L2 penalty α = 1.0, standardized features"],
    ["Fractional logit", "Quasi-binomial logistic, L2 penalty C = 1.0, standardized features"],
    ["kNN", "k = 5, uniform weights, Euclidean, standardized features"],
    ["GP", "Constant × RBF + White kernel, ML-II fitted, normalize_y, standardized features"],
    ["RF", "scikit-learn defaults: 100 trees, max_features = 1.0, unrestricted depth, bootstrap"],
    ["Extra Trees", "scikit-learn defaults: 100 trees, max_features = 1.0, unrestricted depth"],
    ["GBM", "scikit-learn defaults: 100 trees, depth 3, learning rate 0.1, squared loss"]],
    columns=["Learner", "Fixed specification"])
save_table(learner_spec, "learner_specification", "Learners and their fixed (untuned) specifications.", index=False)
learner_spec

# %%
def fit_predict(learner, Xtr, ytr, ntr, Xte, seed, cfg):
    model = LEARNERS[learner](seed)
    kw = {}
    if cfg["case_weight"] != "none" and learner in WEIGHTABLE:
        w = np.sqrt(ntr) if cfg["case_weight"] == "sqrt" else ntr.astype(float)
        kw = {"m__sample_weight": w}
    model.fit(Xtr, ytr, **kw)
    return model, np.clip(model.predict(Xte), 0, 1)

def metrics(y, p, n, floor):
    e = y - p; w = n / n.sum()
    rmse, wrmse = np.sqrt(np.mean(e ** 2)), np.sqrt(np.sum(w * e ** 2))
    ape = np.where(y == 0, np.pi / 2, np.arctan(np.abs(e / np.where(y == 0, 1, y))))
    X = np.c_[np.ones_like(p), p]; sw = np.sqrt(n)
    beta = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    return dict(RMSE=rmse, WRMSE=wrmse, MAE=np.mean(np.abs(e)), WMAE=np.sum(w * np.abs(e)),
                R2=1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2), MAAPE=np.mean(ape),
                cal_intercept=beta[0], cal_slope=beta[1],
                RMSE_exc=np.sqrt(max(rmse ** 2 - floor["RMSE_floor"] ** 2, 0)),
                WRMSE_exc=np.sqrt(max(wrmse ** 2 - floor["WRMSE_floor"] ** 2, 0)))

def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))

# %% [markdown]
# ## Part 4 — Repeated cross-validation (R × K-fold, stratified by prevalence quintile)

# %%
def make_splits(y, groups, cfg):
    if cfg["scheme"] == "ageblock":
        block = np.floor(groups.age_bin.values / cfg["age_block_years"]).astype(int)
        return [(0, k, np.where(block != b)[0], np.where(block == b)[0]) for k, b in enumerate(np.unique(block))]
    strat = pd.qcut(y, 5, labels=False, duplicates="drop"); out = []
    for r in range(cfg["R"]):
        skf = StratifiedKFold(cfg["K_out"], shuffle=True, random_state=cfg["seed0"] + r)
        out += [(r, k, tr, te) for k, (tr, te) in enumerate(skf.split(np.zeros(len(y)), strat))]
    return out

def block_importance(model, Xte, yte, cols, cfg, rng):
    base = rmse(yte, np.clip(model.predict(Xte), 0, 1)); blocks = {}
    for c in cols:
        blocks.setdefault(c.split("__")[0], []).append(cols.index(c))
    res = {}
    for blk, idx in blocks.items():
        d = []
        for _ in range(cfg["importance_repeats"]):
            Xp = Xte.copy(); perm = rng.permutation(len(Xte)); Xp[:, idx] = Xte[perm][:, idx]
            d.append(rmse(yte, np.clip(model.predict(Xp), 0, 1)) - base)
        res[blk] = float(np.mean(d))
    return res

def run_combo(setting, rep, learner, X, y, n, cols, splits, cfg, want_imp):
    """All outer folds of one representation × learner pair (one cache file per pair)."""
    path = CACHE / setting / f"{rep.replace('/', '-')}__{learner}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    folds = []
    for r, k, tr, te in splits:
        t0 = time.time(); seed = cfg["seed0"] + r
        model, pred = fit_predict(learner, X[tr], y[tr], n[tr], X[te], seed, cfg)
        imp = block_importance(model, X[te], y[te], cols, cfg, np.random.default_rng(seed + k)) if want_imp else None
        folds.append(dict(r=r, k=k, te=te, pred=pred, seconds=time.time() - t0, outer_rmse=rmse(y[te], pred), importance=imp))
    res = dict(setting=setting, rep=rep, learner=learner, folds=folds)
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(pickle.dumps(res))
    return res

def run_grid(setting, plan, reps, y, n, splits, cfg, imp_for=()):
    t0 = time.time()
    out = Parallel(n_jobs=N_JOBS, verbose=2)(
        delayed(run_combo)(setting, rep, lr, reps[rep].values, y, n, list(reps[rep].columns), splits, cfg, (rep, lr) in imp_for)
        for rep, lr in plan)
    print(f"[{setting}] {len(plan)} representation × learner pairs in {(time.time()-t0)/60:.1f} min")
    return out

SPLITS = make_splits(y_all, groups, CFG)
PLAN = [(rep, lr) for rep in REP_ORDER for lr in LEARNER_ORDER]
IMP_FOR = [(PROPOSED, lr) for lr in LEARNER_ORDER]
RAW_MAIN = run_grid("main", PLAN, REPS, y_all, n_all, SPLITS, CFG, imp_for=IMP_FOR)

# %% [markdown]
# ### Individual-level references (upper bound; trained only on individuals of training groups)

# %%
IND_FEATS = ["gender", "age_y", "smoke", "active", "gluc", "height", "weight", "bmi", "ap_hi", "ap_lo", "cholesterol", "alco"]
REF_ORDER = ["Weighted mean", "Individual LR", "Individual GB"]

def run_reference(splits, cfg):
    path = CACHE / "main" / "REFERENCES.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    out = {k: dict(setting="main", rep=k, learner="Reference", folds=[]) for k in REF_ORDER}
    for r, k, tr, te in splits:
        preds = {"Weighted mean": np.full(len(te), np.average(y_all[tr], weights=n_all[tr]))}
        dtr, dte = indiv[indiv.gid.isin(tr)], indiv[indiv.gid.isin(te)]
        for name, mdl in {"Individual LR": Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=2000))]),
                          "Individual GB": HistGradientBoostingClassifier(random_state=cfg["seed0"] + r)}.items():
            mdl.fit(dtr[IND_FEATS], dtr.cardio)
            pr = pd.Series(mdl.predict_proba(dte[IND_FEATS])[:, 1], index=dte.index).groupby(dte.gid).mean()
            preds[name] = pr.loc[te].values
        for name, p in preds.items():
            out[name]["folds"].append(dict(r=r, k=k, te=te, pred=p, seconds=np.nan, outer_rmse=rmse(y_all[te], p), importance=None))
    res = list(out.values()); path.write_bytes(pickle.dumps(res))
    return res

t0 = time.time(); RAW_REF = run_reference(SPLITS, CFG); print(f"references: {(time.time()-t0)/60:.1f} min")

# %% [markdown]
# ## Part 5 — Tables and statistics
# Metrics are computed per repetition from the pooled out-of-fold predictions of all groups.

# %%
def assemble(raw_list, G, R):
    res = {}
    for x in raw_list:
        P = np.full((R, G), np.nan)
        for f in x["folds"]:
            P[f["r"], f["te"]] = f["pred"]
        res[(x["rep"], x["learner"])] = dict(P=P, folds=x["folds"])
    return res

def per_rep_metrics(res, y, n, floor):
    rows = []
    for (rep, lr), e in res.items():
        for r in range(e["P"].shape[0]):
            if not np.isnan(e["P"][r]).any():
                rows.append(dict(rep=rep, learner=lr, r=r, **metrics(y, e["P"][r], n, floor)))
    return pd.DataFrame(rows)

RES = assemble(RAW_MAIN + RAW_REF, len(y_all), CFG["R"])
M = per_rep_metrics(RES, y_all, n_all, FLOOR)
best_ref = M[M.rep.isin(["Individual LR", "Individual GB"])].groupby("rep").RMSE.mean().idxmin()
print("best individual-level reference:", best_ref)

def add_recovery(M):
    M = M.copy(); ref = {c: M[M.rep == best_ref].set_index("r")[c] for c in ("RMSE_exc", "WRMSE_exc")}
    for c in ("RMSE_exc", "WRMSE_exc"):
        S = M[M.rep == "Stratum-only"].set_index(["learner", "r"])[c]
        def rho(row):
            if row.learner == "Reference" or (row.learner, row.r) not in S.index: return np.nan
            den = S[(row.learner, row.r)] - ref[c][row.r]
            return (S[(row.learner, row.r)] - row[c]) / den if den != 0 else np.nan
        M["rho_" + c.split("_")[0]] = M.apply(rho, axis=1)
    return M

M = add_recovery(M)
M.to_csv(TAB / "per_repetition_metrics_main.csv", index=False)

# %% [markdown]
# ### Main tables: RMSE (primary) and WRMSE (secondary), representation × learner

# %%
def grid_table(metric, nd=4):
    g = M[M.learner != "Reference"].groupby(["rep", "learner"])[metric]
    mu, sd = g.mean().unstack("learner"), g.std(ddof=1).unstack("learner")
    t = pd.DataFrame({lr: [pm(mu.loc[r, lr], sd.loc[r, lr], nd) for r in REP_ORDER] for lr in LEARNER_ORDER}, index=REP_ORDER)
    t.index.name = "Representation"
    return t, mu.loc[REP_ORDER, LEARNER_ORDER]

T_RMSE, MU_RMSE = grid_table("RMSE")
T_WRMSE, MU_WRMSE = grid_table("WRMSE")
T_R2, MU_R2 = grid_table("R2", 3)
T_RHO, MU_RHO = grid_table("rho_RMSE", 3)
save_table(T_RMSE, "table_rmse_grid", f"Stratum-level RMSE (mean ± SD over {CFG['R']} repetitions). Noise floor {FLOOR['RMSE_floor']:.4f}.")
save_table(T_WRMSE, "table_wrmse_grid", f"Population-weighted WRMSE. Noise floor {FLOOR['WRMSE_floor']:.4f}.")
save_table(T_R2, "table_r2_grid", f"R² (mean ± SD). Attainable maximum R² = {FLOOR['R2_max']:.3f}.")
save_table(T_RHO, "table_recovery_grid", f"Aggregation-loss recovery ratio ρ (RMSE scale) relative to Stratum-only of the same learner and to {best_ref}.")
ref_tab = pd.DataFrame([{**{"Reference": r}, **{c: pm(M[M.rep == r][c].mean(), M[M.rep == r][c].std(ddof=1), 3 if c == "R2" else 4)
                                                  for c in ("RMSE", "WRMSE", "MAE", "R2")}} for r in REF_ORDER])
save_table(ref_tab, "table_references", "Lower (weighted mean) and upper (individual-level) references.", index=False)
display(T_RMSE); display(ref_tab)

# %%
# full metric table for the proposed representation across learners, and all metrics for every pair (long format)
COLS = ["RMSE", "MAE", "R2", "WRMSE", "WMAE", "MAAPE", "RMSE_exc", "rho_RMSE", "cal_slope"]
def summary_rows(keys):
    rows = []
    for rep, lr in keys:
        s = M[(M.rep == rep) & (M.learner == lr)]
        rows.append({"Representation": rep, "Learner": lr,
                     **{c: (pm(s[c].mean(), s[c].std(ddof=1), 3 if c in ("R2", "rho_RMSE", "cal_slope") else 4)
                            if s[c].notna().any() else "–") for c in COLS}})
    return pd.DataFrame(rows)
T_PROP = summary_rows([(PROPOSED, lr) for lr in LEARNER_ORDER])
save_table(T_PROP, "table_proposed_all_metrics", f"All metrics for the {PROPOSED} representation across learners.", index=False)
summary_rows(PLAN).to_csv(TAB / "table_all_pairs_all_metrics.csv", index=False)
T_PROP

# %% [markdown]
# ### Statistical tests
# * Within each learner: Friedman test over the 8 representations (repetitions as blocks).
# * Pre-specified contrasts (per learner): proposed vs Stratum-only, Mean/SD–Categorical, Moment–Categorical, Quantile,
#   and Kernel mean embedding. Wilcoxon signed-rank (exact), Holm-corrected within learner × metric;
#   corrected resampled t-test (Nadeau & Bengio) on fold-level RMSE; percentile bootstrap CI of the median difference.
# * Across learners: Friedman over learners for the proposed representation.

# %%
def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty_like(p); run = 0
    for i, idx in enumerate(order):
        run = max(run, (len(p) - i) * p[idx]); adj[idx] = min(run, 1.0)
    return adj

def boot_ci(d, nb, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile(np.median(rng.choice(d, (nb, len(d))), axis=1), [2.5, 97.5])

def fold_rmse(key):
    return np.array([f["outer_rmse"] for f in sorted(RES[key]["folds"], key=lambda f: (f["r"], f["k"]))])

def nadeau_bengio(a, b):
    d = a - b; J = len(d); n_te = len(y_all) / CFG["K_out"]; n_tr = len(y_all) - n_te
    if J < 2 or np.var(d, ddof=1) == 0: return np.nan
    t = d.mean() / np.sqrt((1 / J + n_te / n_tr) * np.var(d, ddof=1))
    return float(2 * stats.t.sf(abs(t), J - 1))

COMPARATORS = ["Stratum-only", "Mean/SD–Categorical", "Moment–Categorical", "Quantile", "Kernel mean embedding"]
rows = []
for lr in LEARNER_ORDER:
    for metric in ("RMSE", "WRMSE"):
        A = M[(M.rep == PROPOSED) & (M.learner == lr)].set_index("r")[metric]
        block = []
        for b in COMPARATORS:
            B = M[(M.rep == b) & (M.learner == lr)].set_index("r")[metric]
            d = (A - B.loc[A.index]).values
            pw = stats.wilcoxon(d, method="exact").pvalue if np.any(d != 0) else 1.0
            ci = boot_ci(d, CFG["n_boot"])
            block.append(dict(Learner=lr, Metric=metric, Comparator=b, Proposed=A.mean(), Comparator_mean=B.mean(),
                              median_diff=np.median(d), CI95_low=ci[0], CI95_high=ci[1], wins=int((d < 0).sum()), R=len(d),
                              p_wilcoxon=pw,
                              p_NB=nadeau_bengio(fold_rmse((PROPOSED, lr)), fold_rmse((b, lr))) if metric == "RMSE" else np.nan))
        ph = holm([x["p_wilcoxon"] for x in block])
        for x, p in zip(block, ph):
            x["p_holm"] = p; rows.append(x)
STATS = pd.DataFrame(rows)
STATS.to_csv(TAB / "stats_contrasts_raw.csv", index=False)

fmt = STATS.copy()
fmt["Δ median [95% CI]"] = [f"{m:+.4f} [{a:+.4f}, {b:+.4f}]" for m, a, b in zip(fmt.median_diff, fmt.CI95_low, fmt.CI95_high)]
fmt["wins"] = [f"{w}/{r}" for w, r in zip(fmt.wins, fmt.R)]
for c in ("p_holm", "p_NB"):
    fmt[c] = fmt[c].map(lambda v: "–" if pd.isna(v) else ("<0.001" if v < 1e-3 else f"{v:.3f}"))
fmt = fmt[["Learner", "Metric", "Comparator", "Δ median [95% CI]", "wins", "p_holm", "p_NB"]]
save_table(fmt[fmt.Metric == "RMSE"].drop(columns="Metric"), "table_stats_rmse",
           f"{PROPOSED} minus comparator, RMSE (negative = proposed better). Wins = repetitions in which the proposed representation "
           "had lower error. p_holm: exact Wilcoxon, Holm-corrected within learner; p_NB: corrected resampled t-test on fold-level RMSE.",
           index=False)
save_table(fmt[fmt.Metric == "WRMSE"].drop(columns=["Metric", "p_NB"]), "table_stats_wrmse",
           f"{PROPOSED} minus comparator, WRMSE (secondary estimand).", index=False)

fr = []
for lr in LEARNER_ORDER:
    for metric in ("RMSE", "WRMSE"):
        tab = pd.concat([M[(M.rep == r) & (M.learner == lr)].set_index("r")[metric].rename(r) for r in REP_ORDER], axis=1)
        fr.append(dict(Test=f"Representations | {lr} | {metric}", p=stats.friedmanchisquare(*[tab[c] for c in tab]).pvalue))
for metric in ("RMSE", "WRMSE"):
    tab = pd.concat([M[(M.rep == PROPOSED) & (M.learner == lr)].set_index("r")[metric].rename(lr) for lr in LEARNER_ORDER], axis=1)
    fr.append(dict(Test=f"Learners | {PROPOSED} | {metric}", p=stats.friedmanchisquare(*[tab[c] for c in tab]).pvalue))
FRIED = pd.DataFrame(fr); FRIED["p"] = FRIED.p.map(lambda v: "<0.001" if v < 1e-3 else f"{v:.3f}")
save_table(FRIED, "table_stats_friedman", "Friedman tests (repetitions as blocks).", index=False)
display(FRIED); fmt[fmt.Metric == "RMSE"]

# %% [markdown]
# ### Consistency across learners: rank of each representation within each learner

# %%
RANKS = MU_RMSE.rank(axis=0)
RANKS["mean rank"] = RANKS.mean(axis=1)
RANKS = RANKS.sort_values("mean rank")
save_table(RANKS.round(2), "table_representation_ranks", "Rank of each representation by mean RMSE within each learner (1 = best).")
RANKS

# %% [markdown]
# ### Errors by group-size tertile

# %%
tert = pd.qcut(n_all, 3, labels=["small", "medium", "large"])
tr_rng = pd.Series(n_all).groupby(tert, observed=True).agg(["min", "max"])
rows = []
for (rep, lr), e in RES.items():
    for r in range(e["P"].shape[0]):
        if np.isnan(e["P"][r]).any(): continue
        for t in tert.categories:
            mk = np.asarray(tert == t)
            rows.append(dict(rep=rep, learner=lr, r=r, tertile=t, RMSE=rmse(y_all[mk], e["P"][r][mk]),
                             floor=np.sqrt(np.mean(y_all[mk] * (1 - y_all[mk]) / (n_all[mk] - 1)))))
TERT = pd.DataFrame(rows)
BEST_LEARNER = MU_RMSE.loc[PROPOSED].idxmin()
print("best learner for the proposed representation:", BEST_LEARNER)
TERT["tertile"] = pd.Categorical(TERT.tertile, list(tert.categories), ordered=True)
tt = TERT[(TERT.learner.isin([BEST_LEARNER, "Reference"]))].groupby(["rep", "learner", "tertile"], observed=True).RMSE.mean().unstack("tertile")[list(tert.categories)]
tt = tt.loc[[(r, BEST_LEARNER) for r in REP_ORDER] + [(r, "Reference") for r in REF_ORDER]].round(4)
tt.columns = [f"{c} (n {tr_rng.loc[c,'min']}–{tr_rng.loc[c,'max']})" for c in tt.columns]
fl_t = TERT.groupby("tertile", observed=True).floor.first().reindex(tert.categories).round(4)
save_table(tt, "table_tertile_rmse", f"Mean RMSE by tertile of group size ({BEST_LEARNER} and references). Noise floors: " +
           ", ".join(f"{k} {v}" for k, v in fl_t.items()) + ".")
tt

# %% [markdown]
# ## Part 6 — Figures

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, mu, title, fl in [(axes[0], MU_RMSE, "RMSE (stratum-level, primary)", FLOOR["RMSE_floor"]),
                          (axes[1], MU_WRMSE, "WRMSE (population-weighted, secondary)", FLOOR["WRMSE_floor"])]:
    im = ax.imshow(mu.values, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(LEARNER_ORDER))); ax.set_xticklabels(LEARNER_ORDER, rotation=35, ha="right")
    ax.set_yticks(range(len(REP_ORDER))); ax.set_yticklabels(REP_ORDER)
    for i in range(mu.shape[0]):
        for j in range(mu.shape[1]):
            ax.text(j, i, f"{mu.values[i, j]:.4f}", ha="center", va="center", fontsize=6.5,
                    color="white" if mu.values[i, j] > np.nanmedian(mu.values) else "black")
    ax.set_title(f"{title}\nnoise floor {fl:.4f}"); plt.colorbar(im, ax=ax, fraction=.04)
save_fig(fig, "fig_heatmap_rep_x_learner")

# %%
fig, ax = plt.subplots(figsize=(8, 4))
offs = np.linspace(-.35, .35, len(REP_ORDER))
cmap = plt.get_cmap("tab10")
for i, rep in enumerate(REP_ORDER):
    m = [M[(M.rep == rep) & (M.learner == lr)].RMSE.mean() for lr in LEARNER_ORDER]
    s = [M[(M.rep == rep) & (M.learner == lr)].RMSE.std(ddof=1) for lr in LEARNER_ORDER]
    ax.errorbar(np.arange(len(LEARNER_ORDER)) + offs[i], m, yerr=s, fmt="o", ms=3.5, capsize=1.5, color=cmap(i), label=rep,
                mec="k" if rep == PROPOSED else None)
for ref, ls in zip(["Individual LR", "Individual GB"], (":", "-.")):
    ax.axhline(M[M.rep == ref].RMSE.mean(), color="gray", ls=ls, lw=1, label=ref)
ax.axhline(FLOOR["RMSE_floor"], color="red", ls="--", lw=1, label="Noise floor")
ax.set_xticks(range(len(LEARNER_ORDER))); ax.set_xticklabels(LEARNER_ORDER, rotation=25, ha="right"); ax.set_ylabel("RMSE")
ax.legend(frameon=False, fontsize=6.5, ncol=2, bbox_to_anchor=(1.0, 1.0), loc="upper left")
save_fig(fig, "fig_rmse_by_learner")

# %%
fig, ax = plt.subplots(figsize=(7, 3.4))
reps_r = REP_ORDER[1:]
for j, lr in enumerate(LEARNER_ORDER):
    ax.plot(range(len(reps_r)), [M[(M.rep == r) & (M.learner == lr)].rho_RMSE.mean() for r in reps_r], "o-", ms=3, label=lr)
ax.axhline(0, color="k", lw=.8); ax.axhline(1, color="gray", ls="--", lw=.8)
ax.set_xticks(range(len(reps_r))); ax.set_xticklabels(reps_r, rotation=30, ha="right")
ax.set_ylabel(r"Recovery ratio $\rho$"); ax.set_title(f"Aggregation-loss recovery (0 = Stratum-only, 1 = {best_ref})")
ax.legend(frameon=False, fontsize=7, ncol=2)
save_fig(fig, "fig_recovery_ratio")

# %%
def mean_pred(key):
    return np.nanmean(RES[key]["P"], axis=0)

fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
for a, key in [(ax[0], (PROPOSED, BEST_LEARNER)), (ax[1], ("Mean/SD–Categorical", BEST_LEARNER))]:
    p = mean_pred(key); mm = metrics(y_all, p, n_all, FLOOR)
    lim = [min(y_all.min(), p.min()) - .02, max(y_all.max(), p.max()) + .02]
    a.scatter(y_all, p, s=np.sqrt(n_all) * 1.5, alpha=.6); a.plot(lim, lim, "k--", lw=.8); a.set_xlim(lim); a.set_ylim(lim)
    a.set_title(f"{key[0]}, {key[1]}"); a.set_xlabel("Observed prevalence"); a.set_ylabel("Predicted (mean out-of-fold)")
    a.text(.03, .97, f"RMSE={mm['RMSE']:.4f}\n$R^2$={mm['R2']:.3f}", transform=a.transAxes, va="top", fontsize=8)
p = mean_pred((PROPOSED, BEST_LEARNER))
nn = np.logspace(np.log10(n_all.min()), np.log10(n_all.max()), 100); yb = y_all.mean(); band = 2 * np.sqrt(yb * (1 - yb) / nn)
ax[2].scatter(n_all, y_all - p, s=10, alpha=.6); ax[2].plot(nn, band, "r--", lw=.8); ax[2].plot(nn, -band, "r--", lw=.8)
ax[2].set_xscale("log"); ax[2].axhline(0, color="k", lw=.8)
ax[2].set_xlabel("Group size $n_g$ (log)"); ax[2].set_ylabel("Observed − predicted"); ax[2].set_title(r"Residuals vs $\pm2$ binomial SE")
save_fig(fig, "fig_observed_vs_predicted")

# %%
fig, ax = plt.subplots(figsize=(7, 3))
show = [(PROPOSED, BEST_LEARNER), ("Mean/SD–Categorical", BEST_LEARNER), ("Stratum-only", BEST_LEARNER), (best_ref, "Reference")]
for j, (rep, lr) in enumerate(show):
    s = TERT[(TERT.rep == rep) & (TERT.learner == lr)].groupby("tertile", observed=True).RMSE.mean().reindex(tert.categories)
    ax.bar(np.arange(3) + (j - 1.5) * .2, s.values, width=.2, label=f"{rep} [{lr}]")
ax.scatter(np.arange(3), TERT.groupby("tertile", observed=True).floor.first().reindex(tert.categories).values, color="red", marker="_", s=600, label="Noise floor", zorder=3)
ax.set_xticks(range(3)); ax.set_xticklabels([f"{t}\n(n {tr_rng.loc[t,'min']}–{tr_rng.loc[t,'max']})" for t in tert.categories])
ax.set_ylabel("RMSE"); ax.legend(frameon=False, fontsize=7)
save_fig(fig, "fig_tertile_rmse")

# %% [markdown]
# ## Part 7 — Block permutation importance (proposed representation, every learner)

# %%
rows = []
for lr in LEARNER_ORDER:
    for f in RES[(PROPOSED, lr)]["folds"]:
        for blk, v in f["importance"].items():
            rows.append(dict(learner=lr, block=blk, dRMSE=v))
IMP = pd.DataFrame(rows)
kind = {**{c: "stratum" for c in CFG["stratum"]}, **{c: "quantiles" for c in CFG["continuous"]},
        **{c: "composition" for c in CFG["categorical"]}}
NICE = {"ap_hi": "systolic BP", "ap_lo": "diastolic BP", "age_y": "age", "bmi": "BMI", "weight": "weight", "height": "height",
        "cholesterol": "cholesterol", "alco": "alcohol", "gender": "gender", "age_bin": "age bin", "smoke": "smoking",
        "active": "activity", "gluc": "glucose"}
IMP_T = IMP.groupby(["block", "learner"]).dRMSE.mean().unstack("learner")[LEARNER_ORDER]
IMP_T.insert(0, "block type", [kind.get(b, "?") for b in IMP_T.index])
IMP_T = IMP_T.sort_values(BEST_LEARNER, ascending=False)
save_table(IMP_T.round(4), "table_importance", f"Block permutation importance for {PROPOSED}: increase in outer-fold RMSE.")
fig, ax = plt.subplots(figsize=(6.5, 3.6))
s = IMP.groupby(["block", "learner"]).dRMSE.agg(["mean", "std"]).xs(BEST_LEARNER, level="learner").loc[IMP_T.index]
colors = {"stratum": "#4C72B0", "quantiles": "#55A868", "composition": "#C44E52"}
ax.barh([NICE[b] for b in s.index], s["mean"], xerr=s["std"], color=[colors[kind[b]] for b in s.index]); ax.invert_yaxis()
ax.set_xlabel(f"Increase in RMSE when permuted ({BEST_LEARNER})")
ax.legend([plt.Rectangle((0, 0), 1, 1, fc=c) for c in colors.values()], colors.keys(), frameon=False)
save_fig(fig, "fig_importance")
IMP_T

# %% [markdown]
# ## Part 7b — Shapley additive explanations (SHAP), out-of-fold
# Interventional Shapley values estimated by permutation sampling (Štrumbelj & Kononenko, 2014): for each test stratum,
# `SHAP_M` pairs of (random player order, random background stratum from the training fold) are drawn and the marginal
# contribution of each player is accumulated along the path from the background stratum to the test stratum.
# Two player sets are used: **blocks** (all features of one attribute, e.g. the three quantiles of systolic pressure, form
# one player; this avoids splitting credit between strongly correlated quantiles) and **single features** (used only for
# dependence plots). Models are refitted on the training groups of each outer fold and explain only held-out strata.
# Additivity holds by construction: the contributions of a stratum sum to f(x) minus the mean prediction over the background.

# %%
SHAP_LEARNERS = ["GP", "RF"]
SHAP_R = 3          # repetitions of the outer CV used (each stratum explained once per repetition)
SHAP_M = 300        # (permutation, background) samples per stratum

def shapley_sampling(predict, X_te, X_bg, players, M, rng):
    P, out = len(players), np.zeros((len(X_te), len(players)))
    for t, x in enumerate(X_te):
        orders = np.array([rng.permutation(P) for _ in range(M)])
        Z = X_bg[rng.integers(len(X_bg), size=M)]
        pts = np.repeat(Z[:, None, :], P + 1, axis=1)            # M x (P+1) x d
        for j in range(P):
            for m in range(M):
                idx = players[orders[m, j]]; sub = pts[m, j + 1:]; sub[:, idx] = x[idx]
        f = np.clip(predict(pts.reshape(-1, X_te.shape[1])), 0, 1).reshape(M, P + 1)
        d = np.diff(f, axis=1)
        for m in range(M):
            out[t, orders[m]] += d[m]
    return out / M

def shap_fold(learner, r, k, tr, te, X, cols, players_kind, cfg):
    path = CACHE / "shap" / f"{learner}__{players_kind}__r{r}k{k}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    if players_kind == "block":
        names = list(dict.fromkeys(c.split("__")[0] for c in cols))
        players = [[i for i, c in enumerate(cols) if c.split("__")[0] == b] for b in names]
    else:
        names, players = cols, [[i] for i in range(len(cols))]
    model, _ = fit_predict(learner, X[tr], y_all[tr], n_all[tr], X[te[:1]], cfg["seed0"] + r, cfg)
    rng = np.random.default_rng(stable := 7919 * (r + 1) + 31 * k + (0 if players_kind == "block" else 1))
    phi = shapley_sampling(model.predict, X[te], X[tr], players, SHAP_M, rng)
    base = float(np.clip(model.predict(X[tr]), 0, 1).mean())
    fx = np.clip(model.predict(X[te]), 0, 1)
    res = dict(learner=learner, r=r, k=k, te=te, names=names, phi=phi, base=base, fx=fx)
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(pickle.dumps(res))
    return res

X_prop, cols_prop = REPS[PROPOSED].values, list(REPS[PROPOSED].columns)
shap_tasks = [(lr, r, k, tr, te, kind) for lr in SHAP_LEARNERS for kind in ("block", "feature")
              for (r, k, tr, te) in SPLITS if r < SHAP_R]
t0 = time.time()
SHAP_RAW = Parallel(n_jobs=N_JOBS, verbose=2)(delayed(shap_fold)(lr, r, k, tr, te, X_prop, cols_prop, kind, CFG)
                                              for lr, r, k, tr, te, kind in shap_tasks)
print(f"SHAP: {len(shap_tasks)} fold computations in {(time.time()-t0)/60:.1f} min")

def shap_frame(kind):
    rows = []
    for (lr, r, k, tr, te, kd), res in zip(shap_tasks, SHAP_RAW):
        if kd != kind: continue
        for i, g in enumerate(res["te"]):
            for j, nm in enumerate(res["names"]):
                rows.append(dict(learner=lr, r=r, gid=g, player=nm, phi=res["phi"][i, j],
                                 fx=res["fx"][i], base=res["base"]))
    return pd.DataFrame(rows)

SHB, SHF = shap_frame("block"), shap_frame("feature")
# additivity check: sum of contributions = f(x) - base (up to background sampling)
chk = SHB.groupby(["learner", "r", "gid"]).agg(s=("phi", "sum"), fx=("fx", "first"), base=("base", "first"))
print("max additivity gap:", float((chk.s - (chk.fx - chk.base)).abs().max()))
SHB.to_csv(TAB / "shap_block_values.csv", index=False); SHF.to_csv(TAB / "shap_feature_values.csv", index=False)

# %%
# block-level global importance: mean |SHAP| (stratum values averaged over repetitions first)
shb = SHB.groupby(["learner", "gid", "player"]).phi.mean().reset_index()
SHAP_BLOCK = shb.assign(a=shb.phi.abs()).groupby(["player", "learner"]).a.mean().unstack("learner")[SHAP_LEARNERS]
SHAP_BLOCK.insert(0, "block type", [kind.get(b, "?") for b in SHAP_BLOCK.index])
SHAP_BLOCK = SHAP_BLOCK.sort_values("GP", ascending=False)
perm_imp = IMP.groupby(["block", "learner"]).dRMSE.mean().unstack("learner")
rank_corr = {lr: float(stats.spearmanr(SHAP_BLOCK[lr], perm_imp.loc[SHAP_BLOCK.index, lr]).correlation) for lr in SHAP_LEARNERS}
rank_corr["GP vs RF (SHAP)"] = float(stats.spearmanr(SHAP_BLOCK["GP"], SHAP_BLOCK["RF"]).correlation)
share = (SHAP_BLOCK[SHAP_LEARNERS] / SHAP_BLOCK[SHAP_LEARNERS].sum()).groupby(SHAP_BLOCK["block type"]).sum()
save_table(SHAP_BLOCK.round(4), "table_shap_blocks",
           f"Mean |SHAP| per block for {PROPOSED} (out-of-fold, {SHAP_R} repetitions). Spearman correlation with block "
           f"permutation importance: " + ", ".join(f"{k} {v:.2f}" for k, v in rank_corr.items()) + ".")
save_table(share.round(3), "table_shap_block_type_share", "Share of total mean |SHAP| by block type.")
display(SHAP_BLOCK); display(share); print(rank_corr)

# %%
# feature-level: quantile-specific contributions for the continuous attributes
shf = SHF.groupby(["learner", "gid", "player"]).phi.mean().reset_index()
Xdf = REPS[PROPOSED]
rows = []
for lr in SHAP_LEARNERS:
    for att in CFG["continuous"]:
        for q in CFG["quantiles"]:
            col = f"{att}__q{int(round(q*100)):02d}"
            s = shf[(shf.learner == lr) & (shf.player == col)].set_index("gid").phi
            v = Xdf.loc[s.index, col]
            rows.append(dict(learner=lr, attribute=att, quantile=f"Q{int(round(q*100))}",
                             mean_abs_shap=s.abs().mean(), spearman_value_shap=stats.spearmanr(v, s).correlation,
                             shap_range=s.max() - s.min()))
SHAP_Q = pd.DataFrame(rows)
qpiv = SHAP_Q.pivot_table(index=["attribute", "quantile"], columns="learner", values=["mean_abs_shap", "spearman_value_shap"])
save_table(qpiv.round(4), "table_shap_quantiles", "Quantile-specific SHAP: mean |SHAP| and Spearman correlation between the "
           "quantile value and its SHAP value, per attribute and learner.")
qpiv

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.8))
idx = np.arange(len(SHAP_BLOCK))
for j, (lr, c) in enumerate(zip(SHAP_LEARNERS, ("#4C72B0", "#DD8452"))):
    ax.barh(idx + (j - .5) * .38, SHAP_BLOCK[lr].values, height=.38, color=c, label=lr)
ax.set_yticks(idx); ax.set_yticklabels([f"{NICE[b]} ({SHAP_BLOCK.loc[b, 'block type']})" for b in SHAP_BLOCK.index]); ax.invert_yaxis()
ax.set_xlabel("Mean |SHAP| (prevalence scale)"); ax.legend(frameon=False)
save_fig(fig, "fig_shap_blocks")

# %%
DEP_ATTS = ["ap_hi", "age_y"]
fig, axes = plt.subplots(len(DEP_ATTS), len(CFG["quantiles"]), figsize=(10, 5.4), sharey="row")
for i, att in enumerate(DEP_ATTS):
    for j, q in enumerate(CFG["quantiles"]):
        col = f"{att}__q{int(round(q*100)):02d}"; a = axes[i, j]
        for lr, c, s_ in (("RF", "#DD8452", 8), ("GP", "#4C72B0", 10)):
            s = shf[(shf.learner == lr) & (shf.player == col)].set_index("gid").phi
            a.scatter(Xdf.loc[s.index, col], s.values, s=s_, alpha=.6, color=c, label=lr)
        a.axhline(0, color="k", lw=.6)
        a.set_xlabel({"ap_hi": "systolic pressure", "age_y": "age"}[att] + f" Q{int(round(q*100))}")
        if j == 0: a.set_ylabel("SHAP value")
axes[0, 0].legend(frameon=False)
save_fig(fig, "fig_shap_dependence")

# %%
# local explanations: strata with the highest and lowest predicted prevalence (GP, block level)
g_gp = shb[shb.learner == "GP"].pivot(index="gid", columns="player", values="phi")
fx_gp = SHB[SHB.learner == "GP"].groupby("gid").fx.mean(); base_gp = SHB[SHB.learner == "GP"].base.mean()
pick = [int(fx_gp.idxmax()), int(fx_gp.idxmin())]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for a, g in zip(axes, pick):
    s = g_gp.loc[g].sort_values(key=np.abs, ascending=False)
    top = s.iloc[:7]; rest = s.iloc[7:].sum()
    vals = list(top.values) + [rest]; labs = [NICE[b] for b in top.index] + ["other blocks"]
    start = base_gp
    for k, (v, l) in enumerate(zip(vals, labs)):
        a.barh(k, v, left=start, color="#C44E52" if v > 0 else "#4C72B0"); start += v
    a.set_yticks(range(len(labs))); a.set_yticklabels(labs); a.invert_yaxis()
    a.axvline(base_gp, color="gray", ls=":", lw=.8); a.axvline(start, color="k", ls="--", lw=.8)
    gr = groups.loc[g]
    a.set_title(f"gender {int(gr.gender)}, age {gr.age_bin:.0f}, smoke {int(gr.smoke)}, active {int(gr.active)}, gluc {int(gr.gluc)}\n"
                f"n={int(gr.n_g)}, observed {gr.y:.2f}, predicted {fx_gp[g]:.2f} (base {base_gp:.2f})", fontsize=8)
    a.set_xlabel("Predicted prevalence")
save_fig(fig, "fig_shap_local")
SHAP_LOCAL = [dict(gid=g, **groups.loc[g].to_dict(), predicted=float(fx_gp[g])) for g in pick]
SHAP_LOCAL

# %% [markdown]
# ## Part 8 — Sensitivity analyses
# Representations: proposed, Mean/SD–Categorical, Stratum-only; all learners.

# %%
SENS = {
    "main (reference)": {},
    "quantiles 5 (Q10–Q90)": dict(quantiles=(0.10, 0.25, 0.50, 0.75, 0.90)),
    "quantiles 9 (deciles)": dict(quantiles=tuple(np.round(np.arange(.1, 1, .1), 2))),
    "n_min = 20": dict(n_min=20),
    "n_min = 50": dict(n_min=50),
    "age bin 5 years": dict(age_bin_width=5),
    "case weight sqrt(n)": dict(case_weight="sqrt"),
    "case weight n": dict(case_weight="n"),
    "age-blocked CV": dict(scheme="ageblock"),
}
SENS_REPS = [PROPOSED, "Mean/SD–Categorical", "Stratum-only"]
if RUN_SENSITIVITY:
    rows = []
    for name, over in SENS.items():
        cfg = {**CFG, **over}
        if name == "main (reference)":
            ys, ns, res_s, fl = y_all, n_all, {k: v for k, v in RES.items() if k[0] in SENS_REPS}, FLOOR
            n_rep = CFG["R"]
        else:
            ind_s, grp_s, _ = prepare(raw, cfg); ys, ns = grp_s.y.values, grp_s.n_g.values
            reps_s, _ = build_representations(ind_s, grp_s, cfg); sp = make_splits(ys, grp_s, cfg)
            tag = "sens_" + hashlib.md5(name.encode()).hexdigest()[:8]
            raw_s = run_grid(tag, [(r, l) for r in SENS_REPS for l in LEARNER_ORDER], reps_s, ys, ns, sp, cfg)
            n_rep = 1 if cfg["scheme"] == "ageblock" else cfg["R"]
            res_s, fl = assemble(raw_s, len(ys), n_rep), noise_floor(ys, ns)
        for (rep, lr), e in res_s.items():
            for r in range(n_rep):
                mm = metrics(ys, e["P"][r], ns, fl)
                rows.append(dict(setting=name, G=len(ys), rep=rep, learner=lr, r=r, RMSE=mm["RMSE"], WRMSE=mm["WRMSE"],
                                 floor=fl["RMSE_floor"]))
    SD = pd.DataFrame(rows); SD.to_csv(TAB / "sensitivity_raw.csv", index=False)
    piv = SD.groupby(["setting", "G", "rep", "learner"]).RMSE.mean().unstack("learner")[LEARNER_ORDER].round(4).reset_index()
    piv["setting"] = pd.Categorical(piv.setting, list(SENS)); piv = piv.sort_values(["setting", "rep"])
    save_table(piv, "table_sensitivity_rmse", "Sensitivity analyses: mean RMSE by setting, representation, and learner "
               "(case weights apply to ridge, fractional logit, RF, Extra Trees, and GBM; age-blocked CV has one partition).", index=False)
    # paired advantage of the proposed representation within each setting
    adv = []
    for name in SENS:
        for lr in LEARNER_ORDER:
            s = SD[(SD.setting == name) & (SD.learner == lr)]
            q = s[s.rep == PROPOSED].set_index("r").RMSE
            for b in ("Mean/SD–Categorical", "Stratum-only"):
                o = s[s.rep == b].set_index("r").RMSE
                adv.append(dict(setting=name, learner=lr, versus=b, diff=(q - o).mean()))
    ADV = pd.DataFrame(adv)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, b in zip(axes, ("Mean/SD–Categorical", "Stratum-only")):
        a = ADV[ADV.versus == b].pivot(index="setting", columns="learner", values="diff").loc[list(SENS), LEARNER_ORDER]
        im = ax.imshow(a.values, cmap="RdBu_r", vmin=-np.abs(a.values).max(), vmax=np.abs(a.values).max(), aspect="auto")
        ax.set_xticks(range(len(LEARNER_ORDER))); ax.set_xticklabels(LEARNER_ORDER, rotation=35, ha="right")
        ax.set_yticks(range(len(SENS))); ax.set_yticklabels(list(SENS)); ax.set_title(f"{PROPOSED} − {b} (RMSE; blue = proposed better)", fontsize=8)
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                ax.text(j, i, f"{a.values[i, j]:+.4f}", ha="center", va="center", fontsize=6)
        plt.colorbar(im, ax=ax, fraction=.04)
    save_fig(fig, "fig_sensitivity")
    display(piv)

# %% [markdown]
# ## Part 8b — Classical small-area-estimation baseline (Fay–Herriot)
# Area-level linear mixed model $y_g = \mathbf{x}_g^\top\beta + u_g + e_g$, $u_g\sim N(0,\sigma_u^2)$, $e_g\sim N(0,\psi_g)$ with
# known sampling variance $\psi_g = y_g(1-y_g)/(n_g-1)$; $\sigma_u^2$ by maximum likelihood, $\beta$ by GLS. For a held-out
# stratum no direct estimate is available, so the prediction is the regression-synthetic part $\mathbf{x}_g^\top\hat\beta$
# (clipped to [0, 1]). Covariates are standardized with training statistics. "Area means" is the canonical FH covariate set.

# %%
from scipy.optimize import minimize_scalar

class FayHerriot:
    def fit(self, X, y, psi):
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-12
        Z = np.c_[np.ones(len(X)), (X - self.mu_) / self.sd_]
        def beta_for(A):
            w = 1 / (A + psi)
            return np.linalg.lstsq(Z * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
        def nll(A):
            V = A + psi; b = beta_for(A); r = y - Z @ b
            return 0.5 * np.sum(np.log(V)) + 0.5 * np.sum(r ** 2 / V)
        self.A_ = minimize_scalar(nll, bounds=(0, np.var(y)), method="bounded").x
        self.beta_ = beta_for(self.A_)
        return self
    def predict(self, X):
        Z = np.c_[np.ones(len(X)), (X - self.mu_) / self.sd_]
        return np.clip(Z @ self.beta_, 0, 1)

g_ = indiv.groupby("gid")
AREA_MEANS = REPS["Stratum-only"].join(g_[CFG["continuous"]].mean().reset_index(drop=True).add_suffix("__mean")) \
                                 .join(REPS[PROPOSED][[c for c in REPS[PROPOSED].columns if c.split("__")[0] in CFG["categorical"]]])
FH_REPS = {"Stratum-only": REPS["Stratum-only"], "Area means (FH canonical)": AREA_MEANS,
           "Mean/SD–Categorical": REPS["Mean/SD–Categorical"], "Quantile": REPS["Quantile"], PROPOSED: REPS[PROPOSED]}
psi_all = y_all * (1 - y_all) / (n_all - 1)

def run_fh(rep):
    path = CACHE / "main" / f"FH__{rep.replace('/', '-')}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    X = FH_REPS[rep].values; folds = []
    for r, k, tr, te in SPLITS:
        m = FayHerriot().fit(X[tr], y_all[tr], psi_all[tr]); p = m.predict(X[te])
        folds.append(dict(r=r, k=k, te=te, pred=p, outer_rmse=rmse(y_all[te], p), sigma2_u=m.A_))
    res = dict(rep=rep, learner="Fay–Herriot", folds=folds); path.write_bytes(pickle.dumps(res))
    return res

FH_RAW = [run_fh(r) for r in FH_REPS]
FH_RES = assemble(FH_RAW, len(y_all), CFG["R"])
FHM = per_rep_metrics(FH_RES, y_all, n_all, FLOOR)
ref_exc = M[M.rep == best_ref].set_index("r").RMSE_exc
s_exc = FHM[FHM.rep == "Stratum-only"].set_index("r").RMSE_exc
FHM["rho_RMSE"] = [(s_exc[r] - e) / (s_exc[r] - ref_exc[r]) for r, e in zip(FHM.r, FHM.RMSE_exc)]
rows = []
for rep in FH_REPS:
    s = FHM[FHM.rep == rep]
    sig = np.mean([f["sigma2_u"] for f in FH_RES[(rep, "Fay–Herriot")]["folds"]])
    rows.append({"Covariates": rep, "Features": FH_REPS[rep].shape[1], "RMSE": pm(s.RMSE.mean(), s.RMSE.std(ddof=1)),
                 "R2": f"{s.R2.mean():.3f}", "WRMSE": f"{s.WRMSE.mean():.4f}", "rho": f"{s.rho_RMSE.mean():.2f}",
                 "sigma2_u": f"{sig:.5f}"})
FH_T = pd.DataFrame(rows)
# paired comparison of the best aggregated model with the canonical FH model
gp = M[(M.rep == PROPOSED) & (M.learner == "GP")].set_index("r").RMSE
fhc = FHM[FHM.rep == "Area means (FH canonical)"].set_index("r").RMSE
fhq = FHM[FHM.rep == PROPOSED].set_index("r").RMSE
d1, d2 = (gp - fhc).values, (fhq - fhc).values
FH_CMP = pd.DataFrame([
    dict(contrast=f"GP {PROPOSED} − FH area means", median_diff=np.median(d1), wins=int((d1 < 0).sum()),
         p_wilcoxon=stats.wilcoxon(d1, method="exact").pvalue),
    dict(contrast=f"FH {PROPOSED} − FH area means", median_diff=np.median(d2), wins=int((d2 < 0).sum()),
         p_wilcoxon=stats.wilcoxon(d2, method="exact").pvalue)])
save_table(FH_T, "table_fay_herriot", "Fay–Herriot area-level model with different covariate sets (regression-synthetic predictions "
           "for held-out strata; mean ± SD over repetitions). ρ relative to FH Stratum-only and the best individual-level reference.", index=False)
FH_CMP.to_csv(TAB / "table_fay_herriot_contrasts.csv", index=False)
display(FH_T); FH_CMP

# %% [markdown]
# ## Part 8c — Transfer to unseen subpopulations (population-shift validation)
# Strata are partitioned by a stratifying variable and models are trained on all strata of one level and evaluated on the
# strata of the held-out level(s): leave-one-gender-out, leave-one-smoking-status-out, leave-one-glucose-level-out.
# This tests whether the representation advantage persists when the test strata come from a subpopulation absent from training.

# %%
SHIFT_REPS = ["Stratum-only", "Mean/SD–Categorical", "Moment–Categorical", "Quantile", PROPOSED, "Kernel mean embedding"]
SHIFT_VARS = {"gender": "leave-one-gender-out", "smoke": "leave-one-smoking-status-out", "gluc": "leave-one-glucose-level-out"}
shift_rows = []
for var, name in SHIFT_VARS.items():
    lv = groups[var].values
    sp = [(0, k, np.where(lv != v)[0], np.where(lv == v)[0]) for k, v in enumerate(np.unique(lv))]
    tag = "shift_" + var
    raw_s = run_grid(tag, [(r, l) for r in SHIFT_REPS for l in LEARNER_ORDER], REPS, y_all, n_all, sp, CFG)
    res_s = assemble(raw_s, len(y_all), 1)
    for (rep, lr), e in res_s.items():
        mm = metrics(y_all, e["P"][0], n_all, FLOOR)
        shift_rows.append(dict(scheme=name, rep=rep, learner=lr, RMSE=mm["RMSE"], R2=mm["R2"], WRMSE=mm["WRMSE"]))
SH = pd.DataFrame(shift_rows); SH.to_csv(TAB / "shift_raw.csv", index=False)
SH_T = SH.pivot_table(index=["scheme", "rep"], columns="learner", values="RMSE")[LEARNER_ORDER]
SH_T = SH_T.reindex([(s, r) for s in SHIFT_VARS.values() for r in SHIFT_REPS]).round(4)
save_table(SH_T, "table_population_shift", "RMSE when all strata of one subpopulation are held out (population-shift validation).")
SH_RANK = SH.assign(rank=SH.groupby(["scheme", "learner"]).RMSE.rank()).groupby(["scheme", "rep"])["rank"].mean().unstack("scheme")
SH_RANK = SH_RANK.loc[SHIFT_REPS]
save_table(SH_RANK.round(2), "table_population_shift_ranks", "Mean rank (over learners) of each representation under population shift.")
wins = {name: int(sum(SH[(SH.scheme == name) & (SH.rep == PROPOSED) & (SH.learner == l)].RMSE.iloc[0] <
                      SH[(SH.scheme == name) & (SH.rep == "Mean/SD–Categorical") & (SH.learner == l)].RMSE.iloc[0] for l in LEARNER_ORDER))
        for name in SHIFT_VARS.values()}
print("learners in which the proposed representation beats Mean/SD–Categorical:", wins)
display(SH_RANK); SH_T

# %% [markdown]
# ## Part 8d — Boundary conditions: robust two-number summaries and strict filtering
# Two candidate explanations for the advantage of quantiles are tested directly.
# (i) Robust location/spread: a Median/IQR representation has exactly as many features as Mean/SD; if it matches the
#     quantile representation, the gain stems from robustness of the location estimate rather than from extra shape information.
# (ii) Residual extreme values: a stricter plausibility filter removes values outside typical clinical ranges; if the
#     advantage of quantiles over Mean/SD disappears, it was driven by contamination.

# %%
STRICT = dict(ap_hi=(95, 180), ap_lo=(60, 110), height=(145, 195), weight=(40, 150), hi_gt_lo=True)
BC_REPS = ["Stratum-only", "Mean/SD", "Mean/SD–Categorical", "Median/IQR", "Median/IQR–Categorical", "Quantile", "Quantile–Categorical"]

def robust_reps(ind, grp, cfg):
    g = ind.groupby("gid"); C = cfg["continuous"]; S = grp[cfg["stratum"]].astype(float)
    med = g[C].median().add_suffix("__med"); iqr = (g[C].quantile(.75) - g[C].quantile(.25)).add_suffix("__iqr")
    comp = pd.DataFrame({f"{v}__p{c}": g[v].apply(lambda s, c=c: (s == c).mean()) for v, cs in cfg["categorical"].items() for c in cs})
    return {"Median/IQR": S.join(med).join(iqr).loc[grp.index].reset_index(drop=True),
            "Median/IQR–Categorical": S.join(med).join(iqr).join(comp).loc[grp.index].reset_index(drop=True)}

bc_rows = []
for setting, filt in [("standard filter", CFG["filter"]), ("strict filter", STRICT)]:
    cfg = dict(CFG, filter=filt)
    ind_b, grp_b, flow_b = prepare(raw, cfg); yb, nb = grp_b.y.values, grp_b.n_g.values
    reps_b, _ = build_representations(ind_b, grp_b, cfg); reps_b.update(robust_reps(ind_b, grp_b, cfg))
    sp_b = make_splits(yb, grp_b, cfg)
    raw_b = run_grid("bc_" + setting.split()[0], [(r, l) for r in BC_REPS for l in LEARNER_ORDER], reps_b, yb, nb, sp_b, cfg)
    res_b = assemble(raw_b, len(yb), cfg["R"]); fl_b = noise_floor(yb, nb)
    for (rep, lr), e in res_b.items():
        for r in range(cfg["R"]):
            bc_rows.append(dict(setting=setting, records=flow_b["filtered"], G=len(yb), rep=rep, learner=lr, r=r,
                                RMSE=rmse(yb, e["P"][r]), floor=fl_b["RMSE_floor"]))
BC = pd.DataFrame(bc_rows); BC.to_csv(TAB / "boundary_conditions_raw.csv", index=False)
BC_T = BC.groupby(["setting", "rep", "learner"]).RMSE.mean().unstack("learner")[LEARNER_ORDER]
BC_T["mean rank"] = BC_T.groupby(level="setting").rank().mean(axis=1)
save_table(BC_T.round(4), "table_boundary_conditions", "Robust two-number summaries (Median/IQR) and a stricter plausibility filter: mean RMSE.")
bc_c = []
for setting in BC.setting.unique():
    for lr in LEARNER_ORDER:
        s_ = BC[(BC.setting == setting) & (BC.learner == lr)].pivot(index="r", columns="rep", values="RMSE")
        for a, b in [("Median/IQR", "Mean/SD"), ("Quantile", "Median/IQR"), ("Quantile", "Mean/SD")]:
            d = (s_[a] - s_[b]).values
            bc_c.append(dict(setting=setting, learner=lr, contrast=f"{a} − {b}", median_diff=np.median(d), wins=int((d < 0).sum()),
                             p=stats.wilcoxon(d, method="exact").pvalue if np.any(d != 0) else 1.0))
BC_C = pd.DataFrame(bc_c); BC_C.to_csv(TAB / "boundary_conditions_contrasts.csv", index=False)
display(BC_T.round(4)); BC_C.pivot_table(index=["setting", "contrast"], columns="learner", values="median_diff")[LEARNER_ORDER].round(4)

# %% [markdown]
# ## Part 9 — Supplementary: why fixed defaults?
# 30 random RF configurations vs the default, evaluated with 5 × 5-fold CV on the proposed representation.
# If the default is already among the best and the spread between good configurations is comparable to the
# split-to-split noise, tuning cannot be expected to help (and inner-CV selection would mostly fit noise).

# %%
if RUN_TUNING_LANDSCAPE:
    path = CACHE / "tuning_landscape.pkl"
    if path.exists():
        LAND = pickle.loads(path.read_bytes())
    else:
        rng = np.random.default_rng(7)
        def rand_cfg():
            u = rng.random(6); d = int(round(2 + u[1] * 29))
            return dict(n_estimators=int(round(50 + u[0] * 450)), max_depth=None if d > 30 else d,
                        max_features=round(0.1 + u[2] * 0.9, 2), min_samples_split=int(round(2 + u[3] * 18)),
                        min_samples_leaf=int(round(1 + u[4] * 9)), bootstrap=bool(u[5] >= .5))
        cfgs = [dict(n_estimators=100, max_depth=None, max_features=1.0, min_samples_split=2, min_samples_leaf=1, bootstrap=True)] + \
               [rand_cfg() for _ in range(30)]
        X = REPS[PROPOSED].values; strat = pd.qcut(y_all, 5, labels=False)
        def eval_cfg(p):
            out = []
            for r in range(5):
                pr = np.empty_like(y_all)
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=100 + r).split(X, strat):
                    pr[te] = RandomForestRegressor(**p, random_state=r, n_jobs=1).fit(X[tr], y_all[tr]).predict(X[te])
                out.append(rmse(y_all, pr))
            return out
        res = Parallel(n_jobs=N_JOBS)(delayed(eval_cfg)(p) for p in cfgs)
        LAND = pd.DataFrame([{**p, "default": i == 0, "RMSE_mean": np.mean(r), "RMSE_sd": np.std(r, ddof=1)} for i, (p, r) in enumerate(zip(cfgs, res))])
        path.write_bytes(pickle.dumps(LAND))
    LAND = LAND.sort_values("RMSE_mean").reset_index(drop=True)
    LAND.insert(0, "rank", np.arange(1, len(LAND) + 1))
    save_table(LAND.round(4), "supp_tuning_landscape", "RF tuning landscape: default vs 30 random configurations (5 × 5-fold CV).", index=False)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.errorbar(LAND["rank"], LAND.RMSE_mean, yerr=LAND.RMSE_sd, fmt="o", ms=3, capsize=2, color="gray")
    d = LAND[LAND.default]; ax.errorbar(d["rank"], d.RMSE_mean, yerr=d.RMSE_sd, fmt="o", color="red", label="Default RF")
    ax.set_xlabel("Configuration rank"); ax.set_ylabel("RMSE (mean ± SD over CV repetitions)"); ax.legend(frameon=False)
    save_fig(fig, "supp_tuning_landscape")
    print("default rank:", int(LAND[LAND.default]["rank"].iloc[0]), "of", len(LAND),
          "| median split-to-split SD:", round(LAND.RMSE_sd.median(), 4))

# %% [markdown]
# ## Part 10 — Key numbers for writing

# %%
def ms(rep, lr, c="RMSE", nd=4):
    s = M[(M.rep == rep) & (M.learner == lr)][c]; return [round(float(s.mean()), nd), round(float(s.std(ddof=1)), nd)]

KEY = dict(
    config={k: (list(v) if isinstance(v, tuple) else v) for k, v in CFG.items()}, flow=flow,
    group_size=dict(min=int(n_all.min()), median=float(np.median(n_all)), max=int(n_all.max())),
    prevalence=dict(min=round(float(y_all.min()), 4), max=round(float(y_all.max()), 4), mean=round(float(y_all.mean()), 4)),
    noise_floor={k: round(float(v), 4) for k, v in FLOOR.items()}, kme_sigma=round(float(KME_SIGMA), 4),
    best_individual_reference=best_ref, best_learner_for_proposed=BEST_LEARNER,
    references={r: dict(RMSE=ms(r, "Reference"), WRMSE=ms(r, "Reference", "WRMSE"), R2=ms(r, "Reference", "R2", 3)) for r in REF_ORDER},
    grid={f"{r} | {l}": dict(RMSE=ms(r, l), WRMSE=ms(r, l, "WRMSE"), R2=ms(r, l, "R2", 3), rho=ms(r, l, "rho_RMSE", 3))
          for r in REP_ORDER for l in LEARNER_ORDER},
    mean_rank_of_representations=RANKS["mean rank"].round(2).to_dict(),
    contrasts=[{k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()} for row in STATS.to_dict("records")],
    friedman=FRIED.set_index("Test").p.to_dict(),
    shap=dict(block_mean_abs=SHAP_BLOCK[SHAP_LEARNERS].round(5).to_dict(), block_type_share=share.round(3).to_dict(),
              rank_corr=rank_corr, quantiles=SHAP_Q.round(5).to_dict("records"), local=SHAP_LOCAL,
              settings=dict(learners=SHAP_LEARNERS, repetitions=SHAP_R, samples=SHAP_M)),
    fay_herriot=dict(table=FH_T.to_dict('records'), contrasts=FH_CMP.round(5).to_dict('records')),
    population_shift=dict(mean_rank=SH_RANK.round(2).to_dict(), wins_vs_meansd_cat=wins),
    boundary_conditions=dict(rmse=BC_T.round(4).reset_index().to_dict('records'), contrasts=BC_C.round(5).to_dict('records')),
    software=dict(numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, cpu_count=os.cpu_count()),
)
(OUT / "key_numbers.json").write_text(json.dumps(KEY, indent=2, default=str))
print(json.dumps({k: KEY[k] for k in ("flow", "noise_floor", "best_individual_reference", "best_learner_for_proposed",
                                      "references", "mean_rank_of_representations")}, indent=1, default=str))

# %%
for p in sorted(TAB.glob("*.csv")) + sorted(FIG.glob("*.pdf")):
    print(p)
