# Build the participant-level NHANES 2005-2010 file (cycles D, E, F) used as a third, temporally independent
# real dataset for the quartile-novelty diagnostic. Same variables and coding as NHANES_CVD_2011_2018.csv,
# except that race and ethnicity come from RIDRETH1 (5 categories; RIDRETH3 starts in 2011).
# Usage:  python build_nhanes_2005_2010.py      (needs internet access to wwwn.cdc.gov; about 30 MB)
from pathlib import Path
import urllib.request
import numpy as np, pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data" / "NHANES_CVD_2005_2010.csv"
CYCLES = {"D": "2005", "E": "2007", "F": "2009"}
STEMS = ["DEMO", "BPX", "BPQ", "BMX", "MCQ", "SMQ", "DIQ", "GHB", "TCHOL", "HDL"]
RAWDIR = Path(__file__).resolve().parent / "nhanes_cvd_2005_2010"; RAWDIR.mkdir(exist_ok=True)
BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{stem}_{sfx}.xpt"


def load(stem, sfx, year):
    dest = RAWDIR / f"{stem}_{sfx}.xpt"
    if not dest.exists():
        url = BASE.format(year=year, stem=stem, sfx=sfx); print("downloading", url)
        urllib.request.urlretrieve(url, dest)
    return pd.read_sas(dest, format="xport")


def pick(df, cols):
    return df[[c for c in cols if c in df.columns]]


frames = []
for sfx, year in CYCLES.items():
    f = {s: load(s, sfx, year) for s in STEMS}
    bpx = f["BPX"].copy()
    sy = [c for c in ["BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4"] if c in bpx]
    di = [c for c in ["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"] if c in bpx]
    bpx[di] = bpx[di].where(bpx[di] > 0)
    bpx["SBP"] = bpx[sy].mean(axis=1); bpx["DBP"] = bpx[di].mean(axis=1)
    hdl = f["HDL"].rename(columns={"LBXHDD": "LBDHDD"})            # 2005-2006 names HDL LBXHDD
    d = pick(f["DEMO"], ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH1", "INDFMPIR", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"])
    for part in [bpx[["SEQN", "SBP", "DBP"]], pick(f["BPQ"], ["SEQN", "BPQ020", "BPQ050A"]),
                 pick(f["BMX"], ["SEQN", "BMXBMI", "BMXWAIST", "BMXHT", "BMXWT"]),
                 pick(f["MCQ"], ["SEQN", "MCQ160C", "MCQ160E", "MCQ160F"]), pick(f["SMQ"], ["SEQN", "SMQ020", "SMQ040"]),
                 pick(f["DIQ"], ["SEQN", "DIQ010"]), pick(f["GHB"], ["SEQN", "LBXGH"]),
                 pick(f["TCHOL"], ["SEQN", "LBXTC"]), pick(hdl, ["SEQN", "LBDHDD"])]:
        d = d.merge(part, on="SEQN", how="left")
    d["cycle"] = f"{year}-{int(year) + 1}"; frames.append(d)

df = pd.concat(frames, ignore_index=True)
df = df[df.RIDAGEYR >= 20].copy()
oc = ["MCQ160C", "MCQ160E", "MCQ160F"]
df = df[df[oc].isin([1, 2]).all(axis=1)].copy()
df["CVD"] = (df[oc] == 1).any(axis=1).astype(int)
df["SmokingStatus"] = np.select([df.SMQ020 == 2, (df.SMQ020 == 1) & (df.SMQ040 == 3), (df.SMQ020 == 1) & df.SMQ040.isin([1, 2])],
                                [0, 1, 2], default=np.nan)
df["Diabetes"] = np.select([df.DIQ010 == 1, df.DIQ010.isin([2, 3])], [1, 0], default=np.nan)
df["HTN_selfreport"] = np.select([df.BPQ020 == 1, df.BPQ020 == 2], [1, 0], default=np.nan)
df["BPmeds"] = np.where(df.BPQ050A == 1, 1, 0)
df = df.rename(columns={"RIDAGEYR": "Age", "RIAGENDR": "Sex", "RIDRETH1": "RaceEthnicity", "INDFMPIR": "IncomePovertyRatio",
                        "BMXBMI": "BMI", "BMXWAIST": "Waist", "BMXHT": "Height", "BMXWT": "Weight", "LBXGH": "HbA1c",
                        "LBXTC": "TotalChol", "LBDHDD": "HDL"})
keep = ["cycle", "SEQN", "Age", "Sex", "RaceEthnicity", "IncomePovertyRatio", "SBP", "DBP", "BMI", "Waist", "Height", "Weight",
        "HbA1c", "TotalChol", "HDL", "SmokingStatus", "Diabetes", "HTN_selfreport", "BPmeds", "CVD", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"]
OUT.parent.mkdir(exist_ok=True); df[keep].to_csv(OUT, index=False)
print("saved", OUT, df.shape, "CVD prevalence", round(df.CVD.mean(), 4)); print(df.groupby("cycle").size())
