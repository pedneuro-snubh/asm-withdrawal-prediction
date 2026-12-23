"""
The two published tools and the self-limited diagnosis on its own, applied to
the same patients as the models (Table 2).

  Lamberink 2017 nomogram     total points of the seizure-recurrence nomogram
  Dai 2025 pediatric score    without EEG after tapering; abnormal neurological
                              examination scored as absent (not recorded here)
  Self-limited syndrome alone the diagnosis as the only predictor (all
                              epilepsies only; the other cohort excludes it)

The scores come from src/comparator_scores.py and are applied as published,
without refitting. Higher scores mean higher recurrence risk, so the AUROC for
successful withdrawal ranks patients by the negated score. Every patient is
scored, so the development values are not cross-validated.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.comparator_scores import dai_score, nomogram_points
from src.data import ID_COL, SELF_LIMITED, TARGET
from src.metrics import N_BOOTSTRAP

AGE, DUR, SF = ("Age of seizure onset", "Epilepsy duration before withdrawal",
                "Sz. free interval before withdrawal")
FEB, TEN, DD = "History of febrile seizure", "# of sz. before withdrawal", "Developmental delay"
IED, NASM, ETYPE = ("IED presence before withdrawal", "# of ASM before withdrawal",
                    "Epilepsy type")
EEG = "Abnormal EEG at start of withdrawal"

COMPARATORS = {"lamberink": "Lamberink 2017 nomogram",
               "dai": "Dai 2025 pediatric score",
               "self_limited": "Self-limited syndrome alone"}


def scores(path, cohort) -> pd.DataFrame:
    """
    Comparator scores for one cohort, one row per taper attempt, in the same
    row order as the model frames (src.data.split_cohorts). Months are
    converted to years where the nomogram asks for years.
    """
    x = pd.read_csv(path)
    if cohort == "self_limited_excluded":
        x = x[x[SELF_LIMITED] == 0]
    out = pd.DataFrame({TARGET: x[TARGET].astype(int).to_numpy()},
                       index=pd.Index(x[ID_COL].to_numpy(), name=ID_COL))
    lamberink = nomogram_points(x[AGE] / 12, x[DUR] / 12, x[SF] / 12, x[FEB], x[TEN],
                                x[SELF_LIMITED], x[DD], x[IED])
    dai = dai_score(x[AGE], x[DUR], x[EEG], x[FEB], x[DD], x[NASM],
                    (x[ETYPE] == "F").astype(int))
    out["lamberink"] = np.asarray(lamberink, dtype=float)
    out["dai"] = np.asarray(dai, dtype=float)
    if cohort == "all_epilepsies":
        out["self_limited"] = x[SELF_LIMITED].astype(int).to_numpy()
    return out


def auroc_table(y, comp: pd.DataFrame, seed) -> dict:
    """
    AUROC with a percentile 95% CI for each comparator: 2000 bootstrap
    resamples of rows, redrawn when a resample holds one outcome only.
    Returns {comparator: (auroc, lo, hi)}.
    """
    y = np.asarray(y, dtype=int)
    s = {k: (comp[k].to_numpy(dtype=float) if k == "self_limited"
             else -comp[k].to_numpy(dtype=float)) for k in COMPARATORS if k in comp}
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in s}
    while len(next(iter(draws.values()))) < N_BOOTSTRAP:
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        for k, v in s.items():
            draws[k].append(roc_auc_score(y[i], v[i]))
    return {k: (roc_auc_score(y, v), *np.percentile(draws[k], [2.5, 97.5]).tolist())
            for k, v in s.items()}
