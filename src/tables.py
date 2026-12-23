"""
Stage 3a: the paper's Tables 1 and 2. Nothing here refits a model; every
number is computed from the stored out-of-fold and temporal predictions.

  table1_baseline       baseline characteristics, development vs temporal, both cohorts
  table2_performance    selected model in development (out-of-fold) and temporal
                        validation, with the published comparators (src/comparators.py)
  table2_values         the numbers behind Table 2, unrounded

Tables 1 and 2 are laid out cell for cell as in the paper: one row per line,
section rows (a cohort heading) have their first cell filled only.
"""
import logging

import numpy as np
import pandas as pd

from src import comparators
from src.data import COHORTS, SELF_LIMITED, TARGET
from src.metrics import all_metrics, calibration_intercept_slope, patient_bootstrap

logger = logging.getLogger(__name__)

MINUS = "\u2212"
COHORT_LABEL = {"all_epilepsies": "All types of epilepsies",
                "self_limited_excluded": "Self-limited epilepsies excluded"}
COHORT_SHORT = {"all_epilepsies": "All types of epilepsies",
                "self_limited_excluded": "Self-limited excluded"}
FAMILY = {"enet": "elastic-net LR", "lr": "L2 LR", "svm": "SVM", "rf": "random forest",
          "gb": "gradient boosting", "xgb": "XGBoost", "lgbm": "LightGBM"}
COMPARATOR_ROWS = {"lamberink": "AUROC, published nomogram",
                   "dai": "AUROC, pediatric risk score",
                   "self_limited": "AUROC, self-limited syndrome alone"}
TABLE1_LABELS = {
    TARGET: "Successful withdrawal",
    "Gender": "Male sex",
    "Age of seizure onset": "Age at seizure onset, months",
    "IED presence at diagnosis": "Presence of IEDs at diagnosis",
    "Abnormal MRI findings": "Abnormal MRI findings",
    SELF_LIMITED: "Self-limited epilepsy syndrome",
    "Significant Epilepsy Etiology": "Significant epilepsy etiology",
    "Developmental delay": "Presence of developmental delay at diagnosis",
    "Family history of epilepsy": "Family history of epilepsy",
    "History of febrile seizure": "History of febrile seizures",
    "Epilepsy type": "Epilepsy type",
    "Epilepsy type = F": "Focal",
    "Epilepsy type = FG": "Combined focal and generalized",
    "Epilepsy type = G": "Generalized",
    "Epilepsy type = U": "Unknown",
    "History of status epilepticus at diagnosis": "History of status epilepticus",
    "# of sz. before withdrawal": "10 or more seizures before withdrawal",
    "Epilepsy duration before withdrawal": "Epilepsy duration (onset to last seizure), months",
    "Sz. free interval before withdrawal":
        "Seizure-free interval (last seizure to withdrawal), months",
    "# of ASM before withdrawal": "Number of ASMs before withdrawal",
    "IED presence before withdrawal": "Presence of IEDs before withdrawal",
}


def selected_family(summary, cohort) -> str:
    return summary[(summary.cohort == cohort) & summary.selected].model.iloc[0]


def num(v, places=3):
    return f"{v:.{places}f}".replace("-", MINUS)


def ci(v, lo, hi):
    return f"{num(v)} ({num(lo)} to {num(hi)})"


# ---------------------------------------------------------------- Table 1
def _describe(col):
    if col.dtype == bool or set(col.dropna().unique()) <= {0, 1}:
        n = int(col.sum())
        return f"{n} ({n / len(col):.1%})"
    return f"{col.mean():.1f} \u00b1 {col.std():.1f}"


def _characteristics(dev, tmp) -> dict:
    """Characteristic key -> (development cell, temporal cell), in column order."""
    out = {}
    for c in [TARGET] + [c for c in dev.columns if c != TARGET]:
        if dev[c].dtype == object or str(dev[c].dtype) == "str":
            out[c] = ("", "")
            for level in sorted(set(dev[c]) | set(tmp[c])):
                out[f"{c} = {level}"] = tuple(_describe((d[c] == level).astype(int))
                                              for d in (dev, tmp))
        else:
            out[c] = (_describe(dev[c]), _describe(tmp[c]))
    return out


def table1(development, temporal) -> pd.DataFrame:
    a, b = (_characteristics(development[k], temporal[k]) for k in COHORTS)
    header = ["Characteristic"]
    for k in COHORTS:
        header += [f"{COHORT_SHORT[k]}, development (N = {len(development[k])})",
                   f"{COHORT_SHORT[k]}, temporal validation (N = {len(temporal[k])})"]
    rows = [[TABLE1_LABELS[key], *a[key], *b.get(key, ("NA", "NA"))] for key in a]
    return pd.DataFrame(rows, columns=header)


# ---------------------------------------------------------------- Table 2
def _performance(cohort, family, summary, oof, pred, comp, seed):
    """Every Table 2 number for one cohort: {(measure, sample): (value, lo, hi)}."""
    y_dev, y_tmp = oof.y_true.to_numpy(dtype=int), pred.y_true.to_numpy(dtype=int)
    p_dev = oof[f"{family}_prob"].to_numpy(dtype=float)
    p_tmp = pred[f"{family}_prob"].to_numpy(dtype=float)
    cv = summary[(summary.cohort == cohort) & (summary.model == family)].iloc[0]
    m_tmp = all_metrics(y_tmp, p_tmp)
    boot = {"dev": patient_bootstrap(y_dev, p_dev, np.asarray(oof.index), seed),
            "temporal": patient_bootstrap(y_tmp, p_tmp, np.arange(len(y_tmp)), seed)}
    out = {}
    for sample, y, p, ids in (("dev", y_dev, p_dev, oof.index), ("temporal", y_tmp, p_tmp, pred.index)):
        assert (comp[sample].index.astype(str) == ids.astype(str)).all() and \
            (comp[sample][TARGET].to_numpy() == y).all(), \
            f"{cohort} {sample}: comparator rows do not line up with the predictions"
        out[("n", sample)] = (len(y),)
        out[("observed", sample)] = (float(y.mean()),)
        out[("mean_predicted", sample)] = (float(p.mean()),)
        for metric in ("brier", "ipa", "auroc", "slope"):
            out[(metric, sample)] = boot[sample][metric]
        for k, v in comparators.auroc_table(y, comp[sample], seed).items():
            out[(k, sample)] = v
        out[("intercept", sample)] = (calibration_intercept_slope(y, p)[0],)
    # Development sensitivity and specificity: means over the outer folds.
    out[("sensitivity", "dev")] = (cv.cv_recall,)
    out[("specificity", "dev")] = (cv.cv_specificity,)
    out[("sensitivity", "temporal")] = (m_tmp["recall"],)
    out[("specificity", "temporal")] = (m_tmp["specificity"],)
    return out


def table2(blocks) -> pd.DataFrame:
    rows = []
    for cohort, family, v in blocks:
        both = lambda key, f: [f(*v[(key, s)]) for s in ("dev", "temporal")]
        rows.append([f"{COHORT_LABEL[cohort]}, {FAMILY[family]}", "", ""])
        rows += [["Patients, n"] + both("n", str),
                 ["Observed success rate"] + both("observed", lambda x: f"{100 * x:.1f}%"),
                 ["Mean predicted probability"] + both("mean_predicted", num),
                 ["Brier score"] + both("brier", ci),
                 ["IPA"] + both("ipa", ci),
                 ["AUROC, selected model"] + both("auroc", ci)]
        rows += [[label] + both(k, ci) for k, label in COMPARATOR_ROWS.items()
                 if (k, "dev") in v]
        rows += [["Calibration intercept"] + both("intercept", num),
                 ["Calibration slope"] + both("slope", ci),
                 ["Sensitivity at 0.5"] + both("sensitivity", num),
                 ["Specificity at 0.5"] + both("specificity", num)]
    return pd.DataFrame(rows, columns=["Measure", "Development cohort (out-of-fold)",
                                       "Temporal validation cohort"])


def build(development, temporal, paths, config, files):
    summary = pd.read_csv(paths.model_summary)
    seed = config["random_state"]
    table1(development, temporal).to_csv(paths.table("table1_baseline"), index=False)

    blocks, values = [], []
    for cohort in COHORTS:
        family = selected_family(summary, cohort)
        oof = pd.read_csv(paths.oof(cohort), index_col=0)
        pred = pd.read_csv(paths.predictions(cohort), index_col=0)
        comp = {"dev": comparators.scores(files["development"], cohort),
                "temporal": comparators.scores(files["temporal"], cohort)}
        v = _performance(cohort, family, summary, oof, pred, comp, seed)
        blocks.append((cohort, family, v))
        values += [{"cohort": cohort, "model": family, "measure": m, "sample": s,
                    "value": x[0], "lo": x[1] if len(x) > 1 else np.nan,
                    "hi": x[2] if len(x) > 1 else np.nan} for (m, s), x in v.items()]
    table2(blocks).to_csv(paths.table("table2_performance"), index=False)
    pd.DataFrame(values).to_csv(paths.table("table2_values"), index=False)
    logger.info(f"Tables written to {paths.tables}")
