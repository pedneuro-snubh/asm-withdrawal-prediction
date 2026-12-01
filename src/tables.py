"""
Stage 3a: result tables. Nothing here refits a model; every number is computed
from the stored out-of-fold and temporal predictions.

  table1_<cohort>              baseline characteristics, development vs temporal, with SMDs
  table2_development           every family, means over the outer folds
  table3_transport             selected model, development (out-of-fold) vs temporal,
                               patient bootstrap 95% CIs
  calibration                  calibration intercept and slope, mean predicted, observed
  tableS1_temporal_families    every family on the temporal sample
  tableS2_platt                selected model with and without Platt scaling, temporal
"""
import logging

import numpy as np
import pandas as pd

from src.data import COHORTS, TARGET
from src.metrics import (all_metrics, auroc_ipa_bootstrap, calibration_intercept_slope,
                         patient_bootstrap, standardized_mean_difference)

logger = logging.getLogger(__name__)

METRICS = ("brier", "ipa", "auroc", "auprc", "f1", "recall", "specificity")


def selected_family(summary, cohort) -> str:
    return summary[(summary.cohort == cohort) & summary.selected].model.iloc[0]


def _describe(col):
    if col.dtype == bool or set(col.dropna().unique()) <= {0, 1}:
        n = int(col.sum())
        return f"{n} ({n / len(col):.1%})"
    return f"{col.mean():.1f} ± {col.std():.1f}"


def table1(dev: pd.DataFrame, tmp: pd.DataFrame) -> pd.DataFrame:
    n_dev, n_tmp = len(dev), len(tmp)
    dcol, tcol = f"Development (N = {n_dev})", f"Temporal (N = {n_tmp})"
    rows = []
    for c in [TARGET] + [c for c in dev.columns if c != TARGET]:
        if dev[c].dtype == object or str(dev[c].dtype) == "str":
            for level in sorted(set(dev[c].dropna()) | set(tmp[c].dropna())):
                d, t = (dev[c] == level).astype(int), (tmp[c] == level).astype(int)
                rows.append({"Characteristic": f"{c} = {level}",
                             dcol: f"{d.sum()} ({d.mean():.1%})",
                             tcol: f"{t.sum()} ({t.mean():.1%})",
                             "SMD": round(standardized_mean_difference(d, t), 3)})
            continue
        rows.append({"Characteristic": "Successful withdrawal" if c == TARGET else c,
                     dcol: _describe(dev[c]), tcol: _describe(tmp[c]),
                     "SMD": round(standardized_mean_difference(dev[c], tmp[c]), 3)})
    return pd.DataFrame(rows)


def build(development, temporal, paths, config):
    summary = pd.read_csv(paths.model_summary)
    seed = config["random_state"]
    t2, s1, transport, calib, platt = [], [], [], [], []

    for cohort in COHORTS:
        dev_df, tmp_df = development[cohort], temporal[cohort]
        table1(dev_df, tmp_df).to_csv(paths.table(f"table1_{cohort}"), index=False)

        oof = pd.read_csv(paths.oof(cohort), index_col=0)
        pred = pd.read_csv(paths.predictions(cohort), index_col=0)
        y_dev = oof.y_true.to_numpy(dtype=int)
        y_tmp = pred.y_true.to_numpy(dtype=int)

        for _, r in summary[summary.cohort == cohort].iterrows():
            fam = r.model
            t2.append({"cohort": cohort, "model": fam, "selected": bool(r.selected),
                       "n": int(r.n), **{m: r[f"cv_{m}"] for m in METRICS},
                       "brier_sd": r.cv_brier_sd, "auroc_sd": r.cv_auroc_sd,
                       "stability": r.param_stability, "final_params": r.final_params})
            m = all_metrics(y_tmp, pred[f"{fam}_prob"].to_numpy(dtype=float))
            s1.append({"cohort": cohort, "model": fam, "selected": bool(r.selected),
                       "n": len(y_tmp), **{k: m[k] for k in METRICS}})

        fam = selected_family(summary, cohort)
        p_dev = oof[f"{fam}_prob"].to_numpy(dtype=float)
        p_tmp = pred[f"{fam}_prob"].to_numpy(dtype=float)
        dev_ci = patient_bootstrap(y_dev, p_dev, np.asarray(oof.index), seed)
        tmp_ci = patient_bootstrap(y_tmp, p_tmp, np.arange(len(y_tmp)), seed)
        for metric in dev_ci:
            transport.append({
                "cohort": cohort, "model": fam, "metric": metric,
                "dev": dev_ci[metric][0], "dev_lo": dev_ci[metric][1], "dev_hi": dev_ci[metric][2],
                "temporal": tmp_ci[metric][0], "temporal_lo": tmp_ci[metric][1],
                "temporal_hi": tmp_ci[metric][2],
                "dev_patients": int(oof.index.nunique()), "dev_rows": len(oof),
                "temporal_n": len(y_tmp)})

        for sample, y, p in (("development (out-of-fold)", y_dev, p_dev),
                             ("temporal", y_tmp, p_tmp)):
            icpt, slope = calibration_intercept_slope(y, p)
            calib.append({"cohort": cohort, "model": fam, "sample": sample, "n": len(y),
                          "intercept": icpt, "slope": slope,
                          "mean_predicted": float(p.mean()), "observed": float(y.mean())})

        for variant, p in (("uncalibrated", p_tmp),
                           ("Platt-scaled", pred.selected_platt_prob.to_numpy(dtype=float))):
            ci = auroc_ipa_bootstrap(y_tmp, p, seed)
            platt.append({"cohort": cohort, "model": fam, "variant": variant, "n": len(y_tmp),
                          "auroc": ci["auroc"][0], "auroc_lo": ci["auroc"][1],
                          "auroc_hi": ci["auroc"][2], "ipa": ci["ipa"][0],
                          "ipa_lo": ci["ipa"][1], "ipa_hi": ci["ipa"][2],
                          "mean_predicted": float(p.mean()), "observed": float(y_tmp.mean())})

    order = ["cohort", "brier"]
    pd.DataFrame(t2).sort_values(order).to_csv(paths.table("table2_development"), index=False)
    s1 = pd.DataFrame(s1)
    s1["dev_brier"] = pd.DataFrame(t2)["brier"].values
    (s1.sort_values(["cohort", "dev_brier"]).drop(columns="dev_brier")
       .to_csv(paths.table("tableS1_temporal_families"), index=False))
    pd.DataFrame(transport).to_csv(paths.table("table3_transport"), index=False)
    pd.DataFrame(calib).to_csv(paths.table("calibration"), index=False)
    pd.DataFrame(platt).to_csv(paths.table("tableS2_platt"), index=False)
    logger.info(f"Tables written to {paths.tables}")
