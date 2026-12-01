"""
Stage 1: model development.

For each cohort, every family is evaluated by nested grouped cross-validation,
the family with the lowest outer-fold Brier score is selected, and every family
is refitted on all development data (the non-selected ones are kept only for the
supplementary comparison).
"""
import logging

import joblib
import numpy as np
import pandas as pd

from src.data import DISPLAY
from src.models import ModelTrainer, split_xy

logger = logging.getLogger(__name__)

SUMMARY_COLUMNS = [
    "cohort", "model", "n", "cv_brier", "cv_brier_sd", "cv_ipa", "cv_auroc", "cv_auroc_sd",
    "cv_auprc", "cv_f1", "cv_accuracy", "cv_precision", "cv_recall", "cv_specificity",
    "oof_brier", "oof_ipa", "param_stability", "modal_params", "final_params", "selected",
]


def trainer_from(config) -> ModelTrainer:
    m = config["modeling"]
    return ModelTrainer(config["random_state"], m["inner_cv_splits"],
                        m["outer_cv_splits"], m["outer_cv_repeats"])


def run(development, paths, config):
    trainer = trainer_from(config)
    rows = []
    for cohort, df in development.items():
        X, y, groups = split_xy(df)
        logger.info(f"{DISPLAY[cohort]}: {len(y)} rows, {len(set(groups))} patients, "
                    f"{int(min(y.sum(), len(y) - y.sum()))} events in the minority class")
        evaluations = trainer.nested_evaluate(X, y, groups)
        best = trainer.select(evaluations)
        logger.info(f"{DISPLAY[cohort]}: selected {best['model_name']} "
                    f"(outer-fold Brier {best['cv_brier']:.4f})")

        oof = pd.DataFrame({"y_true": np.asarray(y, dtype=int)}, index=df.index)
        for e in evaluations:
            name = e["model_name"]
            estimator, params = trainer.fit_final(X, y, name, groups)
            joblib.dump(estimator, paths.model(name, cohort))
            if name == best["model_name"]:
                joblib.dump(estimator, paths.selected_model(cohort))
            oof[f"{name}_prob"] = e["oof_prob"]
            row = {"cohort": cohort, "model": name, "n": len(y),
                   "final_params": str(params), "selected": name == best["model_name"]}
            row.update({k: v for k, v in e.items() if k.startswith(("cv_", "oof_b", "oof_i"))})
            row["param_stability"] = e["param_stability"]
            row["modal_params"] = e["modal_params"]
            rows.append(row)
        oof.to_csv(paths.oof(cohort))

    summary = pd.DataFrame(rows)
    summary = summary[[c for c in SUMMARY_COLUMNS if c in summary.columns]]
    summary.sort_values(["cohort", "cv_brier"]).to_csv(paths.model_summary, index=False)
    logger.info(f"Development results written to {paths.development}")
