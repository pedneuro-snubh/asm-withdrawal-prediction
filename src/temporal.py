"""
Stage 2: temporal validation.

The locked models are applied to the temporal sample without retuning,
reselection or recalibration. A Platt-scaled copy of each selected model,
fitted on development data only, is scored alongside as a sensitivity analysis.
"""
import logging

import joblib
import pandas as pd

from src.calibration import platt_scaled
from src.data import DISPLAY
from src.models import FAMILIES, split_xy

logger = logging.getLogger(__name__)


def run(development, temporal, paths, config):
    summary = pd.read_csv(paths.model_summary)
    for cohort, df in temporal.items():
        X, y, _ = split_xy(df)
        preds = pd.DataFrame({"y_true": y.values}, index=df.index)
        for family in FAMILIES:
            model = joblib.load(paths.model(family, cohort))
            preds[f"{family}_prob"] = model.predict_proba(X)[:, 1]

        selected = summary[(summary.cohort == cohort) & summary.selected].model.iloc[0]
        X_dev, y_dev, groups = split_xy(development[cohort])
        platt = platt_scaled(joblib.load(paths.selected_model(cohort)), X_dev, y_dev, groups,
                             cv=config["calibration"]["cv"],
                             random_state=config["random_state"])
        joblib.dump(platt, paths.platt_model(cohort))
        preds["selected_platt_prob"] = platt.predict_proba(X)[:, 1]

        preds.to_csv(paths.predictions(cohort))
        logger.info(f"{DISPLAY[cohort]}: {len(y)} patients scored "
                    f"(selected model: {selected})")
