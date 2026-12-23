"""
Stage 2: temporal validation.

The locked models are applied to the temporal sample without retuning,
reselection or recalibration.
"""
import logging

import joblib
import pandas as pd

from src.data import DISPLAY
from src.models import FAMILIES, split_xy

logger = logging.getLogger(__name__)


def run(temporal, paths):
    summary = pd.read_csv(paths.model_summary)
    for cohort, df in temporal.items():
        X, y, _ = split_xy(df)
        preds = pd.DataFrame({"y_true": y.values}, index=df.index)
        for family in FAMILIES:
            model = joblib.load(paths.model(family, cohort))
            preds[f"{family}_prob"] = model.predict_proba(X)[:, 1]
        preds.to_csv(paths.predictions(cohort))
        selected = summary[(summary.cohort == cohort) & summary.selected].model.iloc[0]
        logger.info(f"{DISPLAY[cohort]}: {len(y)} patients scored "
                    f"(selected model: {selected})")
