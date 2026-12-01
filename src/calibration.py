"""
Platt scaling of the selected model, as a sensitivity analysis.

The final model is fitted on all development data, so the calibrator is fitted
on the same data by patient-grouped cross-validation: each calibrator is fitted
on the fold its model copy did not see. The temporal sample is never used.
"""
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold


def platt_scaled(base_estimator, X, y, groups, cv=5, random_state=42):
    y = np.asarray(y, dtype=int)
    splits = list(StratifiedGroupKFold(n_splits=cv, shuffle=True, random_state=random_state)
                  .split(X, y, np.asarray(groups)))
    model = CalibratedClassifierCV(clone(base_estimator), method="sigmoid", cv=splits)
    return model.fit(X, y)
