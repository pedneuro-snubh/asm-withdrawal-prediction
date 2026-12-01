"""
Model families, nested cross-validation and the final refit.

  * Performance is estimated by nested, repeated, stratified cross-validation
    grouped by patient: the inner loop tunes hyperparameters, the outer loop
    scores, and no patient appears on both sides of any split.
  * Families are compared on the mean outer-fold Brier score (AUROC breaks
    ties). Threshold metrics are reported but never used to choose anything.
  * The selected family is refitted on all development data, with
    hyperparameters re-tuned by grouped inner cross-validation.
  * Classes are not reweighted, so predicted probabilities keep the observed
    outcome frequency.
"""
import logging
from typing import Dict, List

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.data import TARGET
from src.metrics import all_metrics, brier, ipa

logger = logging.getLogger(__name__)

SELECTION_SCORING = "neg_brier_score"
FAMILIES = ("lr", "enet", "svm", "rf", "gb", "xgb", "lgbm")


def split_xy(df: pd.DataFrame):
    """Predictors, outcome and patient groups (the frame's index)."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)
    return X, y, np.asarray(df.index)


class ModelTrainer:
    def __init__(self, random_state=42, inner_splits=5, outer_splits=5, outer_repeats=3):
        self.random_state = random_state
        self.inner_splits = inner_splits
        self.outer_splits = outer_splits
        self.outer_repeats = outer_repeats

    # ---------------------------------------------------------- pipeline

    @staticmethod
    def preprocessor(X: pd.DataFrame) -> ColumnTransformer:
        """Scale numeric columns, one-hot encode string columns, pass booleans through."""
        return ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), X.select_dtypes(include=["number"]).columns.tolist()),
                ("cat", OneHotEncoder(handle_unknown="ignore"),
                 X.select_dtypes(include=["object", "str"]).columns.tolist()),
            ],
            remainder="passthrough",
        )

    def selector(self):
        """L1-penalized feature selector; `max_features` is tuned and None disables it."""
        return SelectFromModel(
            LogisticRegression(penalty="l1", solver="liblinear", C=0.1,
                               random_state=self.random_state),
            threshold=-np.inf,
            max_features=None,
        )

    def model_space(self) -> Dict[str, dict]:
        rs = self.random_state
        return {
            "lr": {
                "estimator": LogisticRegression(max_iter=2000, random_state=rs),
                "grid": {"model__C": [0.01, 0.1, 1.0, 10.0],
                         "selector__max_features": [8, 12, None]},
            },
            "enet": {
                "estimator": LogisticRegression(penalty="elasticnet", solver="saga",
                                                max_iter=5000, random_state=rs),
                "grid": {"model__C": [0.1, 1.0], "model__l1_ratio": [0.2, 0.5, 0.8],
                         "selector__max_features": [None]},
            },
            "svm": {
                "estimator": SVC(probability=True, random_state=rs),
                "grid": {"model__C": [0.1, 1.0, 10.0], "model__kernel": ["rbf", "linear"],
                         "selector__max_features": [8, None]},
            },
            "rf": {
                "estimator": RandomForestClassifier(n_estimators=300, random_state=rs),
                "grid": {"model__max_depth": [3, 5, None], "model__min_samples_leaf": [1, 5],
                         "selector__max_features": [None]},
            },
            "gb": {
                "estimator": GradientBoostingClassifier(random_state=rs),
                "grid": {"model__max_depth": [2, 3], "model__n_estimators": [100, 200],
                         "model__learning_rate": [0.01, 0.05],
                         "selector__max_features": [None]},
            },
            "xgb": {
                "estimator": XGBClassifier(
                    objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                    subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, min_child_weight=5,
                    n_jobs=1, random_state=rs),
                "grid": {"model__max_depth": [2, 3], "model__n_estimators": [200, 400],
                         "model__learning_rate": [0.01, 0.05],
                         "selector__max_features": [None]},
            },
            "lgbm": {
                "estimator": LGBMClassifier(
                    objective="binary", subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.8, reg_lambda=1.0, min_child_samples=10,
                    n_jobs=1, verbosity=-1, random_state=rs),
                "grid": {"model__num_leaves": [4, 8], "model__n_estimators": [200, 400],
                         "model__learning_rate": [0.01, 0.05],
                         "selector__max_features": [None]},
            },
        }

    def pipeline(self, X, estimator) -> Pipeline:
        return Pipeline([("preprocessor", self.preprocessor(X)),
                         ("selector", self.selector()),
                         ("model", estimator)])

    def _search(self, X, spec) -> GridSearchCV:
        inner = StratifiedGroupKFold(n_splits=self.inner_splits, shuffle=True,
                                     random_state=self.random_state)
        return GridSearchCV(self.pipeline(X, spec["estimator"]), spec["grid"], cv=inner,
                            scoring=SELECTION_SCORING, n_jobs=-1, refit=True)

    # -------------------------------------------------------- evaluation

    def _outer_splits(self, X, y, groups):
        """Repeated stratified grouped folds; each repeat uses a different seed."""
        splits = []
        for r in range(self.outer_repeats):
            cv = StratifiedGroupKFold(n_splits=self.outer_splits, shuffle=True,
                                      random_state=self.random_state + r)
            splits.extend(cv.split(X, y, groups))
        return splits

    def nested_evaluate(self, X, y, groups) -> List[Dict]:
        """
        One entry per family: outer-fold means and SDs, out-of-fold
        probabilities averaged over repeats, and hyperparameter stability.
        """
        y = np.asarray(y, dtype=int)
        groups = np.asarray(groups)
        splits = self._outer_splits(X, y, groups)
        results = []
        for name, spec in self.model_space().items():
            logger.info(f"  nested CV: {name} ({len(splits)} outer folds)")
            oof_sum, oof_count = np.zeros(len(y)), np.zeros(len(y))
            fold_rows, chosen = [], []
            for train_idx, test_idx in splits:
                search = self._search(X.iloc[train_idx], spec)
                search.fit(X.iloc[train_idx], y[train_idx], groups=groups[train_idx])
                chosen.append(str(search.best_params_))
                prob = search.predict_proba(X.iloc[test_idx])[:, 1]
                oof_sum[test_idx] += prob
                oof_count[test_idx] += 1
                fold_rows.append(all_metrics(y[test_idx], prob))

            folds = pd.DataFrame(fold_rows)
            oof_prob = oof_sum / np.maximum(oof_count, 1)
            entry = {
                "model_name": name,
                "oof_prob": oof_prob,
                "modal_params": pd.Series(chosen).mode().iloc[0],
                "param_stability": pd.Series(chosen).value_counts(normalize=True).iloc[0],
            }
            for col in folds.columns:
                entry[f"cv_{col}"] = float(folds[col].mean())
                entry[f"cv_{col}_sd"] = float(folds[col].std())
            entry["oof_brier"] = brier(y, oof_prob)
            entry["oof_ipa"] = ipa(y, oof_prob)
            results.append(entry)
        return results

    def fit_final(self, X, y, model_name, groups):
        """Refit one family on all development data, tuning by grouped inner CV."""
        search = self._search(X, self.model_space()[model_name])
        search.fit(X, np.asarray(y, dtype=int), groups=np.asarray(groups))
        logger.info(f"  final {model_name}: {search.best_params_}")
        return search.best_estimator_, search.best_params_

    @staticmethod
    def select(evaluations: List[Dict]) -> Dict:
        """Lowest mean outer-fold Brier score; AUROC breaks ties."""
        return sorted(evaluations, key=lambda e: (e["cv_brier"], -e.get("cv_auroc", 0.0)))[0]
