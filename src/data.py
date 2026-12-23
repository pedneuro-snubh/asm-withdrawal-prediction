"""
Load the development and temporal samples and derive the two analysis cohorts.

Both inputs are flat CSVs in one format (see data/README.md): `patient_id`, the
outcome `Withdrawal status` (1 = successful withdrawal), 16 encoded predictors
and `Abnormal EEG at start of withdrawal`, which is not a predictor: it is read
only by src/comparators.py and kept out of the model frames here. The self-limited-excluded cohort is derived, not supplied: it is
every row with `Classified as self-limited epilepsy == 0`, with that column
dropped.
"""
import logging
from pathlib import Path
from typing import Dict

import pandas as pd

logger = logging.getLogger(__name__)

ID_COL = "patient_id"
TARGET = "Withdrawal status"
SELF_LIMITED = "Classified as self-limited epilepsy"
# Inputs of the published comparator scores that are not model predictors.
NOT_PREDICTORS = ("Abnormal EEG at start of withdrawal",)
COHORTS = ("all_epilepsies", "self_limited_excluded")
DISPLAY = {
    "all_epilepsies": "All types of epilepsies",
    "self_limited_excluded": "Self-limited epilepsies excluded",
}
# A count that is 0/1 in one sample is still a count, and must be scaled like
# one in every sample. Columns whose name contains one of these stay numeric.
NOT_BOOLEAN = ("#", "duration", "interval", "age")


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (see data/README.md).")
    df = pd.read_csv(path)
    if ID_COL not in df.columns or TARGET not in df.columns:
        raise KeyError(f"{path}: needs '{ID_COL}' and '{TARGET}' columns.")

    frame = df.drop(columns=[ID_COL, *[c for c in NOT_PREDICTORS if c in df.columns]])
    # dtypes drive preprocessing: bool passes through, numbers are scaled,
    # strings are one-hot encoded.
    for c in frame.columns:
        if any(k in c.lower() for k in NOT_BOOLEAN) or frame[c].dtype == object:
            continue
        if frame[c].dropna().isin([0, 1]).all():
            frame[c] = frame[c].astype(bool)
    frame.index = pd.Index(df[ID_COL].values, name=ID_COL)
    return frame


def split_cohorts(frame: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    removed = frame[~frame[SELF_LIMITED].astype(bool)].drop(columns=[SELF_LIMITED]).copy()
    return {"all_epilepsies": frame, "self_limited_excluded": removed}


def load_development(path) -> Dict[str, pd.DataFrame]:
    cohorts = split_cohorts(_read(Path(path)))
    for k, d in cohorts.items():
        logger.info(f"Development, {DISPLAY[k]}: {len(d)} attempts, "
                    f"{d.index.nunique()} patients, {d[TARGET].mean():.1%} successful")
    return cohorts


def align_to(df: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Put a frame on the reference frame's columns, order and dtypes."""
    missing = [c for c in reference.columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    out = df.loc[:, list(reference.columns)].copy()
    na = out.columns[out.isna().any()].tolist()
    if na:
        raise ValueError(f"Missing values in {na}; the models have no missing-data path.")
    for col, dtype in reference.dtypes.items():
        if pd.api.types.is_bool_dtype(dtype):
            out[col] = out[col].astype(bool)
        elif pd.api.types.is_integer_dtype(dtype):
            out[col] = out[col].astype("int64")
        elif pd.api.types.is_float_dtype(dtype):
            out[col] = out[col].astype("float64")
        else:
            out[col] = out[col].astype(str)
    return out


def load_temporal(path, development: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """The temporal sample, split the same way and aligned to the development frames."""
    cohorts = split_cohorts(_read(Path(path)))
    out = {k: align_to(cohorts[k], development[k]) for k in COHORTS}
    for k, d in out.items():
        logger.info(f"Temporal, {DISPLAY[k]}: {len(d)} patients, "
                    f"{d[TARGET].mean():.1%} successful")
    return out
