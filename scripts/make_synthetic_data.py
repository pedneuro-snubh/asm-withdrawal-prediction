"""
Generate synthetic development and temporal samples so the pipeline runs
without patient data.

Nothing here is estimated from the study cohorts. Every prevalence and outcome
coefficient was written by hand from clinical plausibility, so the files carry
no information about real patients, and results on them do not reproduce the
paper's numbers.

    python scripts/make_synthetic_data.py
"""
import os

import numpy as np
import pandas as pd

OUT_DIR = "data/synthetic"
TARGET = "Withdrawal status"
SELF_LIMITED = "Classified as self-limited epilepsy"
COLUMNS = [
    "patient_id", TARGET, "Gender", "Age of seizure onset", "IED presence at diagnosis",
    "Abnormal MRI findings", SELF_LIMITED, "Significant Epilepsy Etiology",
    "Developmental delay", "Family history of epilepsy", "History of febrile seizure",
    "Epilepsy type", "History of status epilepticus at diagnosis",
    "# of sz. before withdrawal", "Epilepsy duration before withdrawal",
    "Sz. free interval before withdrawal", "# of ASM before withdrawal",
    "IED presence before withdrawal", "Abnormal EEG at start of withdrawal",
]
PREVALENCE = {
    "Gender": 0.52,
    "IED presence at diagnosis": 0.85,
    "Abnormal MRI findings": 0.10,
    SELF_LIMITED: 0.35,
    "Significant Epilepsy Etiology": 0.12,
    "Developmental delay": 0.10,
    "Family history of epilepsy": 0.08,
    "History of febrile seizure": 0.20,
    "History of status epilepticus at diagnosis": 0.06,
    "IED presence before withdrawal": 0.25,
}
EPILEPSY_TYPE = {"F": 0.48, "G": 0.33, "U": 0.15, "FG": 0.04}
# Log-odds of successful withdrawal. Signs follow the clinical literature;
# magnitudes are invented.
INTERCEPT = 0.55
EFFECTS = {
    SELF_LIMITED: +1.30,
    "IED presence before withdrawal": -0.95,
    "Abnormal MRI findings": -0.80,
    "Significant Epilepsy Etiology": -0.70,
    "Developmental delay": -0.55,
    "History of status epilepticus at diagnosis": -0.40,
    "Family history of epilepsy": -0.15,
    "History of febrile seizure": +0.10,
    "IED presence at diagnosis": -0.25,
}
EFFECTS_CONTINUOUS = {  # per standardized unit
    "Age of seizure onset": +0.25,
    "Epilepsy duration before withdrawal": -0.45,
    "Sz. free interval before withdrawal": +0.35,
    "# of ASM before withdrawal": -0.50,
    "# of sz. before withdrawal": -0.60,
}
# The temporal sample differs in case mix, as a later accrual period would.
TEMPORAL_SHIFT = {"IED presence before withdrawal": 0.35, "Significant Epilepsy Etiology": 0.22,
                  "IED presence at diagnosis": 0.75}


def _standardize(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / x.std() if x.std() > 0 else np.zeros_like(x)


def generate(n, seed, prefix, repeat_share=0.0, shift=None):
    rng = np.random.default_rng(seed)
    n_repeat = int(round(n * repeat_share))
    ids = [f"{prefix}{i + 1:03d}" for i in range(n - n_repeat)]
    ids += list(rng.choice(ids, size=n_repeat, replace=False))
    df = pd.DataFrame({"patient_id": ids})

    prevalence = {**PREVALENCE, **(shift or {})}
    for col, p in prevalence.items():
        df[col] = rng.binomial(1, p, n)
    df["Epilepsy type"] = rng.choice(list(EPILEPSY_TYPE), size=n, p=list(EPILEPSY_TYPE.values()))
    df["Age of seizure onset"] = np.clip(rng.lognormal(4.3, 0.6, n), 0, 300).round().astype(int)
    df["Epilepsy duration before withdrawal"] = np.clip(
        rng.lognormal(3.5, 0.8, n), 0, 300).round().astype(int)
    df["Sz. free interval before withdrawal"] = np.clip(
        24 + rng.lognormal(2.4, 0.5, n), 0, 300).round().astype(int)
    df["# of ASM before withdrawal"] = np.clip(1 + rng.poisson(0.25, n), 1, 10).astype(int)
    df["# of sz. before withdrawal"] = rng.binomial(1, 0.22, n)

    logit = np.full(n, INTERCEPT)
    for col, beta in EFFECTS.items():
        logit += beta * df[col].to_numpy(dtype=float)
    for col, beta in EFFECTS_CONTINUOUS.items():
        logit += beta * _standardize(df[col])
    df[TARGET] = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    # Not a model predictor (an input of the Dai 2025 comparator score): any
    # EEG abnormality, so always abnormal when IEDs are present.
    df["Abnormal EEG at start of withdrawal"] = np.maximum(
        df["IED presence before withdrawal"], rng.binomial(1, 0.08, n))
    return df[COLUMNS]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    samples = {
        "development": generate(300, seed=1, prefix="P", repeat_share=0.03),
        "temporal": generate(80, seed=2, prefix="T", shift=TEMPORAL_SHIFT),
    }
    for name, df in samples.items():
        path = os.path.join(OUT_DIR, f"{name}.csv")
        df.to_csv(path, index=False)
        print(f"{path}: {len(df)} rows, {df.patient_id.nunique()} patients, "
              f"{df[TARGET].mean():.1%} successful")


if __name__ == "__main__":
    main()
