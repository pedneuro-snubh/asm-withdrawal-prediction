"""Scores of 2 published ASM-withdrawal tools, applied to our cohort for comparison (Table 2).

1. Lamberink 2017 nomogram (IPD meta-analysis): nomogram_points(), recurrence_risk().
2. Dai 2025 pediatric risk score (eClinicalMedicine 2025;82:103154), the version without
   EEG after tapering (supplementary Table S5): dai_score().

Higher points or scores mean a higher risk of recurrence, so rank patients by -score
when computing the AUROC for successful withdrawal.
"""
import numpy as np

# ---------------------------------------------------------------------------
# 1. Lamberink 2017 nomogram
# Source: Lancet Neurol 2017;16:523-31, Figure 2A and appendix Supplementary table 7.
# Continuous predictors: tick positions read from the vector text of Figure 2A and
# interpolated on the 0-20 Points axis. Binary predictors: 5.5 * ln(HR) / ln(1/0.57),
# anchored on the 5.5 points the paper gives for "no self-limiting epilepsy syndrome".
# Check: the legend example (onset 3 y, 1 y active, 2 y seizure-free, no syndrome) gives
# 27.3 points and risks 0.27 (2 y) and 0.35 (5 y); the paper reports 27.5, 0.28, 0.36.
# Our columns: age = 'Age of Onset (month)'/12; duration = 'Epilepsy duration before
# withdrawl (months)'/12; seizure-free interval = 'Sz free interval before withdrawl
# (months)'/12; febrile = 'History of febrile sz.'; ten_plus = '# of sz. before 1st
# withdrawal Category'; self_limited = SL flag used by the models; dev_delay =
# 'Developmental delay'; eeg = 'IED at withdrawal'.
# ---------------------------------------------------------------------------


_X0, _X20 = 133.5, 369.8                      # x of 0 and 20 on the Points axis (PDF units)
_pts = lambda x: (x - _X0) / (_X20 - _X0) * 20

_DURATION = [(0, 134.4), (1, 154.7), (2, 174.5), (3, 191.0), (4, 203.9), (5, 213.8), (6, 220.7),
             (10, 234.8), (20, 242.2), (30, 249.9), (40, 257.8)]
_SF_INTERVAL = [(0, 369.5), (2, 369.9), (3, 364.6), (4, 355.4), (5, 344.8), (6, 333.3), (7, 322.8),
                (8, 311.6), (9, 301.1), (10, 289.0), (11, 278.3), (12, 266.7), (13, 255.1),
                (14, 245.2), (15, 233.6), (16, 221.6), (17, 211.2), (18, 200.4), (19, 187.6),
                (20, 177.9), (21, 167.4), (22, 155.8), (23, 143.8), (24, 133.5)]
_AGE = [(0, 164.3), (1, 151.3), (2, 140.0), (3, 134.0), (4, 133.6), (5, 143.3), (6, 158.4),
        (7, 176.0), (8, 190.6), (9, 200.6), (10, 206.8), (25, 211.8), (35, 217.1), (40, 222.0),
        (45, 226.9), (50, 232.7), (55, 237.7), (60, 243.1), (65, 248.5), (70, 254.3),
        (75, 259.7), (80, 265.7)]

_K = 5.5 / np.log(1 / 0.57)
BINARY_POINTS = {
    "febrile": _K * np.log(1.40),
    "ten_plus": _K * np.log(1.38),
    "no_self_limited": 5.5,
    "dev_delay": _K * np.log(1.23),
    "eeg": _K * np.log(1.50),
}

_T0, _T55 = 133.4, 370.3                      # Total points axis
_tot = lambda x: (x - _T0) / (_T55 - _T0) * 55
_RISK2 = [(0.1, 203.4), (0.2, 236.3), (0.3, 256.8), (0.4, 272.7), (0.5, 285.9), (0.6, 298.3),
          (0.7, 309.9), (0.8, 322.9), (0.9, 338.5)]
_RISK5 = [(0.1, 189.0), (0.2, 221.9), (0.3, 242.4), (0.4, 258.2), (0.5, 271.4), (0.6, 283.8),
          (0.7, 295.5), (0.8, 308.4), (0.9, 324.1)]


def _interp(table, value):
    xs = np.array([v for v, _ in table], float)
    ps = np.array([_pts(x) for _, x in table])
    order = np.argsort(xs)
    return np.interp(value, xs[order], ps[order])


def _fit(table):
    t = np.array([_tot(x) for _, x in table])
    c = np.log(-np.log(1 - np.array([r for r, _ in table])))
    slope, intercept = np.polyfit(t, c, 1)
    return intercept, slope


_A2, _B2 = _fit(_RISK2)
_A5, _B5 = _fit(_RISK5)


def nomogram_points(age_years, duration_years, sf_interval_years, febrile, ten_plus,
                    self_limited, dev_delay, eeg):
    """Total nomogram points. Binary inputs are 0/1; arrays are accepted."""
    return (_interp(_AGE, age_years) + _interp(_DURATION, duration_years)
            + _interp(_SF_INTERVAL, sf_interval_years)
            + BINARY_POINTS["febrile"] * np.asarray(febrile)
            + BINARY_POINTS["ten_plus"] * np.asarray(ten_plus)
            + BINARY_POINTS["no_self_limited"] * (1 - np.asarray(self_limited))
            + BINARY_POINTS["dev_delay"] * np.asarray(dev_delay)
            + BINARY_POINTS["eeg"] * np.asarray(eeg))


def recurrence_risk(points, years=2):
    """Predicted recurrence risk at 2 or 5 years from total points."""
    a, b = (_A2, _B2) if years == 2 else (_A5, _B5)
    return 1 - np.exp(-np.exp(a + b * np.asarray(points)))




# ---------------------------------------------------------------------------
# 2. Dai 2025 pediatric risk score, version without EEG after tapering (Table S5, max 14)
# Item mapping to our data:
#   age at first seizure >= 10 y          -> 'Age of Onset (month)' >= 120          (2)
#   duration of epilepsy >= 3 y           -> 'Epilepsy duration before withdrawl (months)' >= 36 (2)
#   abnormal EEG at start of tapering     -> 'EEG at 1st withdrawal category' not 'N'
#                                            (epileptiform discharges or background slowing) (2)
#   history of febrile seizure            -> 'History of febrile sz.'               (2)
#   intellectual disability               -> 'Developmental delay' (proxy)           (2)
#   abnormal neurological exam/motor deficit -> not recorded, scored 0              (1)
#   overall number of ASMs >= 2           -> '# of AED before withdrawal' >= 2      (2)
#   only focal-onset seizures             -> 'Epilepsy type' == 'F' (proxy)         (1)
# ---------------------------------------------------------------------------
def dai_score(age_months, duration_months, eeg_abnormal_at_start, febrile, intellectual_disability,
              n_asm, focal_only, motor_deficit=0):
    """Dai 2025 score without post-tapering EEG; binary inputs are 0/1, arrays accepted."""
    return (2 * (np.asarray(age_months) >= 120) + 2 * (np.asarray(duration_months) >= 36)
            + 2 * np.asarray(eeg_abnormal_at_start) + 2 * np.asarray(febrile)
            + 2 * np.asarray(intellectual_disability) + 1 * np.asarray(motor_deficit)
            + 2 * (np.asarray(n_asm) >= 2) + 1 * np.asarray(focal_only))


if __name__ == "__main__":
    p = nomogram_points(3, 1, 2, 0, 0, 0, 0, 0)
    print(f"example: {p:.1f} points, 2-year risk {recurrence_risk(p, 2):.2f}, "
          f"5-year risk {recurrence_risk(p, 5):.2f} (paper: 27.5, 0.28, 0.36)")
    print("Dai score, all items present:", dai_score(130, 40, 1, 1, 1, 2, 1, 1))
