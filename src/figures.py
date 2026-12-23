"""
Stage 3b: the paper's Figures 2 to 4. Nothing here refits a model: SHAP values
are recomputed from the saved selected models, and every other panel is drawn
from the stored temporal predictions.

  figure2_temporal_predictions  each temporal patient's predicted probability,
                                colored by the observed outcome
  figure3_decision_curve        net benefit in the temporal sample: the model
                                against tapering everyone and tapering no one
  figure4_shap                  SHAP summary of the selected model
                                (mean absolute values in development/shap_importance_*.csv)

Each has panels (a) all types of epilepsies and (b) self-limited excluded.
"""
import logging

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch

from src import figure_style as fs
from src.data import COHORTS, TARGET
from src.explain import compute_shap
from src.figure_style import (AXIS, INK, MODEL_BLUE, NEUTRAL, PRIMARY, RULE, TAPER_ALL,
                              TAPER_NONE)
from src.metrics import net_benefit, patient_bootstrap
from src.tables import selected_family

logger = logging.getLogger(__name__)


def _num(x, places=3):
    """Format with a typographic minus."""
    return f"{x:.{places}f}".replace("-", "\u2212")


def _temporal(paths, summary):
    """(cohort, y_true, probability of the selected model) per cohort."""
    out = []
    for cohort in COHORTS:
        pred = pd.read_csv(paths.predictions(cohort), index_col=0)
        family = selected_family(summary, cohort)
        out.append((cohort, pred.y_true.to_numpy(dtype=int),
                    pred[f"{family}_prob"].to_numpy(dtype=float)))
    return out


# ------------------------------------------------------------------ Figure 2

def _patient_bars(ax, y_true, y_prob, seed, threshold=0.5):
    """One bar per patient, sorted by predicted probability, colored by outcome."""
    order = np.argsort(y_prob, kind="stable")
    probs, truth = y_prob[order] * 100, y_true[order]
    x = np.arange(1, len(probs) + 1)
    ax.bar(x, probs, width=0.92, color=np.where(truth == 1, PRIMARY, NEUTRAL), linewidth=0)

    thr = threshold * 100
    ax.axhline(thr, color=INK, ls=(0, (4, 3)), lw=1.6, zorder=4)
    for text, dy, va in (("Predicted success", 2.5, "bottom"), ("Predicted failure", -2.5, "top")):
        ax.annotate(text, xy=(0.012, thr + dy), xycoords=("axes fraction", "data"),
                    ha="left", va=va, fontsize=fs.SIZE_SMALL, color=INK)

    ax.set_xlim(0.2, len(probs) + 0.8)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("Patients, ranked by predicted probability")
    ax.set_ylabel("Predicted probability of\nsuccessful withdrawal (%)")

    auc, lo, hi = patient_bootstrap(y_true, y_prob, np.arange(len(y_true)), seed)["auroc"]
    ax.text(0.0, 1.02, f"AUROC {_num(auc)} (95% CI {_num(lo)} to {_num(hi)})",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=fs.SIZE_SMALL, color=AXIS)
    ax.legend(handles=[Patch(facecolor=PRIMARY, label="Withdrawal succeeded"),
                       Patch(facecolor=NEUTRAL, label="Withdrawal failed")],
              title="Observed outcome", loc="upper left",
              title_fontsize=fs.SIZE_SMALL, alignment="left")


def figure2(paths, summary, seed):
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 11.0), gridspec_kw={"hspace": 0.55})
    for ax, letter, (cohort, y, p) in zip(axes, "ab", _temporal(paths, summary)):
        _patient_bars(ax, y, p, seed)
        fs.panel_title(ax, letter, fs.DISPLAY_NAMES[cohort], len(y), pad=30)
    fs.save(fig, paths.figures, "figure2_temporal_predictions")
    plt.close(fig)


# ------------------------------------------------------------------ Figure 3

THRESHOLDS = np.round(np.arange(0.05, 0.8001, 0.01), 2)


def model_best_range(y_true, y_prob, thresholds=THRESHOLDS):
    """
    The thresholds at which tapering by the model has a higher net benefit
    than both tapering everyone and tapering no one: (first, last, mask).
    """
    nb, nb_all = net_benefit(y_true, y_prob, thresholds)
    best = (nb > nb_all) & (nb > 0)
    if not best.any():
        return None, None, best
    return thresholds[best][0], thresholds[best][-1], best


def _decision_panel(ax, y_true, y_prob, legend=True):
    t = THRESHOLDS
    nb, nb_all = net_benefit(y_true, y_prob, t)
    lo, hi, best = model_best_range(y_true, y_prob, t)

    ax.plot(t, nb, color=MODEL_BLUE, lw=2.6, label="Taper according to the model", zorder=4)
    ax.plot(t, nb_all, color=TAPER_ALL, lw=2.6, label="Taper all patients", zorder=3)
    ax.axhline(0, color=TAPER_NONE, lw=2.6, label="Taper no one", zorder=2)
    ax.fill_between(t, np.maximum(nb_all, 0), nb, where=best, interpolate=True,
                    color=MODEL_BLUE, alpha=0.13, lw=0, zorder=1)
    if lo is not None:
        ax.text((lo + hi) / 2, nb[best].max() + 0.06,
                f"Model best at thresholds\n{lo:.2f}\u2013{hi:.2f}",
                color=MODEL_BLUE, ha="center", va="bottom", fontsize=fs.SIZE_LABEL)

    ax.set_xlim(0.05, 0.80)
    ax.set_ylim(-0.15, 0.70)
    ax.set_xticks(np.arange(0.1, 0.81, 0.1))
    ax.set_xlabel("Minimum probability of success\nto recommend withdrawal")
    ax.set_ylabel("Net benefit")
    if legend:
        ax.legend(loc="lower left", frameon=False, handlelength=2.2)
    return lo, hi


def figure3(paths, summary):
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 7.2), sharey=True,
                             gridspec_kw={"wspace": 0.06})
    for ax, letter, (cohort, y, p) in zip(axes, "ab", _temporal(paths, summary)):
        lo, hi = _decision_panel(ax, y, p, legend=(letter == "a"))
        fs.panel_title(ax, letter, fs.DISPLAY_NAMES[cohort], len(y))
        logger.info(f"Figure 3, {cohort}: model best at thresholds {lo} to {hi}")
    axes[1].set_ylabel("")
    fs.save(fig, paths.figures, "figure3_decision_curve")
    plt.close(fig)


# ------------------------------------------------------------------ Figure 4

FEATURE_LABELS = {
    "Classified as self-limited epilepsy": "Self-limited epilepsy syndrome",
    "Age of seizure onset": "Age at seizure onset",
    "Developmental delay": "Presence of developmental delay at diagnosis",
    "# of ASM before withdrawal": "No. of ASMs before withdrawal",
    "Significant Epilepsy Etiology": "Significant epilepsy etiology",
    "Epilepsy duration before withdrawal": "Epilepsy duration (onset to last seizure)",
    "Sz. free interval before withdrawal": "Seizure-free interval (last seizure to withdrawal)",
    "Abnormal MRI findings": "Abnormal MRI findings",
    "Epilepsy type": "Epilepsy type",
    "# of sz. before withdrawal": "No. of seizures before withdrawal",
    "IED presence at diagnosis": "Presence of IEDs at diagnosis",
    "History of febrile seizure": "History of febrile seizures",
    "History of status epilepticus at diagnosis": "History of status epilepticus",
    "Gender": "Sex",
    "Family history of epilepsy": "Family history of epilepsy",
    "IED presence before withdrawal": "Presence of IEDs before withdrawal",
}
# Blue to orange survives the common color-vision deficiencies; the color bar
# is labeled Low/High so the figure does not depend on hue at all.
SHAP_CMAP = LinearSegmentedColormap.from_list(
    "asm_shap", ["#2C6BAA", "#9FB4C7", "#E3E3E8", "#E0A277", "#C85A2A"])
# TreeExplainer reports boosted models on the log-odds scale and random forests
# on the probability scale; the permutation explainer uses probability.
SHAP_SCALE = {"gb": "impact on log-odds", "xgb": "impact on log-odds",
              "lgbm": "impact on log-odds"}


def _beeswarm(ax, shap_vals, feat_vals, names, family):
    """SHAP beeswarm: points binned along x and stacked by local density."""
    order = np.argsort(np.abs(shap_vals).mean(axis=0))
    span = np.abs(shap_vals).max() * 1.08 or 1.0
    row_height = 0.42
    for row, j in enumerate(order):
        x = shap_vals[:, j]
        v = feat_vals[:, j].astype(float)
        lo, hi = np.nanpercentile(v, [5, 95])
        if hi <= lo:
            lo, hi = np.nanmin(v), np.nanmax(v)
        c = np.zeros_like(v) + 0.5 if hi <= lo else np.clip((v - lo) / (hi - lo), 0, 1)
        nbins = 48
        edges = np.linspace(-span, span, nbins + 1)
        which = np.clip(np.digitize(x, edges) - 1, 0, nbins - 1)
        y = np.zeros_like(x, dtype=float)
        for b in range(nbins):
            idx = np.flatnonzero(which == b)
            if not len(idx):
                continue
            idx = idx[np.argsort(c[idx])]
            k = len(idx)
            y[idx] = (np.arange(k) - (k - 1) / 2.0) * min(row_height / k * 1.9, 0.055)
        ax.axhline(row, color=RULE, lw=0.6, zorder=0)
        ax.scatter(x, row + y, c=c, cmap=SHAP_CMAP, vmin=0, vmax=1, s=22,
                   linewidths=0.25, edgecolors="white", zorder=3)
    ax.axvline(0, color=AXIS, lw=1.0, zorder=2)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([FEATURE_LABELS.get(names[j], names[j]) for j in order])
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlim(-span, span)
    ax.set_xlabel(f"SHAP value ({SHAP_SCALE.get(family, 'impact on predicted probability')})")
    ax.tick_params(axis="y", labelsize=fs.SIZE_LABEL, labelcolor=INK, length=0)
    ax.grid(False)
    ax.spines["left"].set_visible(False)


def figure4(development, paths, summary, seed):
    panels = []
    for cohort in COHORTS:
        df = development[cohort]
        sv, xv, names = compute_shap(joblib.load(paths.selected_model(cohort)),
                                     df.drop(columns=[TARGET]), seed)
        (pd.DataFrame({"variable": names, "mean_abs_shap": np.abs(sv).mean(axis=0),
                       "mean_shap": sv.mean(axis=0)})
         .sort_values("mean_abs_shap", ascending=False)
         .to_csv(paths.shap_importance(cohort), index=False))
        panels.append((cohort, sv, xv, names, len(df), selected_family(summary, cohort)))

    n_rows = max(p[1].shape[1] for p in panels)
    fig, axes = plt.subplots(2, 1, figsize=(12.0, 0.46 * n_rows * 2 + 3.2),
                             gridspec_kw={"hspace": 0.32})
    for ax, letter, (cohort, sv, xv, names, n, family) in zip(axes, "ab", panels):
        _beeswarm(ax, sv, xv, names, family)
        fs.panel_title(ax, letter, fs.DISPLAY_NAMES[cohort], n)
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=SHAP_CMAP), ax=axes,
                      fraction=0.02, pad=0.015, aspect=30)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["Low", "High"])
    cb.set_label("Value of the variable", size=fs.SIZE_LABEL)
    cb.outline.set_visible(False)
    fs.save(fig, paths.figures, "figure4_shap")
    plt.close(fig)


def build(development, paths, seed=42):
    fs.apply()
    summary = pd.read_csv(paths.model_summary)
    figure2(paths, summary, seed)
    figure3(paths, summary)
    figure4(development, paths, summary, seed)
    logger.info(f"Figures written to {paths.figures}")
