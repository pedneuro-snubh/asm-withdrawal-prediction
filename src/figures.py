"""
Stage 3b: figures. Nothing here refits a model: SHAP values are recomputed from
the saved selected models, and every curve is drawn from stored predictions.

  figure2_shap               SHAP summary of the selected model, (a) and (b) by cohort
                             (mean absolute SHAP values in development/shap_importance_*.csv)
  figureS1_discrimination    ROC and precision-recall, every family, out-of-fold
  figureS2_calibration       development out-of-fold vs temporal
  figureS3_decision_curve    net benefit vs tapering everyone and tapering no one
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
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from src import figure_style as fs
from src.data import COHORTS, DISPLAY, TARGET
from src.explain import compute_shap
from src.figure_style import ACCENT, INK, MUTED, PRIMARY, RULE
from src.metrics import calibration_bins, calibration_intercept_slope, net_benefit
from src.models import FAMILIES
from src.tables import selected_family

logger = logging.getLogger(__name__)

FEATURE_LABELS = {
    "Classified as self-limited epilepsy": "Self-limited epilepsy syndrome",
    "Age of seizure onset": "Age at seizure onset",
    "Developmental delay": "Developmental delay",
    "# of ASM before withdrawal": "No. of ASMs before withdrawal",
    "Significant Epilepsy Etiology": "Significant epilepsy etiology",
    "Epilepsy duration before withdrawal": "Epilepsy duration before withdrawal",
    "Sz. free interval before withdrawal": "Seizure-free interval before withdrawal",
    "Abnormal MRI findings": "Abnormal MRI findings",
    "Epilepsy type": "Epilepsy type",
    "# of sz. before withdrawal": "No. of seizures before withdrawal",
    "IED presence at diagnosis": "IED at diagnosis",
    "History of febrile seizure": "History of febrile seizures",
    "History of status epilepticus at diagnosis": "History of status epilepticus",
    "Gender": "Sex",
    "Family history of epilepsy": "Family history of epilepsy",
    "IED presence before withdrawal": "IED before withdrawal",
}
# Blue to orange survives the common color-vision deficiencies; the color bar
# is labeled Low/High so the figure does not depend on hue at all.
SHAP_CMAP = LinearSegmentedColormap.from_list(
    "asm_shap", ["#2C6BAA", "#9FB4C7", "#E3E3E8", "#E0A277", "#C85A2A"])
# TreeExplainer reports boosted models on the log-odds scale and random forests
# on the probability scale; the permutation explainer uses probability.
SHAP_SCALE = {"gb": "impact on log-odds", "xgb": "impact on log-odds",
              "lgbm": "impact on log-odds"}


def _num(x, places=2):
    return f"{x:.{places}f}".replace("-", "−")


def _title(cohort, family):
    return f"{DISPLAY[cohort]} — {fs.FAMILY_LABELS[family].lower()}"


# ------------------------------------------------------------------ Figure 2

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
        ax.scatter(x, row + y, c=c, cmap=SHAP_CMAP, vmin=0, vmax=1, s=16,
                   linewidths=0.25, edgecolors="white", zorder=3)
    ax.axvline(0, color=INK, lw=1.0, zorder=2)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([FEATURE_LABELS.get(names[j], names[j]) for j in order])
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlim(-span, span)
    ax.set_xlabel(f"SHAP value ({SHAP_SCALE.get(family, 'impact on predicted probability')})")
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def figure2(development, paths, summary, seed):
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
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 0.40 * n_rows + 2.0),
                             gridspec_kw={"wspace": 0.62})
    for ax, letter, (cohort, sv, xv, names, n, family) in zip(axes, "ab", panels):
        _beeswarm(ax, sv, xv, names, family)
        ax.set_title(_title(cohort, family), pad=22)
        ax.text(0.0, 1.015, f"n = {n}", transform=ax.transAxes, ha="left", va="bottom",
                fontsize=fs.SIZE_SMALL, color=MUTED)
        fs.panel_tag(ax, letter, dx=-0.62, dy=1.18)
    cbar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=SHAP_CMAP), ax=axes,
                        fraction=0.016, pad=0.015, aspect=28)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Value of the variable", size=fs.SIZE_LABEL, weight="bold")
    cbar.outline.set_visible(False)
    fs.save(fig, paths.figures, "figure2_shap")
    plt.close(fig)


# -------------------------------------------------------- Figure S1: curves

def _curve_panel(ax, oof, kind, selected):
    y = oof["y_true"].to_numpy()
    for fam in FAMILIES:
        p = oof[f"{fam}_prob"].to_numpy()
        is_sel = fam == selected
        if kind == "roc":
            xs, ys, _ = roc_curve(y, p)
        else:
            ys, xs, _ = precision_recall_curve(y, p)
        ax.plot(xs, ys, color=fs.FAMILY_COLORS[fam], ls=fs.FAMILY_STYLES[fam],
                lw=2.4 if is_sel else 1.3, alpha=1.0 if is_sel else 0.78,
                zorder=5 if is_sel else 3,
                label=f"{fs.FAMILY_LABELS[fam]} {auc(xs, ys):.3f}"
                      + ("  (selected)" if is_sel else ""))
    if kind == "roc":
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.set_xlabel("1 − specificity")
        ax.set_ylabel("Sensitivity")
        title = "AUROC"
    else:
        ax.axhline(y.mean(), color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        title = "AUPRC"
    ax.legend(loc="lower right", title=title, title_fontsize=fs.SIZE_SMALL, alignment="left")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_aspect("equal")
    ax.grid(True, axis="both")


def figure_s1(paths, summary):
    oofs = {c: pd.read_csv(paths.oof(c), index_col=0) for c in COHORTS}
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 11.0),
                             gridspec_kw={"hspace": 0.34, "wspace": 0.26})
    letters = iter("abcd")
    for row, kind in enumerate(["roc", "pr"]):
        for col, cohort in enumerate(COHORTS):
            ax = axes[row][col]
            _curve_panel(ax, oofs[cohort], kind, selected_family(summary, cohort))
            heading = "ROC" if kind == "roc" else "Precision-recall"
            ax.set_title(f"{heading} — {DISPLAY[cohort].lower()}")
            fs.panel_tag(ax, next(letters), dx=-0.17, dy=1.13)
    fs.save(fig, paths.figures, "figureS1_discrimination")
    plt.close(fig)


# ---------------------------------------------------- Figure S2: calibration

def _calibration_panel(ax, family, oof, tmp):
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1.1, ls=(0, (4, 3)), zorder=1,
            label="Perfect calibration")
    for label, df, color, marker, ls in [
        ("Development, out-of-fold", oof, PRIMARY, "o", "-"),
        ("Temporal validation", tmp, ACCENT, "s", "--"),
    ]:
        yt, yp = df["y_true"].to_numpy(), df[f"{family}_prob"].to_numpy()
        icpt, slope = calibration_intercept_slope(yt, yp)
        xs, ys, lo, hi = calibration_bins(yt, yp)
        ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], color=color, marker=marker, ls=ls,
                    lw=1.9, ms=7, capsize=3.5, capthick=1.2, zorder=4,
                    label=f"{label} (n = {len(yt)})\n"
                          f"intercept {_num(icpt)}, slope {_num(slope)}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True, axis="both")
    ax.set_xlabel("Predicted probability of successful withdrawal")
    ax.set_ylabel("Observed proportion")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), labelspacing=0.85,
              frameon=False)


# ------------------------------------------------- Figure S3: decision curve

def _decision_panel(ax, family, oof, tmp):
    thresholds = np.linspace(0.05, 0.80, 76)
    # One "taper all" line per sample: it depends on that sample's prevalence.
    for label, df, color, ls in [("development", oof, PRIMARY, "-"),
                                 ("temporal", tmp, ACCENT, "--")]:
        nb, nb_all = net_benefit(df["y_true"], df[f"{family}_prob"], thresholds)
        ax.plot(thresholds, nb, color=color, ls=ls, lw=2.3, label=f"Model — {label}")
        ax.plot(thresholds, nb_all, color=color, ls=(0, (1, 2)), lw=1.3, alpha=0.85,
                label=f"Taper all — {label}")
    ax.axhline(0, color=INK, lw=1.1, label="Taper none")
    ax.set_xlim(0.05, 0.80)
    ax.set_ylim(-0.08, 0.45)
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_box_aspect(1)
    h, l = ax.get_legend_handles_labels()
    order = sorted(range(len(l)), key=lambda i: (
        "temporal" in l[i], "none" in l[i].lower(), "Taper" in l[i]))
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper center",
              bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)


def _paired_figure(paths, summary, panel, stem, wspace, dx, dy):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 7.6), gridspec_kw={"wspace": wspace})
    for ax, letter, cohort in zip(axes, "ab", COHORTS):
        family = selected_family(summary, cohort)
        panel(ax, family, pd.read_csv(paths.oof(cohort), index_col=0),
              pd.read_csv(paths.predictions(cohort), index_col=0))
        ax.set_title(_title(cohort, family))
        fs.panel_tag(ax, letter, dx=dx, dy=dy)
    fs.save(fig, paths.figures, stem)
    plt.close(fig)


def build(development, paths, seed=42):
    fs.apply()
    summary = pd.read_csv(paths.model_summary)
    figure2(development, paths, summary, seed)
    figure_s1(paths, summary)
    _paired_figure(paths, summary, _calibration_panel, "figureS2_calibration", 0.28, -0.17, 1.11)
    _paired_figure(paths, summary, _decision_panel, "figureS3_decision_curve", 0.24, -0.13, 1.13)
    logger.info(f"Figures written to {paths.figures}")
