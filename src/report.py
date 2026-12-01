"""Stage 3c: results.md, a one-page summary of the selected models."""
import pandas as pd

from src.data import COHORTS, DISPLAY

LABELS = {"brier": "Brier score", "ipa": "IPA", "auroc": "AUROC", "slope": "Calibration slope"}


def _ci(v, lo, hi):
    return f"{v:.3f} ({lo:.3f} to {hi:.3f})"


def build(paths, data_label):
    summary = pd.read_csv(paths.model_summary)
    transport = pd.read_csv(paths.table("table3_transport"))
    calib = pd.read_csv(paths.table("calibration"))
    platt = pd.read_csv(paths.table("tableS2_platt"))

    out = [f"# Results ({data_label} data)", ""]
    for cohort in COHORTS:
        sel = summary[(summary.cohort == cohort) & summary.selected].iloc[0]
        tr = transport[transport.cohort == cohort].set_index("metric")
        cal = calib[calib.cohort == cohort].set_index("sample")
        out += [f"## {DISPLAY[cohort]}", "",
                f"Selected model: `{sel.model}` {sel.final_params}, "
                f"outer-fold Brier score {sel.cv_brier:.3f} (SD {sel.cv_brier_sd:.3f}).", "",
                "| Measure | Development (out-of-fold) | Temporal validation |",
                "|---|---|---|",
                f"| n | {int(tr.dev_rows.iloc[0])} | {int(tr.temporal_n.iloc[0])} |"]
        for m, label in LABELS.items():
            r = tr.loc[m]
            out.append(f"| {label} | {_ci(r.dev, r.dev_lo, r.dev_hi)} | "
                       f"{_ci(r.temporal, r.temporal_lo, r.temporal_hi)} |")
        for k, label in (("intercept", "Calibration intercept"),
                         ("mean_predicted", "Mean predicted probability"),
                         ("observed", "Observed success rate")):
            out.append(f"| {label} | {cal.iloc[0][k]:.3f} | {cal.iloc[1][k]:.3f} |")
        p = platt[(platt.cohort == cohort) & (platt.variant == "Platt-scaled")].iloc[0]
        out += ["", f"Platt-scaled, temporal: AUROC {_ci(p.auroc, p.auroc_lo, p.auroc_hi)}, "
                    f"IPA {_ci(p.ipa, p.ipa_lo, p.ipa_hi)}.", ""]
    out += ["95% CIs: percentile bootstrap, 2000 resamples of patients. "
            "Full tables in `tables/`, figures in `figures/`.", ""]
    with open(paths.report, "w") as f:
        f.write("\n".join(out))
