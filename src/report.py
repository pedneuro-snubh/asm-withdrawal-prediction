"""Stage 3c: results.md, a one-page summary: Table 2 and the selected models."""
import pandas as pd

from src.data import COHORTS, DISPLAY


def _markdown(df):
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for row in df.fillna("").itertuples(index=False):
        cells = list(row)
        if not any(cells[1:]):                       # a cohort heading
            cells = [f"**{cells[0]}**"] + [""] * (len(cells) - 1)
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    return lines


def build(paths, data_label):
    summary = pd.read_csv(paths.model_summary)
    out = [f"# Results ({data_label} data)", ""]
    for cohort in COHORTS:
        sel = summary[(summary.cohort == cohort) & summary.selected].iloc[0]
        out.append(f"- {DISPLAY[cohort]}: selected `{sel.model}` {sel.final_params}, "
                   f"outer-fold Brier score {sel.cv_brier:.3f} (SD {sel.cv_brier_sd:.3f}).")
    out += ["", "## Table 2", ""]
    out += _markdown(pd.read_csv(paths.table("table2_performance")))
    out += ["", "95% CIs: percentile bootstrap, 2000 resamples. Development sensitivity and "
                "specificity are means over the outer folds; every other development value uses "
                "the pooled out-of-fold predictions. Table 1 and the figures are in `tables/` "
                "and `figures/`.", ""]
    with open(paths.report, "w") as f:
        f.write("\n".join(out))
