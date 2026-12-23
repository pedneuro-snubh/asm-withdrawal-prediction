# ASM withdrawal prediction

Code for *Machine Learning Prediction of Successful Antiseizure Medication
Withdrawal in Pediatric Epilepsy: Development and Temporal Validation Study*.

The models estimate the probability that antiseizure medication (ASM)
withdrawal succeeds, defined as at least 12 months of seizure freedom after
tapering. They are developed on one sample and validated on a later sample from
the same hospital (Seoul National University Bundang Hospital), in two cohorts:
all types of epilepsies, and self-limited epilepsy syndromes excluded.

This repository reproduces the main analysis of the paper: Tables 1 and 2 and
Figures 2 to 4. The supplementary analyses are described in the paper and its
appendix.

An online calculator implementing both final models:
https://pedneuro-snubh.github.io/asm-withdrawal-calculator/

No patient data is included. The pipeline runs on a synthetic demo out of the
box; see [data/README.md](data/README.md) for the input format.

## Run

```bash
pip install -r requirements.txt
python run.py                 # synthetic demo, results/synthetic/
python run.py --data real     # data/real/*.csv, results/real/
```

Python 3.12. The full run fits seven model families in nested cross-validation
and takes a few minutes on a laptop.

## Pipeline

1. **Development** (`src/development.py`). Seven model families (L2 and
   elastic-net logistic regression, support vector machine, random forest,
   gradient boosting, XGBoost, LightGBM) are compared by nested, repeated
   (5 folds × 3), stratified cross-validation grouped by patient. The inner loop
   tunes hyperparameters by Brier score; the family with the lowest mean
   outer-fold Brier score is selected and refitted on all development data.
2. **Temporal validation** (`src/temporal.py`). The locked models are applied to
   the temporal sample with no retuning, reselection or recalibration.
3. **Report** (`src/tables.py`, `src/figures.py`, `src/report.py`). Every table
   and figure is computed from stored predictions; nothing is refitted.

**Existing tools for comparison** (`src/comparator_scores.py`,
`src/comparators.py`). Two published tools are applied to the same patients,
without refitting, and their AUROCs are reported in Table 2:

- the Lamberink 2017 nomogram (Lancet Neurol 2017;16:523-31;
  `nomogram_points`, `recurrence_risk`);
- the Dai 2025 pediatric score without post-tapering EEG (eClinicalMedicine
  2025;82:103154, Table S5; `dai_score`).

Table 2 also reports the diagnosis of a self-limited epilepsy syndrome as the
only predictor. Higher scores mean higher recurrence risk, so the AUROC for
successful withdrawal ranks patients by the negated score. The comments in
`src/comparator_scores.py` map each item to the study variables.

## Outputs

`results/<data>/` (git-ignored):

| File | Paper |
|---|---|
| `tables/table1_baseline.csv` | Table 1: baseline characteristics |
| `tables/table2_performance.csv` | Table 2: selected models, development and temporal validation, with the comparators |
| `tables/table2_values.csv` | The numbers behind Table 2, unrounded |
| `figures/figure2_temporal_predictions` | Figure 2: each temporal patient's predicted probability |
| `figures/figure3_decision_curve` | Figure 3: decision curves in the temporal sample |
| `figures/figure4_shap` | Figure 4: SHAP summary of the selected models |
| `results.md` | The selected models and Table 2 on one page |

Tables 1 and 2 are laid out cell for cell as in the paper. Figures are written
as PNG (600 dpi) and PDF.

`models/` holds the fitted models; `development/` and `temporal/` hold the
cross-validation summary and per-patient predictions the tables are computed
from. On real data these are patient-level files and stay local.

## License

MIT. See [LICENSE](LICENSE).
