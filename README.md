# ASM withdrawal prediction

Code for *Machine Learning Prediction of Successful Antiseizure Medication
Withdrawal in Pediatric Epilepsy: Development and Temporal Validation Study*.

The models estimate the probability that antiseizure medication (ASM)
withdrawal succeeds, defined as at least 12 months of seizure freedom after
tapering. They are developed on one sample and validated on a later sample from
the same hospital (Seoul National University Bundang Hospital), in two cohorts:
all epilepsies, and self-limited epilepsy syndromes excluded.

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
   the temporal sample with no retuning, reselection or recalibration. A
   Platt-scaled copy of each selected model, fitted on development data only,
   is scored as a sensitivity analysis.
3. **Report** (`src/tables.py`, `src/figures.py`, `src/report.py`). Every table
   and figure is computed from stored predictions; nothing is refitted.

## Outputs

`results/<data>/` (git-ignored):

| File | Paper |
|---|---|
| `tables/table1_<cohort>.csv` | Table 1, Table S4 |
| `tables/table2_development.csv` | Table 2 |
| `tables/table3_transport.csv`, `tables/calibration.csv` | Table 3 |
| `tables/tableS1_temporal_families.csv` | Table S1 |
| `tables/tableS2_platt.csv` | Table S2 |
| `figures/figure2_shap` | Figure 2 |
| `figures/figureS1_discrimination` | Figure S1 |
| `figures/figureS2_calibration` | Figure S2 |
| `figures/figureS3_decision_curve` | Figure S3 |
| `results.md` | Summary of the selected models |

`models/` holds the fitted models; `development/` and `temporal/` hold the
cross-validation summary and per-patient predictions the tables are computed
from. On real data these are patient-level files and stay local.

## License

MIT. See [LICENSE](LICENSE).
