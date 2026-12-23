# Data format

No patient data is included in this repository. `synthetic/` holds a generated
demo (`python scripts/make_synthetic_data.py`); it carries no information about
real patients.

To run on real data, place two CSVs at `data/real/development.csv` and
`data/real/temporal.csv` (git-ignored) and run `python run.py --data real`.
Both files use the same format: one row per taper attempt, no missing values.
Every column except `patient_id`, the outcome and the last one is a model
predictor.

| Column | Type | Coding |
|---|---|---|
| `patient_id` | text | Pseudonymous patient key. Rows sharing a key are kept in the same cross-validation fold. |
| `Withdrawal status` | 0/1 | Outcome. 1 = successful withdrawal (at least 12 months seizure-free after tapering); 0 = seizure recurrence. |
| `Gender` | 0/1 | 1 = male |
| `Age of seizure onset` | integer | Months |
| `IED presence at diagnosis` | 0/1 | Interictal epileptiform discharges on EEG at diagnosis |
| `Abnormal MRI findings` | 0/1 | 1 = abnormal |
| `Classified as self-limited epilepsy` | 0/1 | Self-limited epilepsy syndrome. Defines the second cohort, which excludes these patients. |
| `Significant Epilepsy Etiology` | 0/1 | 1 = structural, genetic, infectious or immune etiology |
| `Developmental delay` | 0/1 | |
| `Family history of epilepsy` | 0/1 | |
| `History of febrile seizure` | 0/1 | |
| `Epilepsy type` | text | `F` focal, `G` generalized, `FG` combined focal and generalized, `U` unknown |
| `History of status epilepticus at diagnosis` | 0/1 | Seizure lasting more than 15 minutes |
| `# of sz. before withdrawal` | 0/1 | 0 = 0–9 seizures, 1 = 10 or more |
| `Epilepsy duration before withdrawal` | integer | Months |
| `Sz. free interval before withdrawal` | integer | Months |
| `# of ASM before withdrawal` | integer | Number of antiseizure medications |
| `IED presence before withdrawal` | 0/1 | Interictal epileptiform discharges on EEG before withdrawal |
| `Abnormal EEG at start of withdrawal` | 0/1 | Any EEG abnormality (epileptiform discharges or background slowing) at the start of withdrawal. **Not a model predictor**: used only by the Dai 2025 comparator score (`src/comparators.py`). |

Column names, and the count columns staying numeric, matter: columns whose name
contains `#`, `duration`, `interval` or `age` are always scaled as numbers, and
other 0/1 columns pass through as binary.
