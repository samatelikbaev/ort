# Predicting ORT Examination Scores from Sequential Mock Examinations

Analysis code for the paper *Predicting ORT Examination Scores from Sequential
Mock Examinations: An Ensemble Regression Study on Kyrgyz Secondary School
Data*.

Every table and figure in the paper is produced by the scripts below.

## Data availability

**The student-level data are not included in this repository.** The labelled
set consists of individual examination records for 374 secondary school
students, and the records concern minors. De-identification alone would not be
sufficient: with localities holding as few as five students, the combination of
locality, instruction language, gender, and score trajectory carries a residual
re-identification risk.

Researchers wishing to replicate the analysis on these data should approach the
Centre for Educational Assessment and Teaching Methods of Kyrgyzstan, which
administers the examinations and holds the records.

The pipeline is not tied to this particular dataset. `ort_features.py` defines
the entire input contract, so the code runs unmodified on any file with the
same structure:

| File | Sheet | Required columns |
|---|---|---|
| `supervised_dataset.xlsx` | `supervised` | `mock{16,17,19,20,21}_{math,analogy,reading,grammar}`, `region`, `language`, `gender`, `ort` |
| `unsup_data_ready.xlsx` | `combined` | same mock columns for mocks 15–22, plus `predicted_ort` |

`region` must be recorded at oblast (administrative region) level. Using a finer
unit such as city changes the one-hot encoding and will not reproduce the
published numbers — this is discussed in Section 5.7 of the paper.

## Setup

```
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Python 3.13.2. Versions are pinned because the reported figures are stable to
the third decimal only within a fixed environment.

## Run order

Scripts share artefacts through `models/` and `outputs/`, so order matters.

```
python train_model.py                  # 1. required first
python ablation_analysis.py            # 2. independent of step 1
python chapter4_analysis.py            # 3. independent of step 1
python pseudo_label_contamination.py   # 4. independent of step 1
python shap_analysis.py                # 5. loads models/ort_model.joblib
python fairness_analysis.py            # 6. loads models/ort_model.joblib
python make_figures.py                 # 7. needs steps 1 and 6
```

`train_model.py` must run first: steps 4–6 load the fitted model it writes to
`models/ort_model.joblib`, and step 6 also reads
`outputs/fairness/fairness_results.csv` produced by step 5.

## What each script produces

| Script | Paper output |
|---|---|
| `ort_features.py` | feature-engineering module, imported by all others (Section 3.2) |
| `train_model.py` | Tables 1 and 3, cross-validation, bootstrap intervals, tuning (Section 4.5) |
| `ablation_analysis.py` | Table 2, Figure 1 |
| `shap_analysis.py` | Table 4, Figure 2 |
| `fairness_analysis.py` | Table 5, Figure 3 |
| `chapter4_analysis.py` | OLS results, Section 5.6 |
| `pseudo_label_contamination.py` | label-origin decomposition, Section 5.4 |
| `make_figures.py` | Figures 1–3 as they appear in the paper |
| `gui_app.py` | Tkinter interface: per-student prediction with a 95% bootstrap interval |

## Two details that matter for exact reproduction

1. **`train_model.py` calls `prepare_supervised()`, not `prepare_combined()`.**
   This restricts every reported figure to the 374 students with real ORT
   scores. The 160 pseudo-labelled records are read separately and only inside
   the augmentation experiment of Section 5.4.

   `pseudo_label_contamination.py` is the exception, and deliberately so: it
   pools both cohorts *before* the split in order to measure what that costs.
   Doing so puts 29 model-generated targets into the 107-instance test set and
   inflates the headline result from 9.51 to 8.16 MAE points — a 14% apparent
   improvement that is an artefact of the labels, not of the model. Its output
   belongs to Section 5.4 only and to none of the tables.

2. **`region` is read at oblast level**, giving seven indicator categories.
   Subgroup results in Table 5 are reproduced at that level of aggregation.

`random_state=42` throughout.
