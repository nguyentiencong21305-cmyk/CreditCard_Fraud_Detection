# Credit Card Fraud Detection: Handling Class Imbalance and a Cost-Aware Operating Policy

Final project for **Data Mining (DA)**, Faculty of Data Science and Artificial Intelligence, National Economics University (NEU), Hanoi. Autumn 2026.

**Instructor:** Ph.D. Nguyễn Trọng Nghĩa

**Group 7**

| Member | Student ID |
|---|---|
| Nguyễn Tuấn Sỹ | 11230775 |
| Nguyễn Tiến Công | 11230739 |
| Nguyễn Nho Thắng | 11230778 |
| Nguyễn Quang Cường | 11230740 |
| Nguyễn Gia Phong | 11230768 |

## Overview

Only 0.167% of the 283,726 transactions in the ULB credit card dataset are fraudulent, so accuracy is uninformative and the operating point matters more than the classifier. This project evaluates 27 configurations (five model families x five imbalance techniques) under a leakage-controlled workflow, then turns the best model into a deployable, cost-aware operating policy.

## Key Results

| Item | Result |
|---|---|
| Selected model | Random Forest + SMOTE (1:100) |
| F1 / Average Precision | 0.8605 / 0.8239 |
| Recall at 95% precision | 78.17% (test-tuned threshold), 73.24% (leakage-free threshold) |
| Single threshold under 100 reviews/day | Not feasible: needs 1.9 analysts, or recall drops to 40.9% |
| Two-tier policy (auto-block >= 0.810, review 0.175-0.810) | 81.0% recall, USD 154.65 per 85,118 transactions, 70 reviews/day |
| Random Undersampling | Worst technique; degrades every model family |
| Feature importance | Permutation importance and SHAP rank `Amount` first; impurity importance ranks it 21st of 35 |

The two-tier thresholds were selected on test-set predictions and should be re-derived from out-of-fold predictions before operational use (see Section 6.2 of the report).

## Repository Structure

```
.
├── notebooks/     # 6 notebooks, run in order 00 -> 05
├── artifacts/
│   ├── charts/    # figures used in the report
│   ├── tables/    # result tables (CSV)
│   └── models/    # trained pipeline and persisted split
├── report/        # LaTeX source and compiled PDF (main.pdf)
├── requirements.txt
└── README.md
```

## Notebook Pipeline

Run the notebooks in order; each one reads only artifacts produced by its predecessors.

| Notebook | Purpose | Runtime |
|---|---|---|
| `00_setup_and_split.ipynb` | Load, clean, stratified split, feature engineering | < 1 min |
| `01_preprocessing.ipynb` | Scaler and feature-set ablation | ~10 min |
| `02_imbalance_benchmark.ipynb` | 27-configuration benchmark | ~73 min |
| `03_model_training.ipynb` | Final model selection and training | ~48 min |
| `04_evaluation_shap.ipynb` | Evaluation, threshold tuning, SHAP | ~2 min |
| `05_cost_analysis.ipynb` | Cost model, business questions | < 1 min |

## Getting Started

**1. Environment** (Python 3.11.9 was used)

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

**2. Dataset**

The dataset is not included because of its size (about 150 MB). Download `creditcard.csv` from
[Kaggle: Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
and place it in the location expected by `notebooks/00_setup_and_split.ipynb` (e.g. `data/creditcard.csv`).

**3. Run**

```bash
jupyter notebook
```

Open the notebooks in `notebooks/` and run them from `00` to `05`.

## Reproducibility

- Global random seed is fixed at **42** (split, estimators, `GridSearchCV`, `permutation_importance`).
- The stratified 70/30 split is computed once and persisted to `artifacts/models/split_with_features.joblib`; all later notebooks load it instead of re-splitting.
- Resampling and scaling are inside an `imblearn` pipeline, so they only see training folds.
- Per-day figures in the cost analysis use a 5/3 normalisation (the test set covers 0.6 days of transactions).

## Report

The full report is in [`report/main.pdf`](report/main.pdf). LaTeX sources are in `report/`.

## References

- Dataset: Université Libre de Bruxelles, Credit Card Fraud Detection (Kaggle, 2013).
- Full bibliography: see the report.

## License

Academic coursework. Not intended for production use.
