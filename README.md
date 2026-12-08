# Banking
# Predicting Term-Deposit Subscriptions: Comparing KNN, Logistic Regression, Decision Tree and SVM

**Notebook:** [bank_marketing_classifier_comparison.ipynb](bank_marketing_classifier_comparison.ipynb)

## Business problem

A Portuguese bank ran 17 telephone marketing campaigns (May 2008 to November 2010) to sell term deposits. Only about **11%** of client contacts ended in a subscription. This project uses the historical campaign results to predict which clients are likely to subscribe, so the bank can call likely subscribers first and waste fewer calls. Four classifiers (K-Nearest Neighbors, Logistic Regression, Decision Tree and Support Vector Machine) are compared using only the bank-client information (age, job, marital status, education, credit default, housing loan, personal loan).

`duration` (call length) is deliberately excluded: it is only known after the call ends, so it would leak the answer.

## Data

[UCI Bank Marketing dataset](https://archive.ics.uci.edu/ml/datasets/bank+marketing) (`bank-additional-full.csv`, 41,188 rows, 21 columns). Background: Moro, Cortez & Rita (2014), *A data-driven approach to predict the success of bank telephone marketing*.

Cleaning: no missing values; `'unknown'` (a placeholder in six columns) kept as its own category; 12 duplicate rows removed (41,176 rows remain); `month` and `day_of_week` made ordered categoricals; target mapped to 0/1.

## Method

- Exploratory analysis with seaborn plots, chi-square tests (with Cramér's V) and a Mann-Whitney test
- One-hot encoding of categorical features and standardization of `age`; stratified 70/30 train/test split
- Baseline ("always no") and default-settings comparison of all four models, including fit times
- `GridSearchCV` with 5-fold cross-validation, tuned on **ROC AUC** (accuracy is misleading when 89% of clients say "no")
- Coefficient and feature-importance interpretation

## Key findings

| Model (tuned) | Test ROC AUC | Recall (yes) | Precision (yes) | Hit rate, top 20% of clients | Tuning time |
|---|---|---|---|---|---|
| Logistic Regression | 0.653 | 0.643 | 0.158 | 20.4% | 2 s |
| Decision Tree | 0.655 | 0.024 | 0.453 | 21.0% | 5 s |
| KNN | 0.637 | 0.019 | 0.510 | 19.3% | 73 s |
| SVM | 0.657 | 0.622 | 0.166 | 20.0% | 78 s |

Baseline: accuracy 0.887, ROC AUC 0.500, finds no subscribers. Overall subscription rate: 11.3%.

- **Client information helps, but only modestly.** The top three models are effectively tied; Logistic Regression is recommended because it is the fastest and the easiest to explain.
- **Ranking clients with the model gives roughly 1.8 times the hit rate** of calling at random (about 20% vs 11.3% when contacting the top-ranked 20%).
- **Most likely to subscribe:** clients aged 60+ (about 45%), students (about 31%), retired clients (about 25%) and ages 17-25 (about 21%). **Least likely:** blue-collar workers, services workers, entrepreneurs and clients with unknown credit-default status.
- **Recommendations:** prioritize call lists with the model; add pre-call information (previous-campaign outcome, contact type, timing, economic indicators); model age non-linearly; validate with a time-based split. Full details are in the *Findings, Recommendations and Next Steps* section of the notebook.

## Repository structure

```
bank-marketing-classifiers/
├── README.md
├── requirements.txt
├── bank_marketing_classifier_comparison.ipynb
├── data/
│   └── bank-additional-full.csv      # download from UCI (not included)
└── docs/
    └── CRISP-DM-BANK.pdf             # accompanying paper (not included)
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook bank_marketing_classifier_comparison.ipynb
```

Place `bank-additional-full.csv` (semicolon-separated) in `data/` first. The notebook runs top to bottom; the SVM search is the slowest step (about 1-2 minutes on a laptop).
