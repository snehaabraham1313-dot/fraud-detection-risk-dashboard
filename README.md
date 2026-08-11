# Credit Card Fraud Detection & Risk Dashboard

**End-to-end fintech risk analytics project** — Python ETL, machine learning classification
under severe class imbalance, and an interactive Power BI dashboard for model performance and
risk monitoring.

## Business Question

Fraud detection in payments is fundamentally a needle-in-a-haystack problem: fraud is rare, but
missing it is costly, and flagging too many legitimate transactions erodes customer trust. This
project asks: **can a model reliably catch fraudulent transactions without overwhelming the
business with false alarms — and what's the right way to balance that trade-off?**

## Data

Kaggle Credit Card Fraud Detection dataset (ULB Machine Learning Group) — 284,807 transactions
from European cardholders over two days in September 2013. Only 492 (0.17%) are fraudulent.
Features are PCA-anonymized (V1–V28) for privacy, alongside raw Time and Amount.

## Approach

1. **Python (pandas, scikit-learn)** — cleaned the data (removed 1,081 duplicate rows),
   standardized Time and Amount to match the scale of the PCA features, and explored the class
   imbalance explicitly before modeling — establishing why accuracy is the wrong metric here.
   [`notebooks/cleaning_EDA.ipynb`](notebooks/cleaning_EDA.ipynb)
2. **Machine Learning** — split into train/test before any resampling (to avoid data leakage),
   applied SMOTE to the training set only, and trained and compared Logistic Regression against
   Random Forest using precision, recall, F1, and ROC-AUC.
   [`notebooks/model.ipynb`](notebooks/model.ipynb)
3. **Power BI** — built a 3-page dashboard: model performance (confusion matrix, precision/
   recall), risk patterns (feature-based clustering of fraud vs. normal transactions), and a
   threshold trade-off page illustrating the precision-recall balance a fraud team would tune.

## Key Findings

- **Severe class imbalance**: fraud is 0.17% of all transactions. A model that always predicts
  "not fraud" would be 99.83% "accurate" while catching zero fraud — which is why this project
  evaluates precision, recall, and ROC-AUC instead of accuracy.
- **Random Forest outperformed Logistic Regression** on the trade-off that matters most:
  Random Forest achieved 93% precision and 75% recall at a 0.5 classification threshold, meaning
  it catches roughly 3 in 4 fraud cases while very rarely flagging legitimate transactions
  incorrectly.
- **Logistic Regression caught slightly more fraud but at a much higher false-positive cost** —
  it flagged noticeably more legitimate transactions as fraudulent, which in a real system means
  more declined cards and more customer friction for each fraud case caught.
- **The most predictive features (V14, V17, V10, and others)** are PCA-anonymized, so their
  real-world meaning can't be interpreted — only their statistical predictive power is known.
  This is stated plainly rather than invented.

## Recommendation

Deploy the Random Forest model, but treat the classification threshold as a business decision,
not a fixed technical default — a fraud team would tune it based on the actual cost of a missed
fraud case versus the cost of a false decline (customer friction, support load). The dashboard's
threshold calculator page illustrates this trade-off conceptually.

## A Note on the Threshold Calculator

The dashboard includes a Decision Threshold slider intended to demonstrate the precision-recall
trade-off interactively. In practice, live recalculation of row-level classification based on a
What-If parameter hit a genuine Power BI/DAX limitation — reclassifying each transaction based on
a dynamically-selected threshold isn't reliably supported without a different data modeling
approach (e.g., pre-computing metrics at each threshold step in Python and loading that as a
separate table). The current version reflects a fixed 0.5 threshold, with the slider serving as
a conceptual illustration rather than a live-updating control. This is documented transparently
rather than worked around cosmetically.

## Repo Structure

```
fraud-detection-project/
├── data/
│   ├── creditcard.csv                  # raw data (not uploaded — 98MB, see note below)
│   └── creditcard_cleaned.csv          # cleaned, scaled
├── notebooks/
│   ├── cleaning_EDA.ipynb              # Python cleaning + EDA
│   └── model.ipynb                     # ML model training + evaluation
├── outputs/
│   ├── fraud_eda_overview.png
│   ├── confusion_matrices.png
│   ├── roc_curve.png
│   ├── threshold_tradeoff.png
│   ├── feature_importance.png
│   └── power_bi_build_guide.md
├── fraud-detection-dashboard.pbix
└── README.md
```

**Note on data**: the raw and cleaned CSVs are not included in this repo due to file size
(~150MB combined) and GitHub's file size limits. The dataset is publicly available on Kaggle
("Credit Card Fraud Detection" by the ULB Machine Learning Group) — download instructions are
in `notebooks/cleaning_EDA.ipynb`.

## Tools Used

Python (pandas, scikit-learn, imbalanced-learn, matplotlib, seaborn) · Power BI (DAX, What-If Parameters) · GitHub
