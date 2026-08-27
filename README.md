# Credit Risk Prediction using Logistic Regression

Predicts whether a loan applicant is a **good** or **bad** credit risk using the UCI Statlog (German Credit Data) dataset and a Logistic Regression classifier. Built as part of an academic internship project (TCS-affiliated, Vishwakarma University).

## Dataset

- **Source:** [UCI Machine Learning Repository – Statlog (German Credit Data)](https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data))
- **Size:** 1,000 applicant records, 20 features (7 numerical, 13 categorical)
- **Target:** Binary — good credit risk (1) vs. bad credit risk (0)
- **Class balance:** 700 good (70%) / 300 bad (30%)
- No missing values.

## Pipeline

1. Load data directly from the UCI repository URL
2. Rename columns for readability, encode target (`1`→good, `0`→bad)
3. One-hot encode all categorical features (`pd.get_dummies`, drop-first) → 20 → 48 features
4. Stratified 70:30 train-test split (`random_state=42`)
5. Feature scaling with `StandardScaler` (fit on training data only, to avoid leakage)
6. Train `LogisticRegression(max_iter=1000, random_state=42)`
7. Evaluate with accuracy, precision, recall, F1, AUC-ROC + confusion matrix / ROC curve / feature importance plots
8. Serialize model and scaler with `joblib` for reuse without retraining

## Results

| Metric | Score |
|---|---|
| Accuracy | 0.737 |
| Precision (good class) | 0.794 |
| Recall (good class) | 0.843 |
| F1-Score | 0.818 |
| AUC-ROC | 0.778 |

**Confusion matrix (test set, n=300):**

| Actual \ Predicted | Bad (0) | Good (1) |
|---|---|---|
| **Bad (0)**, n=90 | 44 | 46 |
| **Good (1)**, n=210 | 34 | 176 |

The model is noticeably better at identifying good-credit applicants than bad-credit ones (49% recall on the bad-credit class) — a known limitation flagged as a next step below, since misclassifying a bad risk as good is the costlier error in real lending.

**Top predictive features** (by absolute logistic regression coefficient): checking account status, loan purpose, credit history, credit amount, and savings account status.

## Project structure

```
├── Credit_score_Logistic_regression.ipynb   # full pipeline, runnable end-to-end
├── credit_score_model.pkl                   # saved trained model
├── credit_score_scaler.pkl                  # saved fitted scaler
├── confusion_matrix.png
├── roc_curve.png
├── feature_importance.png
└── README.md
```

## Running it yourself

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
jupyter notebook Credit_score_Logistic_regression.ipynb
```

No manual dataset download needed — the notebook pulls the data directly from the UCI repository.

## Next steps

- Address class imbalance / asymmetric misclassification cost with `class_weight='balanced'` or a custom threshold below 0.5, to improve bad-credit recall
- Replace the single train-test split with stratified k-fold cross-validation for a more stable performance estimate
- Benchmark against Random Forest / XGBoost for an accuracy-vs-interpretability comparison
- Add SHAP-based per-applicant explanations

## Acknowledgements

Dataset: Hofmann, H. (1994). *Statlog (German Credit Data)*, UCI Machine Learning Repository.
