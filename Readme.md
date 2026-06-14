# Loan Default Prediction & Portfolio Risk Monitoring

End-to-end credit risk pipeline — from synthetic data generation to ML model to Power BI risk dashboard — built around Indian NBFC lending context.

---

## Problem Statement

An NBFC wants to predict loan default probability at the application stage and monitor portfolio risk in real time. The goal: catch as many potential defaulters as possible before disbursement, while keeping false alarms manageable for the underwriting team.

---

## Key Findings

- Fair credit + Medium EMI applicants carry **70% default probability** — nearly identical to Poor credit + Medium EMI (74%) — yet treated as low risk by standard underwriting logic. Blind spot identified.
- Recommended EMI cap rule of **40-45%** for Fair credit segment → projected **15-20% default reduction**
- Feature engineering alone improved recall from **10% to 73%** (+630%) on Logistic Regression — raw features were hiding the real risk signal
- Final model (Random Forest): **Recall 81%, ROC-AUC 0.83** — catches 4 out of 5 potential defaults

---

## Dashboard Preview

![Dashboard](Dashboard/dashboard_preview.png)

**KPIs:** Rs.38Bn total exposure | 41% weighted default probability | Rs.6.19Bn expected loss | 21% high-risk applicants

---

## Project Structure

```
loan-default-prediction/
├── data/
│   └── README.md            ← Data generation instructions
├── notebooks/
│   ├── 01_data_generation.ipynb    ← Synthetic data using Indian FOIR/CIBIL norms
│   └── 02_ml_model.ipynb           ← Feature engineering, model selection, evaluation
├── dashboard/
│   ├── loan_dashboard.pbix         ← Power BI file
│   └── dashboard_preview.png
├── model/
│   └── final_model.pkl             ← Trained Random Forest model
├── README.md
└── requirements.txt
```

---

## Approach

**1. Data Generation**
- 100K synthetic applicants generated using Indian banking norms
- Default probability rules based on FOIR (Fixed Obligation to Income Ratio) and CIBIL score thresholds
- Realistic feature distributions: income, EMI burden, loan amount, employment years

**2. Feature Engineering**
- EMI-to-Income Ratio and Loan-to-Income Ratio — core FOIR-based risk signals
- Credit Score buckets: Poor (<600), Fair (600-700), Good (700+)
- Age group segmentation: Young / Mid / Senior
- Risk Interaction feature: Credit Score × Loan-to-Income Ratio

**3. Model Selection**

| Model | Recall | Precision | ROC-AUC |
|-------|--------|-----------|---------|
| Logistic Regression (baseline) | 10% | 56% | 0.749 |
| Logistic Regression + FE | 73% | 36% | 0.776 |
| SMOTE + Random Forest | Rejected — higher false negatives | | |
| Voting Classifier (LR + RF) | No meaningful gain over RF alone | | |
| **Random Forest (final)** | **81%** | **49%** | **0.83** |

Random Forest with `class_weight='balanced'` selected — best recall without unnecessary complexity.

**4. Business Logic**
In credit risk, a missed default (false negative) costs far more than an unnecessary manual review (false positive). Recall was optimized as the primary metric, not accuracy.

---

## Tech Stack

- **Python:** Pandas, NumPy, Scikit-learn, Imbalanced-learn, Joblib
- **Visualization:** Matplotlib, Seaborn
- **Dashboard:** Power BI
- **Model Export:** Joblib (.pkl)

---

## How to Run

```bash
pip install -r requirements.txt

# Step 1 — Generate data
jupyter notebook notebooks/01_data_generation.ipynb

# Step 2 — Run model pipeline
jupyter notebook notebooks/02_ml_model.ipynb
```

---

## Requirements

```
pandas
numpy
scikit-learn
imbalanced-learn
matplotlib
seaborn
joblib
jupyter
```