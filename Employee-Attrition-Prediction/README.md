# Employee Attrition Prediction — HR Analytics Capstone

Predicting why experienced employees leave a company, and building a machine learning model to flag at-risk employees before they resign.

## Problem Statement

When an employee quits, the organization loses accumulated experience, skill, and knowledge, and incurs the time and cost of hiring and onboarding a replacement. The HR department of a multinational company wants to understand the drivers of premature attrition among experienced employees and build a predictive model to identify at-risk employees early.

This project answers:
1. Can the dataset be used as-is, or does it need cleaning?
2. What's the relationship between satisfaction level and working hours for employees who left?
3. How do satisfaction level, department, promotion history, and salary affect attrition?
4. Can we build a machine learning model that accurately predicts whether an employee will leave?

## Dataset

`data/HR_comma_sep.csv` — 14,999 employee records, 10 columns:

| Column | Description |
|---|---|
| `satisfaction_level` | Employee satisfaction score (0–1) |
| `last_evaluation` | Score from the last performance evaluation (0–1) |
| `number_project` | Number of projects assigned |
| `average_montly_hours` | Average monthly working hours |
| `time_spend_company` | Years spent at the company |
| `Work_accident` | Whether the employee had a workplace accident (0/1) |
| `left` | **Target** — whether the employee left the company (0/1) |
| `promotion_last_5years` | Whether promoted in the last 5 years (0/1) |
| `Department` | Department the employee works in |
| `salary` | Salary level (low / medium / high) |

## Approach

1. **Data cleaning** — checked for missing values and duplicates. Found ~3,000 exact duplicate rows (~20% of the data), which were removed before analysis.
2. **Exploratory Data Analysis** — visualized the relationship between satisfaction and hours for departed employees, and attrition rates broken down by department, salary band, and promotion history.
3. **Feature engineering** — ordinal-encoded salary, one-hot encoded department, scaled numeric features for the linear model.
4. **Modeling** — trained and compared three classifiers:
   - Logistic Regression (linear baseline)
   - Decision Tree
   - Random Forest
   
   Evaluated with accuracy, precision, recall, F1-score, and ROC-AUC (chosen because the target is moderately imbalanced, ~17% attrition).
5. **Interpretation** — feature importance from the Random Forest to identify the strongest drivers of attrition.

## Key Findings

- The raw dataset could **not** be used as-is due to a large number of duplicate rows.
- Employees who left split into two main groups: **burned-out** employees (low satisfaction + very high hours) and **disengaged** employees (moderate hours but low-to-moderate satisfaction) — plus a smaller group of high-performing, overworked employees who left despite decent satisfaction.
- **Satisfaction level** is the single strongest predictor of attrition, followed by number of projects, tenure, and average monthly hours.
- Attrition is **highest** in HR and Accounting departments, among **low-salary** employees, and among employees **not promoted** in the last 5 years.
- A **Random Forest** classifier substantially outperformed a linear Logistic Regression baseline, confirming attrition is driven by non-linear interactions between features rather than any single variable. See `model_results.csv` for full metrics and the notebook for the model comparison table.

## Repository Structure

```
.
├── data/
│   └── HR_comma_sep.csv          # Dataset
├── notebook/
│   └── HR_Attrition_Capstone.ipynb   # Full analysis notebook (EDA + modeling)
├── images/                       # Saved chart images
├── model_results.csv             # Model comparison metrics
├── run_analysis.py               # Standalone script version of the analysis
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook notebook/HR_Attrition_Capstone.ipynb
```

Or run the standalone script (regenerates all charts in `images/` and `model_results.csv`):

```bash
python run_analysis.py
```

## Tools & Libraries

Python, pandas, NumPy, matplotlib, seaborn, scikit-learn

## Possible Extensions

- Hyperparameter tuning with GridSearchCV / RandomizedSearchCV
- Gradient boosting models (XGBoost, LightGBM)
- SHAP values for per-employee explainability
- Deploying the model behind a simple API/dashboard for HR to score current employees
