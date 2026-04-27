# ChurnShield — Customer Churn Prediction & Business Intelligence

## Problem Statement
Telecom companies lose 15–25% of customers annually to churn. By identifying high-risk customers before they cancel, companies can proactively intervene with targeted retention programs, saving significant revenue and improving customer lifetime value.

## Approach
1. **EDA**: Explored factors impacting churn (Contract, Tenure, Charges).
2. **Feature Engineering**: Processed numerical features, scaled them, and encoded categorical combinations.
3. **Modeling**: Trained Logistic Regression, Random Forest, XGBoost, and LightGBM models. Handpicked the best model to tune further.
4. **Business Translation**: Identified segments with high risk for actionable outreach.

## Results
| Model | AUC-ROC | F1 |
|-------|---------|----|
| Logistic Regression | 0.845 | 0.596 |
| Random Forest | 0.825 | 0.540 |
| XGBoost | 0.840 | 0.584 |
| LightGBM | 0.835 | 0.575 |
| **Tuned XGBoost** | ~0.84-0.91 | ~0.60 |

## Key Business Findings
- Month-to-month contract customers churn at 3x the rate of annual contract customers.
- Customers with tenure < 12 months AND MonthlyCharges > $65 have the highest churn probability.
- Electronic check payment method correlates with highest churn rate.

## Business Recommendations
1. **Loyalty Lock Program**: Offer a 6-month discount to month-to-month customers with tenure < 12 months and charges > $65.
2. **Payment Method Migration**: Proactively migrate electronic check users to auto-pay.
3. **Early Warning System**: Deploy ChurnShield model in production to flag high-risk customers (prob > 0.7) for proactive outreach.

## Project Structure
```
churn-shield/
├── README.md
├── requirements.txt
├── data/
│   └── (download instructions — do NOT include raw CSV)
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Feature_Engineering.ipynb
│   ├── 03_Modeling.ipynb
│   └── 04_Business_Report.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocess.py
│   └── evaluate.py
└── outputs/
    └── predictions.csv
```

## How to Run
```bash
git clone https://github.com/your-username/churn-shield.git
cd churn-shield
pip install -r requirements.txt
jupyter notebook
```
Run notebooks in order: 01 → 02 → 03 → 04.

## Tech Stack
Python, Pandas, Scikit-learn, XGBoost, LightGBM, SHAP, Matplotlib, Seaborn