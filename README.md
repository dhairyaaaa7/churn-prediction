# Customer Churn Prediction

Predicts which telecom customers are likely to leave, so a retention team can contact them early.

**Live app:** [Open the Churn Predictor]https://churn-prediction-33ytjpbzcwl82ih2xvcjfz.streamlit.app/

## Business problem
About 26.5% of customers churn, and they pay more than average, so churn
removes 30.5% of monthly revenue. The goal is to flag at-risk customers
before they leave.

## Dataset
IBM Telco Customer Churn (Kaggle): 7,043 customers, 20 features
(contract, tenure, services, charges, payment method).

## Key findings
- **Contract:** month-to-month customers churn at about 43%, versus 3% for two-year contracts.
- **Tenure:** customers in their first year churn at 47%, versus 9% after 4+ years.
- **Price:** churned customers pay more per month (median about 80 vs 65).
- **Internet and payment:** fiber optic customers (42%) and electronic check payers (7.4%) churn the most.
- **Correlation:** TotalCharges overlaps heavily with tenure (0.83).

![Churn by contract](images/churn_by_contract.png)
![Churn by tenure](images/churn_by_tenure.png)

## Approach
1. **Cleaning:** fixed `TotalCharges` stored as text (11 blank values for brand-new customers set to 0), encoded the target, dropped the ID column.
2. **EDA:** churn rates by segment, tenure groups, correlations, revenue impact.
3. **Modeling:** stratified 80/20 split, one-hot encoding, scaling fit on training data only.
4. **Imbalance:** handled with class weights, and judged with recall, precision and ROC-AUC instead of accuracy (a model that never predicts churn already scores about 74%).
5. **Deployment:** saved the full pipeline and served it through a Streamlit app.

## Results
| Model               |   Accuracy |   Precision |   Recall |    F1 |   ROC-AUC |
|:--------------------|-----------:|------------:|---------:|------:|----------:|
| Logistic Regression |      0.748 |       0.515 |    0.823 | 0.634 |     0.862 |
| XGBoost             |      0.766 |       0.538 |    0.812 | 0.647 |     0.857 |

Both models perform almost the same. I deployed **logistic regression**
because it is just as accurate, simpler, and easier to explain to a business team.

## Tech stack
Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn, Streamlit, Git

## Limitations and next steps
- One dataset from one company, so results may not transfer elsewhere.
- The 0.5 decision threshold is a default; a cost-based threshold would fit a real retention budget better.
- Planned: cross-validation for score stability and SHAP plots for explanations.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app/app.py
```
