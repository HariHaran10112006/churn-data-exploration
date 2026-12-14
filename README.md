# Churn Data Exploration and Baseline Model

Explores telecom customer churn and builds a baseline model to predict which customers leave.

## Data
`churn.csv`: IBM's sample Telco Customer Churn dataset (7,043 rows), from
https://github.com/IBM/telco-customer-churn-on-icp4d

## How to run
```
pip install -r requirements.txt
python churn_baseline.py
```
Charts are saved in `plots/` and scores in `results.csv`.

## Findings
- 26.5% of customers churned, so the classes are imbalanced.
- `TotalCharges` has 11 blank values, filled with the training median.
- Churn rate is 42.7% for month-to-month contracts and 2.8% for two-year contracts.
- Fiber optic customers (41.9%) and electronic check users (45.3%) churn more often.

These are associations, not proof of cause.

## Results (20% stratified test set)
| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Majority class | 0.735 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic regression | 0.806 | 0.657 | 0.559 | 0.604 | 0.842 |

![Confusion matrix](plots/confusion_matrix.png)
![Churn by contract](plots/churn_by_Contract.png)

## Limitations and next steps
Recall is 0.559, so the model misses many customers who churn. Next: compare more models and tune the decision threshold.
