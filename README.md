# Transaction Fraud Detection System

Flags potentially fraudulent card transactions and shows the trade-off between
false alarms and missed fraud.

**Stack:** Python, Pandas, scikit-learn, SQL (SQLite), Streamlit

## How it works (in simple terms)
Like a security guard who learns what suspicious behaviour looks like, the model
studies past payments and gives each new one a fraud score from 0 to 1.

1. Load transactions into a SQLite database.
2. Split by time: learn from older payments, tune, then test on the newest.
3. Train two models: Logistic Regression and Random Forest.
4. Flag a payment if its score reaches the threshold.
5. Explore the results in a Streamlit app.

A **low threshold** catches more fraud but stops more honest payments.
A **high threshold** raises fewer false alarms but misses more fraud.

## Run
    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## Data
For real results, download `creditcard.csv` from
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud into `data/`, then run
`python train.py` again. Without it, the project generates **synthetic** data so
the demo still runs. Synthetic scores say nothing about real performance.

## Method
- Time-based split: 60% train, 20% validation, 20% test.
- Logistic Regression (baseline) vs Random Forest, both with class weighting.
- PR-AUC is the main metric because fraud is very rare.
- Thresholds are chosen on validation data and reported on test data.
- SQL analysis: `sql/analysis.sql`.

## Results (real dataset)
| Model | PR-AUC | ROC-AUC |
|---|---|---|
| Logistic Regression | add yours | add yours |
| Random Forest | add yours | add yours |

## Limitations
V1-V28 are anonymised, so individual predictions are hard to explain. The data
covers only two days, and this is a learning project, not a production system.
