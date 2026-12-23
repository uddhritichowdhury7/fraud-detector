# Credit Card Fraud Detector

Logistic Regression, Random Forest, XGBoost and Isolation Forest, with a Streamlit dashboard.

## Run (Python 3.10+)

Windows:

    py -m venv .venv
    .venv\Scripts\activate.bat
    python -m pip install -r requirements.txt
    python train.py
    streamlit run app.py

macOS / Linux: use `python3 -m venv .venv` and `source .venv/bin/activate`. On macOS, XGBoost may also need `brew install libomp`.

## Data

By default the data is **simulated**, so scores say nothing about real-world performance. For real data, download `creditcard.csv` from the Kaggle "Credit Card Fraud Detection" dataset (by ML Group, ULB) and run `python train.py --csv creditcard.csv`, then restart the dashboard.

## Method

- Chronological 60/20/20 train, validation and test split.
- PR AUC is the main metric, because fraud is rare and accuracy is misleading.
- Model and alert threshold are chosen on validation data only.
- Cost = amount of missed fraud + 5 per alert reviewed (an assumption).
- 95% bootstrap interval for test PR AUC.
- Isolation Forest is trained without labels.

## Limitations

No hyperparameter search, no customer history features, no drift monitoring, and scores are not calibrated probabilities. The bootstrap treats transactions as independent.

## Tests

    python -m pytest
