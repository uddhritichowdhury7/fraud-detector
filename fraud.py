"""Data, models and evaluation for the fraud detector."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42
REVIEW_COST = 5.0  # assumed cost of checking one alert


def synthetic_data(n=100_000, seed=SEED):
    """Simulated transactions. NOT real bank data."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.006).astype(int)
    # some frauds look normal, so the problem is not trivially separable
    odd = y * (rng.random(n) < 0.75)
    return pd.DataFrame({
        "Time": np.sort(rng.uniform(0, 30 * 86400, n)),
        "Amount": rng.lognormal(3.4 + 0.9 * odd, 1.0).round(2),
        "distance_km": rng.lognormal(2.0 + 1.3 * odd, 1.1),
        "txns_last_hour": rng.poisson(1 + 2.0 * odd),
        "is_online": rng.binomial(1, 0.35 + 0.4 * odd),
        "is_foreign": rng.binomial(1, 0.05 + 0.3 * odd),
        "merchant_risk": rng.beta(2 + 2 * odd, 6),
        "Class": y,
    })


def time_split(df):
    """Oldest 60% train, next 20% validation, newest 20% test."""
    if "Time" in df:
        df = df.sort_values("Time", kind="stable")
    a, b = int(len(df) * 0.6), int(len(df) * 0.8)
    parts = df.iloc[:a], df.iloc[a:b], df.iloc[b:]
    if any(p.Class.nunique() < 2 for p in parts):
        raise ValueError("Each time period needs both fraud and normal rows.")
    return parts


def features(df):
    return df.drop(columns=["Class", "Time"], errors="ignore")


def build_models(y):
    ratio = (y == 0).sum() / max((y == 1).sum(), 1)
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
            scale_pos_weight=ratio ** 0.5, eval_metric="aucpr", random_state=SEED),
        "Isolation Forest (anomaly)": IsolationForest(n_estimators=200, random_state=SEED),
    }


def score(model, X):
    """Higher means more suspicious. Anomaly scores are not probabilities."""
    if isinstance(model, IsolationForest):
        return -model.score_samples(X)
    return model.predict_proba(X)[:, 1]


def cost(y, s, amount, t):
    """Money lost to missed fraud plus the cost of reviewing alerts."""
    flag = s >= t
    return float(amount[(y == 1) & ~flag].sum() + REVIEW_COST * flag.sum())


def best_threshold(y, s, amount):
    grid = np.append(np.unique(np.quantile(s, np.linspace(0.9, 0.9999, 300))), np.inf)
    return float(min(grid, key=lambda t: cost(y, s, amount, t)))


def metrics(y, s, amount, t):
    flag = s >= t
    tp = int((flag & (y == 1)).sum())
    return {
        "PR AUC": average_precision_score(y, s),
        "ROC AUC": roc_auc_score(y, s),
        "Precision": tp / max(flag.sum(), 1),
        "Recall": tp / max((y == 1).sum(), 1),
        "Alerts": int(flag.sum()),
        "Cost": cost(y, s, amount, t),
    }


def bootstrap_ci(y, s, rounds=200):
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(rounds):
        i = rng.integers(0, len(y), len(y))
        if y[i].any():
            vals.append(average_precision_score(y[i], s[i]))
    return np.percentile(vals, [2.5, 97.5])
