import joblib
import pandas as pd
import streamlit as st

import fraud
from train import ROOT, run

st.set_page_config(page_title="Fraud Detector", layout="wide")
st.title("Credit card fraud detector")
path = ROOT / "reports" / "bundle.joblib"
if not path.exists():
    with st.spinner("First run: training models on simulated data..."):
        run(fraud.synthetic_data())
b = joblib.load(path)  # only load bundles you created yourself
test = b["test"]

st.subheader("Model comparison on the newest 20% of transactions")
st.dataframe(b["table"], hide_index=True)

names = list(b["models"])
name = st.selectbox("Model", names, index=names.index(b["best"]))
m = b["models"][name]
s, y, amt = m["scores"], test.Class.to_numpy(), test.Amount.to_numpy()
rate = st.slider("Share of transactions to flag (%)", 0.1, 5.0, 1.0, 0.1)
t = float(pd.Series(s).quantile(1 - rate / 100))
r = fraud.metrics(y, s, amt, t)
for col, key in zip(st.columns(4), ["Precision", "Recall", "Alerts", "Cost"]):
    col.metric(key, f"{r[key]:.1%}" if key in ("Precision", "Recall") else f"{r[key]:,.0f}")
st.caption("The slider is for exploring. The table uses thresholds chosen on validation data.")

st.subheader("Most suspicious transactions")
st.dataframe(test.assign(score=s).nlargest(20, "score"), hide_index=True)

if b["importance"] is not None:
    st.subheader(f"What {b['best']} relies on")
    st.bar_chart(b["importance"])

st.subheader("Score your own transactions")
up = st.file_uploader("CSV with the same feature columns", type="csv")
if up:
    new = pd.read_csv(up)
    cols = list(fraud.features(test).columns)
    missing = set(cols) - set(new.columns)
    if missing:
        st.error(f"Missing columns: {', '.join(sorted(missing))}")
    else:
        new["score"] = fraud.score(m["model"], new[cols])
        new["flagged"] = new.score >= m["threshold"]
        st.dataframe(new, hide_index=True)
