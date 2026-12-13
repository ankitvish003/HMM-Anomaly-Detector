import pandas as pd
import streamlit as st

from detector import detect, make_signal
from hmm import GaussianHMM

st.title("Anomaly Detector using Hidden Markov Model")


@st.cache_resource
def train():
    x, _ = make_signal(2000, seed=1)
    return GaussianHMM().fit(x), x


model, train_x = train()
n_anom = st.slider("Injected anomalies", 5, 60, 30)
pct = st.slider("Threshold percentile", 0.5, 5.0, 1.0, 0.5)

x, truth = make_signal(1000, anomalies=n_anom, seed=2)
scores, threshold, flag = detect(model, train_x, x, pct)

df = pd.DataFrame({"signal": x, "anomaly": pd.Series(x).where(flag)})
st.line_chart(df, color=["#4c78a8", "#e45756"])
st.scatter_chart(df[["anomaly"]].dropna())

tp = (flag & truth).sum()
a, b, c = st.columns(3)
a.metric("Detected", int(flag.sum()))
b.metric("Precision", f"{tp / max(flag.sum(), 1):.2f}")
c.metric("Recall", f"{tp / truth.sum():.2f}")
