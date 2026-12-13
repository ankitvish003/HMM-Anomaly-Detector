# Anomaly Detector with Hidden Markov Models

**Submitted by:** Ankit Vishwakarma (TYCS, Div B, Roll No. 119)

A Gaussian HMM (written from scratch in NumPy) learns the normal behaviour of a sensor signal. Points that are very unlikely given the past are flagged as anomalies.

## How it works
1. Train the HMM on normal data with the Baum-Welch algorithm.
2. Score each point with the forward algorithm.
3. Flag points whose log-likelihood is below the 1st percentile of training scores.

## Results (synthetic test data)
Precision: 0.659  Recall: 0.900  F1: 0.761

## Run
```bash
pip install -r requirements.txt
python detector.py
streamlit run app.py
```
