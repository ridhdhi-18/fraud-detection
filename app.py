import subprocess
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from data import ROOT

st.set_page_config(
    page_title="Fraud Detection",
    layout="wide"
)

st.title("Transaction fraud detection")

# Model file location
path = ROOT / "models" / "result.joblib"

# Automatically train if model is missing
if not path.exists():
    with st.spinner("Training fraud detection models. Please wait..."):
        try:
            subprocess.run(
                [sys.executable, str(ROOT / "train.py")],
                cwd=str(ROOT),
                check=True
            )
        except subprocess.CalledProcessError as e:
            st.error("Model training failed.")
            st.code(str(e))
            st.stop()

# Check whether training generated the model
if not path.exists():
    st.error("Training finished, but models/result.joblib was not generated.")
    st.stop()

# Load trained model results
result = joblib.load(path)

if result["source"] == "synthetic":
    st.warning(
        "Running on synthetic demo data. "
        "These numbers are not real-world results."
    )


def counts(y, p, t):
    flag = p >= t
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    return tp, fp, fn


name = st.radio(
    "Model",
    list(result["models"]),
    horizontal=True
)

m = result["models"][name]

t = st.slider(
    "Flag a transaction when fraud score is at least",
    0.0,
    1.0,
    float(m["threshold"]),
    0.001,
    format="%.3f",
    key=name
)

tp, fp, fn = counts(m["test_y"], m["test_p"], t)

cols = st.columns(5)

cols[0].metric("Frauds caught", tp)
cols[1].metric("Frauds missed", fn)
cols[2].metric("False alarms", fp)

cols[3].metric(
    "Precision",
    f"{tp / (tp + fp):.1%}" if tp + fp else "n/a"
)

cols[4].metric(
    "Recall",
    f"{tp / (tp + fn):.1%}" if tp + fn else "n/a"
)

st.subheader("Errors at each threshold")

grid = np.linspace(0.01, 0.99, 99)

rows = [
    counts(m["test_y"], m["test_p"], g)
    for g in grid
]

st.line_chart(
    pd.DataFrame(
        {
            "False alarms": [r[1] for r in rows],
            "Missed fraud": [r[2] for r in rows]
        },
        index=grid
    )
)

st.subheader("Cheapest threshold")

c1, c2 = st.columns(2)

cost_fn = c1.number_input(
    "Cost of one missed fraud",
    min_value=1,
    max_value=100000,
    value=500
)

cost_fp = c2.number_input(
    "Cost of one false alarm",
    min_value=1,
    max_value=100000,
    value=10
)

costs = []

for g in grid:
    _, f_pos, f_neg = counts(
        m["val_y"], m["val_p"], g
    )
    costs.append(f_neg * cost_fn + f_pos * cost_fp)

best = grid[int(np.argmin(costs))]

_, f_pos, f_neg = counts(
    m["test_y"], m["test_p"], best
)

st.write(
    f"Chosen on validation data: **{best:.2f}**. "
    f"On test data it costs "
    f"**{f_neg * cost_fn + f_pos * cost_fp:,}**."
)

st.subheader("Model comparison on test data")

st.dataframe(
    pd.DataFrame(
        [
            {
                "Model": k,
                "PR-AUC": round(v["pr_auc"], 3),
                "ROC-AUC": round(v["roc_auc"], 3)
            }
            for k, v in result["models"].items()
        ]
    ),
    hide_index=True
)
