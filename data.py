"""Load transactions into SQLite and read them back with SQL."""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REAL_CSV = ROOT / "data" / "creditcard.csv"
DB = ROOT / "data" / "transactions.db"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def make_synthetic(n=50_000, fraud_rate=0.005, seed=42):
    """Fake data with the same columns as the Kaggle set. For demo only."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    X = rng.normal(size=(n, 28))
    # Fraud rows are shifted in a few columns, with overlap, so it is not trivial
    X[y == 1, :6] += rng.normal([1.5, -1.3, 1.1, -0.9, 0.8, -0.7], 1.0, (y.sum(), 6))
    df = pd.DataFrame(X, columns=FEATURES[:-1])
    df.insert(0, "Time", np.sort(rng.uniform(0, 172_800, n)))
    df["Amount"] = np.round(rng.lognormal(3 + 0.4 * y, 1.2), 2)
    df["Class"] = y
    return df


def load_data():
    """Return (transactions, source). Uses the real CSV if present."""
    real = REAL_CSV.exists()
    df = pd.read_csv(REAL_CSV) if real else make_synthetic()
    DB.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(DB)
    df.to_sql("transactions", con, index=False, if_exists="replace")
    out = pd.read_sql("SELECT * FROM transactions ORDER BY Time", con)
    con.close()
    return out, "kaggle" if real else "synthetic"
