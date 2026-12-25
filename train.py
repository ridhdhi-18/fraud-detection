"""Train both models and save their scores for the app."""
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import FEATURES, ROOT, load_data

df, source = load_data()

# Split by time: train on the past, tune on the next slice, test on the latest
a, b = int(len(df) * 0.6), int(len(df) * 0.8)
train, val, test = df.iloc[:a], df.iloc[a:b], df.iloc[b:]

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, min_samples_leaf=5, class_weight="balanced_subsample",
        n_jobs=-1, random_state=42),
}

result = {"source": source, "models": {}}
for name, model in models.items():
    model.fit(train[FEATURES], train["Class"])
    val_p = model.predict_proba(val[FEATURES])[:, 1]
    test_p = model.predict_proba(test[FEATURES])[:, 1]
    # Pick the best-F1 threshold on validation data, never on test data
    prec, rec, thr = precision_recall_curve(val["Class"], val_p)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    result["models"][name] = {
        "model": model,
        "threshold": float(thr[f1.argmax()]),
        "val_p": val_p, "val_y": val["Class"].to_numpy(),
        "test_p": test_p, "test_y": test["Class"].to_numpy(),
        "pr_auc": average_precision_score(test["Class"], test_p),
        "roc_auc": roc_auc_score(test["Class"], test_p),
    }
    m = result["models"][name]
    print(f"{name}: PR-AUC={m['pr_auc']:.3f} ROC-AUC={m['roc_auc']:.3f} "
          f"threshold={m['threshold']:.3f}")

(ROOT / "models").mkdir(exist_ok=True)
joblib.dump(result, ROOT / "models" / "result.joblib")
print(f"Data source: {source}. Saved to models/result.joblib")
