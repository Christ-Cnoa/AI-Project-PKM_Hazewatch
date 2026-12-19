"""
Train the HazeWatch AI Random Forest Classifier.

  python -m ml.train_model                      # uses data/training_data_real.csv if present,
                                                # otherwise data/training_data_synthetic.csv
  python -m ml.train_model --data my_data.csv   # any CSV with the FEATURES columns + "risk"

Output:
  models/hazewatch_rf.pkl   - trained model (joblib)
  models/metrics.json       - accuracy, per-class report, confusion matrix, feature importance
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from backend.features import FEATURES, RISK_LEVELS

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "hazewatch_rf.pkl"
METRICS_PATH = ROOT / "models" / "metrics.json"
REAL_DATA = ROOT / "data" / "training_data_real.csv"
SYNTH_DATA = ROOT / "data" / "training_data_synthetic.csv"


def pick_dataset(path: str | None) -> tuple[pd.DataFrame, str]:
    if path:
        return pd.read_csv(path), Path(path).name
    if REAL_DATA.exists():
        return pd.read_csv(REAL_DATA), REAL_DATA.name
    if not SYNTH_DATA.exists():
        from ml.synthetic_data import generate
        SYNTH_DATA.parent.mkdir(parents=True, exist_ok=True)
        generate().to_csv(SYNTH_DATA, index=False)
    return pd.read_csv(SYNTH_DATA), SYNTH_DATA.name


def train(data_path: str | None = None, seed: int = 42, verbose: bool = True, split: str = "random") -> dict:
    df, source = pick_dataset(data_path)

    # --- Preprocessing: drop rows with missing values, keep valid labels ---
    before = len(df)
    df = df.dropna(subset=FEATURES + ["risk"])
    df = df[df["risk"].isin([0, 1, 2, 3])]
    X = df[FEATURES].astype(float).values
    y = df["risk"].astype(int).values
    # Note: Random Forest does not need feature scaling (splits are threshold-based),
    # so no normalisation step is applied to the model input.

    # --- 80:20 train-test split ---
    if split == "time" and "date" in df.columns:
        # Real data: oldest 80% of days to train, newest 20% to test (no peeking at the future)
        order = np.argsort(pd.to_datetime(df["date"]).values, kind="stable")
        cut = int(len(order) * 0.8)
        tr, te = order[:cut], order[cut:]
        X_tr, X_te, y_tr, y_te = X[tr], X[te], y[tr], y[te]
    else:
        # Random split, stratified so every risk class is in both sets
        split = "random"
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=14,
        min_samples_leaf=4,
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    )
    model.fit(X_tr, y_tr)

    y_pred = model.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    names = [RISK_LEVELS[i]["name"] for i in range(4)]
    report = classification_report(y_te, y_pred, labels=[0, 1, 2, 3], target_names=names,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(y_te, y_pred, labels=[0, 1, 2, 3])
    importance = sorted(
        ({"feature": f, "importance": round(float(v), 4)} for f, v in zip(FEATURES, model.feature_importances_)),
        key=lambda r: -r["importance"],
    )

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": source,
        "synthetic": "synthetic" in source,
        "rows_total": int(before),
        "rows_used": int(len(df)),
        "train_size": int(len(y_tr)),
        "test_size": int(len(y_te)),
        "split": split,
        "accuracy": round(float(acc), 4),
        "f1_macro": round(float(f1_score(y_te, y_pred, average="macro")), 4),
        "per_class": {n: {k: round(v, 4) for k, v in report[n].items()} for n in names},
        "confusion_matrix": cm.tolist(),
        "feature_importance": importance,
        "model": "RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=4, class_weight='balanced')",
        "sklearn_version": sklearn.__version__,
        "features": FEATURES,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False))

    if verbose:
        print(f"Dataset      : {source} ({len(df)} rows)")
        print(f"Train / test : {len(y_tr)} / {len(y_te)}  (80:20, {split} split)")
        print(f"Accuracy     : {acc:.4f}")
        print(f"F1 (macro)   : {metrics['f1_macro']:.4f}")
        print("\n" + classification_report(y_te, y_pred, labels=[0, 1, 2, 3], target_names=names, zero_division=0))
        print("Confusion matrix (rows = actual, cols = predicted):")
        print(np.array(cm))
        print("\nFeature importance:")
        for r in importance:
            print(f"  {r['feature']:<14} {r['importance']:.3f}")
        print(f"\nSaved model   -> {MODEL_PATH}")
        print(f"Saved metrics -> {METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="CSV with feature columns + 'risk'")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", choices=["random", "time"], default="random",
                    help="random = stratified 80:20; time = train on older days, test on newer (needs a 'date' column)")
    a = ap.parse_args()
    train(a.data, a.seed, split=a.split)
