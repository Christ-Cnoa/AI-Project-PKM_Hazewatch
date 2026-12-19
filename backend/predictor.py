"""Loads the trained Random Forest and turns feature rows into risk predictions."""
import json
import logging
import warnings
from pathlib import Path

import joblib
import numpy as np

from backend.features import FEATURES, RISK_LEVELS

log = logging.getLogger("hazewatch.predictor")
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "hazewatch_rf.pkl"
METRICS_PATH = ROOT / "models" / "metrics.json"


class Predictor:
    def __init__(self):
        self.model = None
        self.metrics = {}
        self.load()

    def load(self):
        try:
            with warnings.catch_warnings():
                try:  # a model pickled by another scikit-learn version is retrained, not trusted
                    from sklearn.exceptions import InconsistentVersionWarning
                    warnings.simplefilter("error", InconsistentVersionWarning)
                except ImportError:
                    pass
                bundle = joblib.load(MODEL_PATH)
            if bundle.get("features") != FEATURES:
                raise ValueError("feature list changed")
            self.model = bundle["model"]
        except Exception as exc:  # missing file, other sklearn version, ...
            log.warning("Model not usable (%s) - training a new one now...", exc)
            from ml.train_model import train
            train(verbose=False)
            self.model = joblib.load(MODEL_PATH)["model"]
        self.metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
        log.info("Model ready (accuracy %.3f)", self.metrics.get("accuracy", float("nan")))

    def predict_rows(self, rows: list[dict]) -> list[dict]:
        if not rows:
            return []
        X = np.array([[float(r[f]) for f in FEATURES] for r in rows])
        proba = self.model.predict_proba(X)
        classes = list(self.model.classes_)
        out = []
        for p in proba:
            full = [0.0] * 4
            for c, v in zip(classes, p):
                full[int(c)] = float(v)
            level = int(np.argmax(full))
            out.append({
                "level": level,
                "name": RISK_LEVELS[level]["name"],
                "name_en": RISK_LEVELS[level]["name_en"],
                "color": RISK_LEVELS[level]["color"],
                "confidence": round(full[level], 3),
                "probabilities": {RISK_LEVELS[i]["name"]: round(full[i], 3) for i in range(4)},
                # 0-100 index: expected class weighted by probability, handy for colouring maps
                "risk_index": round(sum(i * v for i, v in enumerate(full)) / 3 * 100, 1),
            })
        return out

    def predict_one(self, row: dict) -> dict:
        return self.predict_rows([row])[0]
