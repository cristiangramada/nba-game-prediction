"""Step 3 - Model training.

Time-based split (no shuffling, so the model never sees the future):
  train      : 2022-23, 2023-24            (hyperparameter search)
  validation : 2024-25                      (pick hyperparameters by log loss)
  final fit  : 2022-23 .. 2024-25
  test       : 2025-26  (held out, used only in evaluate.py)
"""
import json
from itertools import product

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import PROCESSED_DIR, ROOT
from features import BASE_FEATURES, EXTENDED_FEATURES

MODELS_DIR = ROOT / "models"
TRAIN_SEASONS = ["2022-23", "2023-24"]
VAL_SEASON = "2024-25"
FIT_SEASONS = TRAIN_SEASONS + [VAL_SEASON]
TEST_SEASON = "2025-26"
SEED = 42

FEATURE_SETS = {"base": BASE_FEATURES, "extended": EXTENDED_FEATURES}


def make_model(kind: str, **params):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, **params))
    return RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=-1, **params)


GRIDS = {
    "logreg": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
    "rf": [{"max_depth": d, "min_samples_leaf": l}
           for d, l in product((4, 6, 8, None), (10, 25, 50))],
}


def load_features() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "game_features.csv", parse_dates=["game_date"])


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    df = load_features()
    tr, va = df[df.season.isin(TRAIN_SEASONS)], df[df.season == VAL_SEASON]
    fit = df[df.season.isin(FIT_SEASONS)]
    print(f"train={len(tr)}  val={len(va)}  final-fit={len(fit)}  test={(df.season == TEST_SEASON).sum()}")

    summary = {}
    for fs_name, feats in FEATURE_SETS.items():
        for kind, grid in GRIDS.items():
            results = []
            for params in grid:
                m = make_model(kind, **params).fit(tr[feats], tr.home_win)
                p = m.predict_proba(va[feats])[:, 1]
                results.append((log_loss(va.home_win, p), accuracy_score(va.home_win, p > 0.5), params))
            best_ll, best_acc, best_params = min(results, key=lambda r: r[0])
            name = f"{kind}_{fs_name}"
            print(f"{name:16s} best {best_params}  val log loss={best_ll:.4f}  val acc={best_acc:.3f}")
            final = make_model(kind, **best_params).fit(fit[feats], fit.home_win)
            joblib.dump({"model": final, "features": feats, "params": best_params}, MODELS_DIR / f"{name}.joblib")
            summary[name] = {"params": best_params, "val_log_loss": round(best_ll, 4), "val_accuracy": round(best_acc, 4)}

    (MODELS_DIR / "validation_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
