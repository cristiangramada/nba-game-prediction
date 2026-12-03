"""Step 3 - Model training and model selection.

Time-based split (no shuffling, so the model never sees the future):
  train      : 2022-23, 2023-24            (hyperparameter search)
  validation : 2024-25                      (pick hyperparameters and the final model by log loss)
  final fit  : 2022-23 .. 2024-25
  test       : 2025-26  (held out, used only in evaluate.py)

Three model families x three feature sets are compared:
  models   : Logistic Regression, Random Forest, Gradient Boosting
  features : base (proposal), extended, full (extended + Elo + last-season blend)
"""
import json
from itertools import product

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import PROCESSED_DIR, ROOT
from features import BASE_FEATURES, EXTENDED_FEATURES, FULL_FEATURES

MODELS_DIR = ROOT / "models"
TRAIN_SEASONS = ["2022-23", "2023-24"]
VAL_SEASON = "2024-25"
FIT_SEASONS = TRAIN_SEASONS + [VAL_SEASON]
TEST_SEASON = "2025-26"
SEED = 42

FEATURE_SETS = {"base": BASE_FEATURES, "extended": EXTENDED_FEATURES, "full": FULL_FEATURES}

GRIDS = {
    "logreg": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
    "rf": [{"max_depth": d, "min_samples_leaf": leaf}
           for d, leaf in product((4, 6, 8, None), (10, 25, 50))],
    "gb": [{"learning_rate": lr, "max_depth": d, "max_iter": n}
           for lr, d, n in product((0.03, 0.1), (2, 3), (100, 300))],
}


def make_model(kind: str, **params):
    """Untrained model of the given family with the given hyperparameters."""
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, **params))
    if kind == "rf":
        return RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=-1, **params)
    if kind == "gb":
        return HistGradientBoostingClassifier(min_samples_leaf=40, early_stopping=False,
                                              random_state=SEED, **params)
    raise ValueError(f"unknown model kind: {kind}")


def tune(kind: str, feats: list[str], tr: pd.DataFrame, va: pd.DataFrame):
    """Grid search: fit every setting on `tr`, score on `va`.

    Returns (log loss, accuracy, params) of the setting with the lowest validation log loss.
    """
    results = []
    for params in GRIDS[kind]:
        m = make_model(kind, **params).fit(tr[feats], tr.home_win)
        p = m.predict_proba(va[feats])[:, 1]
        results.append((log_loss(va.home_win, p), accuracy_score(va.home_win, p > 0.5), params))
    return min(results, key=lambda r: r[0])


def load_features() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "game_features.csv", parse_dates=["game_date"])


def load_summary() -> dict:
    return json.loads((MODELS_DIR / "validation_summary.json").read_text())


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    df = load_features()
    tr, va = df[df.season.isin(TRAIN_SEASONS)], df[df.season == VAL_SEASON]
    fit = df[df.season.isin(FIT_SEASONS)]
    print(f"train={len(tr)}  val={len(va)}  final-fit={len(fit)}  test={(df.season == TEST_SEASON).sum()}")

    models = {}
    for fs_name, feats in FEATURE_SETS.items():
        for kind in GRIDS:
            best_ll, best_acc, best_params = tune(kind, feats, tr, va)
            name = f"{kind}_{fs_name}"
            print(f"{name:16s} best {best_params}  val log loss={best_ll:.4f}  val acc={best_acc:.3f}")
            final = make_model(kind, **best_params).fit(fit[feats], fit.home_win)
            joblib.dump({"model": final, "features": feats, "kind": kind, "params": best_params},
                        MODELS_DIR / f"{name}.joblib")
            models[name] = {"kind": kind, "feature_set": fs_name, "params": best_params,
                            "val_log_loss": round(best_ll, 4), "val_accuracy": round(best_acc, 4)}

    selected = min(models, key=lambda n: models[n]["val_log_loss"])
    print(f"\nSelected model (lowest validation log loss): {selected}")
    summary = {"selected_model": selected, "models": models}
    (MODELS_DIR / "validation_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
