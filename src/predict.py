"""Step 5 - Inference: predict any home/away matchup and explain the prediction.

Usage:  python src/predict.py BOS NYK [--date 2026-12-03] [--model logreg_full]
        (default model = the one train.py selected on the validation season;
         --date must come after the training seasons, i.e. from 2025-26 on)
"""
import argparse
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from data_prep import PROCESSED_DIR
from features import MAX_REST, matchup_row, team_snapshot
from train import FIT_SEASONS, MODELS_DIR, load_summary

# Plain-English names for model inputs (used by the explanation and the app)
FEATURE_LABELS = {
    "diff_win_pct_last5": "Last-5 win % gap",
    "diff_pts_for_avg": "Points scored gap",
    "diff_pts_against_avg": "Points allowed gap",
    "home_rest_days": "Home rest days",
    "away_rest_days": "Away rest days",
    "diff_win_pct_season": "Season win % gap",
    "diff_net_rating_avg": "Net rating gap",
    "diff_win_pct_blend": "Win % gap (with last season)",
    "diff_net_rating_blend": "Net rating gap (with last season)",
    "diff_point_diff_last10": "Last-10 point diff gap",
    "diff_efg_avg": "Shooting (eFG%) gap",
    "home_back_to_back": "Home on back-to-back",
    "away_back_to_back": "Away on back-to-back",
    "diff_elo": "Elo rating gap",
}


def selected_model() -> str:
    """Name of the model train.py picked by validation log loss."""
    return load_summary()["selected_model"]


@lru_cache(maxsize=None)
def load_bundle(model_name: str) -> dict:
    return joblib.load(MODELS_DIR / f"{model_name}.joblib")


def load_team_games() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "team_games.csv", parse_dates=["game_date"])


def with_rest(snap: pd.DataFrame, rest_days: dict) -> pd.DataFrame:
    """Copy of a snapshot with some teams' rest days overridden."""
    snap = snap.copy()
    for team, r in rest_days.items():
        snap.loc[team, "rest_days"] = min(r, MAX_REST)
        snap.loc[team, "back_to_back"] = int(r == 0)
    return snap


def predict_from_snapshot(snap: pd.DataFrame, home: str, away: str, model_name: str) -> dict:
    bundle = load_bundle(model_name)
    x = matchup_row(snap, home, away)[bundle["features"]]
    p_home = float(bundle["model"].predict_proba(x)[0, 1])
    return {"home": home, "away": away, "p_home": p_home, "p_away": 1 - p_home,
            "snapshot": snap.loc[[home, away]], "features": x}


def predict_matchup(home: str, away: str, game_date=None, rest_days=None,
                    model_name: str | None = None, tg: pd.DataFrame | None = None) -> dict:
    """Win probabilities for `home` hosting `away` on `game_date` (default: day after the data ends)."""
    tg = load_team_games() if tg is None else tg
    game_date = pd.Timestamp(game_date) if game_date else tg.game_date.max() + pd.Timedelta(days=1)
    trained_through = tg.loc[tg.season.isin(FIT_SEASONS), "game_date"].max()
    if game_date <= trained_through:
        # The saved models were trained on these games, so a "prediction" would be peeking
        raise ValueError(f"date must be after {trained_through.date()}: the models were "
                         f"trained on every game through that date")
    snap = team_snapshot(tg, game_date)
    if rest_days:
        snap = with_rest(snap, rest_days)
    r = predict_from_snapshot(snap, home, away, model_name or selected_model())
    r["date"] = game_date.date()
    return r


def explain(model_name: str, x: pd.DataFrame) -> pd.DataFrame | None:
    """Per-feature contribution to the home team's log-odds (logistic regression only).

    For a logistic regression on standardized inputs,
        log-odds(home win) = intercept + sum_i coef_i * (x_i - mean_i) / std_i,
    so each term is exactly how much that feature pushed the prediction toward
    the home team (positive) or the away team (negative).
    """
    bundle = load_bundle(model_name)
    if bundle["kind"] != "logreg":
        return None
    scaler, lr = bundle["model"][0], bundle["model"][-1]
    z = (x.to_numpy()[0] - scaler.mean_) / scaler.scale_
    contrib = lr.coef_[0] * z
    out = pd.DataFrame({"feature": [FEATURE_LABELS.get(f, f) for f in x.columns],
                        "value": x.to_numpy()[0], "effect": contrib})
    return out.reindex(out["effect"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("home"); ap.add_argument("away")
    ap.add_argument("--date"); ap.add_argument("--model", default=None)
    a = ap.parse_args()
    model = a.model or selected_model()
    try:
        r = predict_matchup(a.home.upper(), a.away.upper(), a.date, model_name=model)
    except ValueError as e:
        ap.error(str(e))
    print(f"{r['away']} @ {r['home']} on {r['date']}  ({model})")
    print(f"  P({r['home']} wins) = {r['p_home']:.1%}")
    print(f"  P({r['away']} wins) = {r['p_away']:.1%}")
    ex = explain(model, r["features"])
    if ex is not None:
        print("\nBiggest factors (log-odds; + favors home, - favors away):")
        for _, row in ex.head(5).iterrows():
            print(f"  {row.feature:34s} {row.effect:+.3f}")


if __name__ == "__main__":
    main()
