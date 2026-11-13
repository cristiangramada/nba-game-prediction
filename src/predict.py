"""Step 5 - Prediction for any home/away matchup.

Usage:  python src/predict.py BOS NYK [--date 2026-11-13] [--model logreg_extended]
"""
import argparse

import joblib
import pandas as pd

from data_prep import PROCESSED_DIR
from features import matchup_row, team_snapshot
from train import MODELS_DIR

DEFAULT_MODEL = "logreg_extended"  # best validation log loss


def load_team_games() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "team_games.csv", parse_dates=["game_date"])


def predict_matchup(home: str, away: str, game_date=None, rest_days=None,
                    model_name: str = DEFAULT_MODEL, tg: pd.DataFrame | None = None) -> dict:
    tg = load_team_games() if tg is None else tg
    game_date = pd.Timestamp(game_date) if game_date else tg.game_date.max() + pd.Timedelta(days=1)
    snap = team_snapshot(tg, game_date, rest_days)
    bundle = joblib.load(MODELS_DIR / f"{model_name}.joblib")
    x = matchup_row(snap, home, away)[bundle["features"]]
    p_home = float(bundle["model"].predict_proba(x)[0, 1])
    return {"home": home, "away": away, "date": game_date.date(), "p_home": p_home,
            "p_away": 1 - p_home, "snapshot": snap.loc[[home, away]], "features": x}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("home"); ap.add_argument("away")
    ap.add_argument("--date"); ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args()
    r = predict_matchup(a.home.upper(), a.away.upper(), a.date, model_name=a.model)
    print(f"{r['away']} @ {r['home']} on {r['date']}  ({a.model})")
    print(f"  P({r['home']} wins) = {r['p_home']:.1%}")
    print(f"  P({r['away']} wins) = {r['p_away']:.1%}")


if __name__ == "__main__":
    main()
