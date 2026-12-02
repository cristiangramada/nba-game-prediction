"""Checks that the pipeline is leak-free and that the app computes the same
features the models were trained on.

Run after the pipeline has been built:   python -m pytest
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_prep import PROCESSED_DIR, build_games, load_team_games  # noqa: E402
from features import (ELO_START, EXTENDED_FEATURES, FULL_FEATURES, add_team_features,  # noqa: E402
                      matchup_row, team_snapshot)
from train import FIT_SEASONS, MODELS_DIR, TEST_SEASON, VAL_SEASON  # noqa: E402

ALL_FEATURES = list(dict.fromkeys(EXTENDED_FEATURES + FULL_FEATURES))

needs_pipeline = pytest.mark.skipif(
    not (MODELS_DIR / "validation_summary.json").exists(),
    reason="run `python run_pipeline.py` first")


@pytest.fixture(scope="module")
def team_games():
    return load_team_games()


@pytest.fixture(scope="module")
def game_features():
    return pd.read_csv(PROCESSED_DIR / "game_features.csv", parse_dates=["game_date"])


def test_every_game_paired_once(team_games):
    games = build_games(team_games)
    assert not games.duplicated(["game_date", "home_team"]).any()
    assert not games.duplicated(["game_date", "away_team"]).any()
    assert (games.home_team != games.away_team).all()
    assert ((games.home_points > games.away_points) == (games.home_win == 1)).all()


def test_changing_a_result_does_not_change_its_own_features(team_games):
    """No leakage: a game's features must not depend on that game's outcome."""
    tg = team_games[team_games.season.isin(["2023-24", "2024-25"])].copy()
    game = tg[(tg.season == "2024-25") & tg.home].iloc[300]
    both = (tg.game_date == game.game_date) & tg.team.isin([game.team, game.opponent])

    flipped = tg.copy()  # swap the score so the winner becomes the loser
    flipped.loc[both, ["points", "opponent_points"]] = flipped.loc[both, ["opponent_points", "points"]].to_numpy()
    flipped.loc[both, "win"] = 1 - flipped.loc[both, "win"]

    cols = ["win_pct_last5", "pts_for_avg", "net_rating_avg", "elo", "win_pct_blend", "net_rating_blend"]
    key = ["team", "game_date"]
    a = add_team_features(tg).set_index(key).sort_index()
    b = add_team_features(flipped).set_index(key).sort_index()
    same_game = [(game.team, game.game_date), (game.opponent, game.game_date)]
    pd.testing.assert_frame_equal(a.loc[same_game, cols], b.loc[same_game, cols])
    # ...but the team's NEXT game should see the change
    later = a.index[(a.index.get_level_values(0) == game.team) & (a.index.get_level_values(1) > game.game_date)][0]
    assert not np.isclose(a.loc[later, "elo"], b.loc[later, "elo"])


@needs_pipeline
@pytest.mark.parametrize("pick", ["opening_night", "early", "mid", "late", "live"])
def test_app_features_match_training_features(team_games, game_features, pick):
    """The app's snapshot path must reproduce the training features exactly."""
    gf = game_features
    choice = {
        "opening_night": gf[(gf.season == "2024-25") & (gf.home_games_played == 0)].iloc[0],
        "early": gf[(gf.season == TEST_SEASON) & (gf.home_games_played == 4)].iloc[0],
        "mid": gf[gf.season == TEST_SEASON].iloc[600],
        "late": gf[gf.season == "2023-24"].iloc[-5],
        "live": gf[gf.season == "2026-27"].iloc[-3],
    }[pick]
    snap = team_snapshot(team_games, choice.game_date)
    x = matchup_row(snap, choice.home_team, choice.away_team)[ALL_FEATURES].iloc[0]
    np.testing.assert_allclose(x.to_numpy(float), choice[ALL_FEATURES].to_numpy(float), atol=1e-9)


def test_elo_ratings_average_to_start(team_games):
    """Elo updates are zero-sum and the season carry-over keeps the mean, so the league mean stays 1500."""
    snap = team_snapshot(team_games, pd.Timestamp("2026-04-30"))
    assert snap["elo"].mean() == pytest.approx(ELO_START, abs=1e-6)


def test_seasons_are_split_in_time_order():
    assert TEST_SEASON not in FIT_SEASONS
    assert max(FIT_SEASONS) < TEST_SEASON
    assert VAL_SEASON in FIT_SEASONS  # refit includes validation, never the test season


@needs_pipeline
def test_explanation_adds_up_to_prediction(team_games):
    """Intercept + sum of feature effects = the logistic regression's log-odds."""
    from predict import explain, predict_matchup
    r = predict_matchup("BOS", "NYK", tg=team_games, model_name="logreg_full")
    ex = explain("logreg_full", r["features"])
    import joblib
    intercept = joblib.load(MODELS_DIR / "logreg_full.joblib")["model"][-1].intercept_[0]
    logit = np.log(r["p_home"] / (1 - r["p_home"]))
    assert intercept + ex["effect"].sum() == pytest.approx(logit, abs=1e-9)


@needs_pipeline
def test_model_features_have_no_missing_values(game_features):
    assert not game_features[ALL_FEATURES].isna().any().any()
