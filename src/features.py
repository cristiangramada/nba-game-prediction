"""Step 2 - Feature engineering.

Every feature describes a team using ONLY games played before the game being
predicted (rolling/expanding stats are shifted by one game), so no
information from the game itself leaks into its features. Stats reset at the
start of each season.
"""
import numpy as np
import pandas as pd

from data_prep import PROCESSED_DIR

MAX_REST = 7  # cap rest days (first game of season, All-Star break)

# Team-level pre-game stats computed for both teams
TEAM_STATS = [
    "win_pct_last5", "pts_for_avg", "pts_against_avg",            # proposal features
    "win_pct_season", "net_rating_avg", "point_diff_last10", "efg_avg",  # added features
]

# Model inputs: home-minus-away differences + rest for each side
BASE_FEATURES = [
    "diff_win_pct_last5", "diff_pts_for_avg", "diff_pts_against_avg",
    "home_rest_days", "away_rest_days",
]
EXTENDED_FEATURES = BASE_FEATURES + [
    "diff_win_pct_season", "diff_net_rating_avg", "diff_point_diff_last10", "diff_efg_avg",
    "home_back_to_back", "away_back_to_back",
]


def add_team_features(tg: pd.DataFrame) -> pd.DataFrame:
    """Add pre-game rolling features to the team-game table."""
    tg = tg.sort_values(["team", "game_date"]).copy()
    tg["point_diff"] = tg["points"] - tg["opponent_points"]
    tg["net_rating"] = tg["off_rating_est"] - tg["def_rating_est"]
    g = tg.groupby(["team", "season"], sort=False)

    def prior(col, window=None):
        # shift(1) => only games strictly before the current one
        if window:
            return g[col].transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
        return g[col].transform(lambda s: s.shift(1).expanding().mean())

    tg["win_pct_last5"] = prior("win", 5)
    tg["pts_for_avg"] = prior("points")
    tg["pts_against_avg"] = prior("opponent_points")
    tg["win_pct_season"] = prior("win")
    tg["net_rating_avg"] = prior("net_rating")
    tg["point_diff_last10"] = prior("point_diff", 10)
    tg["efg_avg"] = prior("effective_fg_pct")
    tg["games_played"] = g.cumcount()

    rest = g["game_date"].diff().dt.days - 1  # days off between games
    tg["rest_days"] = rest.fillna(MAX_REST).clip(upper=MAX_REST)
    tg["back_to_back"] = (tg["rest_days"] == 0).astype(int)
    return tg


def build_game_features(games: pd.DataFrame, tg_feat: pd.DataFrame) -> pd.DataFrame:
    """Join home and away team features onto each game and form differences."""
    cols = ["team", "game_date"] + TEAM_STATS + ["rest_days", "back_to_back", "games_played"]
    side = tg_feat[cols]
    df = games.merge(side.add_prefix("home_"), left_on=["home_team", "game_date"],
                     right_on=["home_team", "home_game_date"], how="left")
    df = df.merge(side.add_prefix("away_"), left_on=["away_team", "game_date"],
                  right_on=["away_team", "away_game_date"], how="left")
    df = df.drop(columns=["home_game_date", "away_game_date"])
    for stat in TEAM_STATS:
        # First game of a season has no history -> difference of 0 (teams treated as equal)
        df[f"diff_{stat}"] = (df[f"home_{stat}"] - df[f"away_{stat}"]).fillna(0.0)
    return df


def team_snapshot(tg: pd.DataFrame, game_date, rest_days: dict | None = None) -> pd.DataFrame:
    """Pre-game features for every team for a hypothetical game on `game_date`.

    Appends a placeholder future game for each team and runs the exact same
    feature code used in training, so app predictions match training features.
    """
    game_date = pd.Timestamp(game_date)
    # Season = the season of the next scheduled game on/after this date
    # (or the latest season when the date is past the end of the data).
    upcoming = tg.loc[tg["game_date"] >= game_date, "season"]
    season = upcoming.min() if len(upcoming) else tg["season"].max()
    hist = tg[(tg["season"] == season) & (tg["game_date"] < game_date)]
    future = pd.DataFrame({"team": sorted(tg.loc[tg["season"] == season, "team"].unique())})
    future["season"], future["game_date"] = season, game_date
    feat = add_team_features(pd.concat([hist, future], ignore_index=True))
    snap = feat[feat["game_date"] == game_date].set_index("team")
    if rest_days:
        for team, r in rest_days.items():
            snap.loc[team, "rest_days"] = min(r, MAX_REST)
            snap.loc[team, "back_to_back"] = int(r == 0)
    return snap


def matchup_row(snap: pd.DataFrame, home: str, away: str) -> pd.DataFrame:
    """Model input row for one home/away matchup built from a snapshot."""
    h, a = snap.loc[home], snap.loc[away]
    row = {f"diff_{s}": float(np.nan_to_num(h[s] - a[s])) for s in TEAM_STATS}
    row.update(home_rest_days=h["rest_days"], away_rest_days=a["rest_days"],
               home_back_to_back=h["back_to_back"], away_back_to_back=a["back_to_back"])
    return pd.DataFrame([row])


def main() -> None:
    tg = pd.read_csv(PROCESSED_DIR / "team_games.csv", parse_dates=["game_date"])
    games = pd.read_csv(PROCESSED_DIR / "games.csv", parse_dates=["game_date"])
    tg_feat = add_team_features(tg)
    df = build_game_features(games, tg_feat)
    assert len(df) == len(games), "feature join changed the number of games"
    df.to_csv(PROCESSED_DIR / "game_features.csv", index=False)
    print(f"Built {len(df):,} games x {len(EXTENDED_FEATURES)} model features")
    print(df[EXTENDED_FEATURES + ["home_win"]].describe().T[["mean", "std", "min", "max"]].round(3))
    print("\nCorrelation with home_win:")
    print(df[EXTENDED_FEATURES].corrwith(df["home_win"]).sort_values(ascending=False).round(3))


if __name__ == "__main__":
    main()
