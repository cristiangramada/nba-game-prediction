"""Step 2 - Feature engineering.

Every feature describes a team using ONLY games played before the game being
predicted (rolling/expanding stats are shifted by one game, Elo ratings are
read before the game updates them), so no information from the game itself
leaks into its features.

Rolling stats reset at the start of each season. To avoid the early-season
"cold start" (no history -> every matchup looks even), two things carry over
from the previous season:
  * Elo ratings, regressed 25% toward the league average between seasons.
  * Blended season stats: last season's win % / net rating act like
    PRIOR_GAMES extra games, so their weight fades as the new season goes on.
"""
import numpy as np
import pandas as pd

from data_prep import PROCESSED_DIR

MAX_REST = 7  # cap rest days (first game of season, All-Star break)

# Elo settings (standard NBA values: K=20, ~100 Elo points of home advantage)
ELO_START, ELO_K, ELO_HOME, ELO_CARRY = 1500.0, 20.0, 100.0, 0.75
# Cold-start blend: last season counts as this many games, regressed toward average
PRIOR_GAMES, PRIOR_REGRESS = 10, 0.75

# Team-level pre-game stats computed for both teams
TEAM_STATS = [
    "win_pct_last5", "pts_for_avg", "pts_against_avg",                    # proposal features
    "win_pct_season", "net_rating_avg", "point_diff_last10", "efg_avg",  # extended features
    "elo", "win_pct_blend", "net_rating_blend",                          # full features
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
# Full set: extended, but season stats are blended with last season, plus Elo
FULL_FEATURES = BASE_FEATURES + [
    "diff_win_pct_blend", "diff_net_rating_blend", "diff_point_diff_last10", "diff_efg_avg",
    "home_back_to_back", "away_back_to_back", "diff_elo",
]


def elo_win_prob(elo_diff):
    """Expected score for a team rated `elo_diff` points above its opponent."""
    return 1.0 / (1.0 + 10.0 ** (-np.asarray(elo_diff, dtype=float) / 400.0))


def add_elo(tg: pd.DataFrame) -> pd.Series:
    """Pre-game Elo rating for every team-game row (placeholder rows included).

    Games are processed day by day: every row first receives its team's rating
    as it stood before that day, then completed games update the ratings
    (margin-of-victory multiplier as in FiveThirtyEight's NBA Elo). A team's
    rating is regressed toward ELO_START when it starts a new season.
    """
    rating, last_season = {}, {}
    pre = pd.Series(np.nan, index=tg.index)
    for _, day in tg.sort_values("game_date").groupby("game_date", sort=True):
        # 1) read every team's rating before today's games
        for idx, row in day.iterrows():
            team = row["team"]
            r = rating.get(team, ELO_START)
            if last_season.get(team, row["season"]) != row["season"]:
                r = ELO_CARRY * r + (1 - ELO_CARRY) * ELO_START
            rating[team], last_season[team] = r, row["season"]
            pre[idx] = r
        # 2) update ratings with today's completed games
        played = day[day["win"].notna()].set_index("team")
        for team, row in played.iterrows():
            opp = row["opponent"]
            if team > opp or opp not in played.index:  # handle each game once
                continue
            hca = ELO_HOME if row["home"] else (-ELO_HOME if played.loc[opp, "home"] else 0.0)
            diff = rating[team] + hca - rating[opp]
            win = float(row["win"])
            margin = abs(row["points"] - row["opponent_points"])
            winner_diff = diff if win == 1 else -diff
            mult = (margin + 3) ** 0.8 / (7.5 + 0.006 * winner_diff)
            delta = ELO_K * mult * (win - float(elo_win_prob(diff)))
            rating[team] += delta
            rating[opp] -= delta
    return pre


def add_prior_season_blend(tg: pd.DataFrame) -> pd.DataFrame:
    """Blend current-season win % and net rating with last season's values."""
    done = tg[tg["win"].notna()]
    last = (done.groupby(["team", "season"])
            .agg(prior_win=("win", "mean"), prior_net=("net_rating", "mean"))
            .reset_index())
    seasons = sorted(tg["season"].unique())
    last["season"] = last["season"].map(dict(zip(seasons[:-1], seasons[1:])))  # feeds next season
    tg = tg.merge(last.dropna(subset=["season"]), on=["team", "season"], how="left")
    tg["prior_win"] = 0.5 + PRIOR_REGRESS * (tg["prior_win"] - 0.5)
    tg["prior_net"] = PRIOR_REGRESS * tg["prior_net"]

    gp = tg["games_played"]
    for cur, prior, out in [("win_pct_season", "prior_win", "win_pct_blend"),
                            ("net_rating_avg", "prior_net", "net_rating_blend")]:
        has_prior = tg[prior].notna()
        num = gp * tg[cur].fillna(0) + PRIOR_GAMES * tg[prior].fillna(0)
        den = gp + PRIOR_GAMES * has_prior
        tg[out] = (num / den).where(den > 0)
    return tg.drop(columns=["prior_win", "prior_net"])


def add_team_features(tg: pd.DataFrame) -> pd.DataFrame:
    """Add pre-game rolling features to the team-game table."""
    tg = tg.sort_values(["team", "game_date"]).reset_index(drop=True)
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

    tg["elo"] = add_elo(tg)
    return add_prior_season_blend(tg)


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
        # No history at all (first game of 2022-23) -> difference of 0 (teams treated as equal)
        df[f"diff_{stat}"] = (df[f"home_{stat}"] - df[f"away_{stat}"]).fillna(0.0)
    return df


def team_snapshot(tg: pd.DataFrame, game_date, rest_days: dict | None = None) -> pd.DataFrame:
    """Pre-game features for every team for a hypothetical game on `game_date`.

    Appends a placeholder future game for each team and runs the exact same
    feature code used in training, so app predictions match training features.
    Rest days default to the days since each team's last game; pass
    `rest_days` ({team: days}) to override them.
    """
    game_date = pd.Timestamp(game_date)
    # Season = the season of the next scheduled game on/after this date
    # (or the latest season when the date is past the end of the data).
    upcoming = tg.loc[tg["game_date"] >= game_date, "season"]
    season = upcoming.min() if len(upcoming) else tg["season"].max()
    hist = tg[tg["game_date"] < game_date]  # all seasons: Elo and priors need history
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
    all_feats = list(dict.fromkeys(EXTENDED_FEATURES + FULL_FEATURES))
    print(f"Built {len(df):,} games x {len(all_feats)} candidate model features")
    # Diagnostics use the training seasons only, so held-out results stay unseen
    from train import TRAIN_SEASONS  # imported here: train.py imports this module
    tr = df[df.season.isin(TRAIN_SEASONS)]
    print(f"\nTraining seasons {', '.join(TRAIN_SEASONS)}:")
    print(tr[all_feats + ["home_win"]].describe().T[["mean", "std", "min", "max"]].round(3))
    print("\nCorrelation with home_win (training seasons):")
    print(tr[all_feats].corrwith(tr["home_win"]).sort_values(ascending=False).round(3))


if __name__ == "__main__":
    main()
