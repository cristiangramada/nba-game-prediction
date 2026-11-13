"""Step 1 - Data preparation.

Loads the BoxScore Lab team-game CSVs (one row per team per game), validates
them, and pairs the two team rows of each game into a single game record
with a home team and an away team.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

KEEP_COLS = [
    "season", "team", "game_date", "opponent", "home", "result",
    "points", "opponent_points", "effective_fg_pct", "off_rating_est", "def_rating_est",
]


def load_team_games() -> pd.DataFrame:
    """Read every season file into one team-game table."""
    files = sorted(RAW_DIR.glob("*-team-game-results.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {RAW_DIR}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[KEEP_COLS].copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["win"] = (df["result"] == "W").astype(int)

    # Basic validation checks
    assert df.isna().sum().sum() == 0, "missing values in raw data"
    assert not df.duplicated(["team", "game_date"]).any(), "duplicate team-game rows"
    assert (df["win"] == (df["points"] > df["opponent_points"])).all(), "result/score mismatch"
    return df.sort_values(["team", "game_date"]).reset_index(drop=True)


def build_games(team_games: pd.DataFrame) -> pd.DataFrame:
    """Pair the two team rows of every game into one row (home vs. away).

    Games played at a neutral site (both rows have home == False, e.g. NBA Cup
    knockout games or international games) are dropped because there is no
    home team to predict for.
    """
    home = team_games[team_games["home"]]
    away = team_games[~team_games["home"]]
    games = home.merge(
        away,
        left_on=["season", "game_date", "team", "opponent"],
        right_on=["season", "game_date", "opponent", "team"],
        suffixes=("_home", "_away"),
    )
    games = games.rename(columns={
        "team_home": "home_team", "team_away": "away_team",
        "points_home": "home_points", "points_away": "away_points",
        "win_home": "home_win",
    })[["season", "game_date", "home_team", "away_team", "home_points", "away_points", "home_win"]]
    games = games.sort_values(["game_date", "home_team"]).reset_index(drop=True)
    games.insert(0, "game_id", range(len(games)))
    return games


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    tg = load_team_games()
    games = build_games(tg)
    n_total = tg.groupby(["season", "game_date"]).size().sum() // 2
    print(f"Team-game rows: {len(tg):,}")
    print(f"Games with a home team: {len(games):,} (dropped {n_total - len(games)} neutral-site games)")
    print(games.groupby("season").agg(games=("game_id", "size"), home_win_rate=("home_win", "mean")).round(3))
    tg.to_csv(PROCESSED_DIR / "team_games.csv", index=False)
    games.to_csv(PROCESSED_DIR / "games.csv", index=False)


if __name__ == "__main__":
    main()
