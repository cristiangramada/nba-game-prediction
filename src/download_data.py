"""Step 0 - Download the raw data.

Fetches BoxScore Lab team game results (CC BY 4.0) for every season used in
the project into data/raw/. Re-run it to refresh the current season.

Usage:  python src/download_data.py
"""
import urllib.request

from data_prep import RAW_DIR

BASE_URL = "https://www.boxscorelab.com/downloads/{season}-team-game-results.csv"
SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for season in SEASONS:
        url = BASE_URL.format(season=season)
        dest = RAW_DIR / f"{season}-team-game-results.csv"
        req = urllib.request.Request(url, headers={"User-Agent": "nba-game-prediction/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        dest.write_bytes(data)
        print(f"{season}: {data.count(b'\n') - 1:,} team-game rows -> {dest.name}")


if __name__ == "__main__":
    main()
