"""Streamlit demo: NBA game win-probability predictor.

Run:  streamlit run app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from predict import DEFAULT_MODEL, load_team_games, predict_matchup  # noqa: E402

REPORTS = Path(__file__).parent / "reports"
MODELS = {"Logistic Regression (extended features)": "logreg_extended",
          "Random Forest (extended features)": "rf_extended",
          "Logistic Regression (proposal features)": "logreg_base",
          "Random Forest (proposal features)": "rf_base"}

st.set_page_config(page_title="NBA Win Predictor", page_icon="🏀", layout="wide")


@st.cache_data
def team_games():
    return load_team_games()


tg = team_games()
latest_season = tg.season.max()
teams = sorted(tg.loc[tg.season == latest_season, "team"].unique())
last_date = tg.game_date.max().date()

st.title("🏀 NBA Game Win Predictor")
st.caption(f"Pre-game win probabilities from team form only. Data: BoxScore Lab team game logs "
           f"2022-23 to {latest_season} (through {last_date}).")

tab_pred, tab_results, tab_past = st.tabs(["Predict a game", "Model results", "Past games (2025-26 test)"])

with tab_pred:
    c1, c2, c3 = st.columns(3)
    home = c1.selectbox("Home team", teams, index=teams.index("BOS") if "BOS" in teams else 0)
    away = c2.selectbox("Away team", teams, index=teams.index("NYK") if "NYK" in teams else 1)
    model_label = c3.selectbox("Model", list(MODELS), index=0)
    c4, c5, c6 = st.columns(3)
    game_date = c4.date_input("Game date", value=last_date + pd.Timedelta(days=1))
    home_rest = c5.slider(f"{home} days of rest", 0, 7, 1)
    away_rest = c6.slider(f"{away} days of rest", 0, 7, 1)

    if home == away:
        st.warning("Pick two different teams.")
    else:
        r = predict_matchup(home, away, game_date, {home: home_rest, away: away_rest},
                            MODELS[model_label], tg)
        m1, m2 = st.columns(2)
        m1.metric(f"{home} (home) win probability", f"{r['p_home']:.1%}")
        m2.metric(f"{away} (away) win probability", f"{r['p_away']:.1%}")
        st.progress(r["p_home"], text=f"{home} {r['p_home']:.0%}  |  {away} {r['p_away']:.0%}")
        fav = home if r["p_home"] >= 0.5 else away
        st.write(f"**Predicted winner: {fav}**")

        snap = r["snapshot"].rename(columns={
            "games_played": "Games played", "win_pct_season": "Season win %",
            "win_pct_last5": "Last-5 win %", "pts_for_avg": "Pts scored/g",
            "pts_against_avg": "Pts allowed/g", "net_rating_avg": "Net rating",
            "point_diff_last10": "Last-10 point diff", "efg_avg": "eFG%", "rest_days": "Rest days"})
        cols = ["Games played", "Season win %", "Last-5 win %", "Pts scored/g", "Pts allowed/g",
                "Net rating", "Last-10 point diff", "eFG%", "Rest days"]
        st.subheader("Team form going into this game")
        st.dataframe(snap[cols].T.round(3), use_container_width=True)
        if snap["Games played"].min() < 10:
            st.info("Early in the season: stats are based on fewer than 10 games, so predictions are less reliable.")

with tab_results:
    st.subheader("Held-out test season (2025-26) and current season so far (2026-27)")
    met = pd.read_csv(REPORTS / "metrics.csv")
    st.dataframe(met.round(4), use_container_width=True, hide_index=True)
    st.image(str(REPORTS / "figures" / "results.png"))

with tab_past:
    preds = pd.read_csv(REPORTS / "test_predictions_2025_26.csv")
    team = st.selectbox("Filter by team", ["All"] + teams)
    if team != "All":
        preds = preds[(preds.home_team == team) | (preds.away_team == team)]
    st.write(f"{len(preds)} games  |  model accuracy: **{preds.correct.mean():.1%}**  "
             f"(LogReg extended, trained on 2022-23 to 2024-25 only)")
    st.dataframe(preds.round(3), use_container_width=True, hide_index=True)
