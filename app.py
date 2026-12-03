"""Streamlit demo: NBA game win-probability predictor.

Run:  streamlit run app.py
"""
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from features import team_snapshot  # noqa: E402
from predict import (explain, load_team_games, predict_from_snapshot,  # noqa: E402
                     selected_model, with_rest)

REPORTS = ROOT / "reports"
KIND_LABELS = {"logreg": "LogReg", "rf": "Random Forest", "gb": "Gradient Boosting"}
SET_LABELS = {"full": "full features", "extended": "extended features", "base": "proposal features"}

st.set_page_config(page_title="NBA Win Predictor", page_icon="🏀", layout="wide")


@st.cache_data
def team_games():
    return load_team_games()


@st.cache_data
def snapshot(game_date):
    """Every team's pre-game features for a game on this date (cached per date)."""
    return team_snapshot(team_games(), game_date)


def model_options() -> dict:
    """Label -> model name, with the validation-selected model first."""
    summary = json.loads((ROOT / "models" / "validation_summary.json").read_text())
    best = summary["selected_model"]
    names = [best] + [n for n in summary["models"] if n != best]
    opts = {}
    for n in names:
        info = summary["models"][n]
        label = f"{KIND_LABELS[info['kind']]} ({SET_LABELS[info['feature_set']]})"
        opts[("★ " if n == best else "") + label] = n
    return opts


tg = team_games()
latest_season = tg.season.max()
teams = sorted(tg.loc[tg.season == latest_season, "team"].unique())
last_date = tg.game_date.max().date()
models = model_options()
best = selected_model()

st.title("🏀 NBA Game Win Predictor")
st.caption(f"Pre-game win probabilities from team form and Elo ratings. Data: BoxScore Lab team "
           f"game logs 2022-23 to {latest_season} (through {last_date}).")

tab_pred, tab_results, tab_past = st.tabs(["Predict a game", "Model results", "Past games (2025-26 test)"])

with tab_pred:
    c1, c2, c3 = st.columns(3)
    home = c1.selectbox("Home team", teams, index=teams.index("BOS") if "BOS" in teams else 0)
    away = c2.selectbox("Away team", teams, index=teams.index("NYK") if "NYK" in teams else 1)
    model_label = c3.selectbox("Model", list(models), index=0,
                               help="★ = model with the best validation log loss")
    model_name = models[model_label]

    c4, c5, c6 = st.columns(3)
    game_date = c4.date_input("Game date", value=last_date + pd.Timedelta(days=1), min_value=last_date)
    snap = snapshot(pd.Timestamp(game_date))
    # Rest days default to the days since each team's last game (from the schedule so far)
    home_rest = c5.slider(f"{home} days of rest", 0, 7, int(snap.loc[home, "rest_days"]),
                          key=f"rest_{home}_{game_date}", help="Auto-filled from the team's last game")
    away_rest = c6.slider(f"{away} days of rest", 0, 7, int(snap.loc[away, "rest_days"]),
                          key=f"rest_{away}_{game_date}", help="Auto-filled from the team's last game")

    if home == away:
        st.warning("Pick two different teams.")
    else:
        r = predict_from_snapshot(with_rest(snap, {home: home_rest, away: away_rest}), home, away, model_name)
        m1, m2 = st.columns(2)
        m1.metric(f"{home} (home) win probability", f"{r['p_home']:.1%}")
        m2.metric(f"{away} (away) win probability", f"{r['p_away']:.1%}")
        st.progress(r["p_home"], text=f"{home} {r['p_home']:.0%}  |  {away} {r['p_away']:.0%}")
        st.write(f"**Predicted winner: {home if r['p_home'] >= 0.5 else away}**")

        left, right = st.columns(2)
        with left:
            st.subheader("Why this prediction?")
            ex = explain(model_name, r["features"])
            if ex is None:
                st.info("Explanations are available for the Logistic Regression models "
                        "(their prediction is a sum of one term per feature).")
            else:
                ex = ex.head(8).assign(favors=lambda d: d["effect"].map(lambda e: home if e >= 0 else away))
                chart = alt.Chart(ex).mark_bar(cornerRadiusEnd=3).encode(
                    x=alt.X("effect:Q", title=f"← favors {away}   |   favors {home} →"),
                    y=alt.Y("feature:N", sort=None, title=None,
                            axis=alt.Axis(labelLimit=260, labelFontSize=12, labelOverlap=False)),
                    color=alt.Color("favors:N", scale=alt.Scale(domain=[home, away],
                                                                range=["#2a78d6", "#eb6834"]),
                                    legend=alt.Legend(title="Favors", orient="bottom")),
                    tooltip=["feature", alt.Tooltip("value:Q", format=".3f"),
                             alt.Tooltip("effect:Q", format="+.3f")],
                ).properties(height=alt.Step(28))
                st.altair_chart(chart, width="stretch")
                st.caption(f"Each bar is how much one feature moved the log-odds of a {home} win, "
                           f"compared with an average matchup in the training data.")

        with right:
            st.subheader("Team form going into this game")
            form = r["snapshot"].rename(columns={
                "games_played": "Games played", "elo": "Elo rating", "win_pct_season": "Season win %",
                "win_pct_last5": "Last-5 win %", "pts_for_avg": "Pts scored/g",
                "pts_against_avg": "Pts allowed/g", "net_rating_avg": "Net rating",
                "point_diff_last10": "Last-10 point diff", "efg_avg": "eFG%", "rest_days": "Rest days"})
            cols = ["Games played", "Elo rating", "Season win %", "Last-5 win %", "Pts scored/g",
                    "Pts allowed/g", "Net rating", "Last-10 point diff", "eFG%", "Rest days"]
            st.dataframe(form[cols].T.round(3), width="stretch")
        if snap.loc[[home, away], "games_played"].min() < 10:
            st.info("Early in the season: current-season stats cover fewer than 10 games, so the full-feature "
                    "models lean on Elo and last season's results.")

with tab_results:
    st.subheader("Held-out test season (2025-26) and current season so far (2026-27)")
    st.image(str(REPORTS / "figures" / "results.png"))
    met = pd.read_csv(REPORTS / "metrics.csv")
    st.dataframe(met.round(4), width="stretch", hide_index=True)
    st.subheader("95% bootstrap confidence intervals (2025-26)")
    st.dataframe(pd.read_csv(REPORTS / "bootstrap_ci.csv").round(4), width="stretch", hide_index=True)
    st.subheader("Walk-forward: tune and train on earlier seasons only, test on the next")
    wf = pd.read_csv(REPORTS / "walk_forward.csv")
    st.dataframe(wf.pivot(index="model", columns="test_season", values="log_loss").round(4),
                 width="stretch")

with tab_past:
    preds = pd.read_csv(REPORTS / "test_predictions_2025_26.csv")
    team = st.selectbox("Filter by team", ["All"] + teams)
    if team != "All":
        preds = preds[(preds.home_team == team) | (preds.away_team == team)]
    st.write(f"{len(preds)} games  |  model accuracy: **{preds.correct.mean():.1%}**  "
             f"({best}, trained on 2022-23 to 2024-25 only)")
    st.dataframe(preds.round(3), width="stretch", hide_index=True)
