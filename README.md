# NBA Game Outcome Prediction

Predicts the probability that each team wins an NBA regular-season game, using only team stats from games played before tipoff.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

Data: [BoxScore Lab](https://www.boxscorelab.com/downloads/) team game results, 2022-23 to 2026-27, in `data/raw/` (licensed CC BY 4.0).

## Run

```bash
.venv/Scripts/python run_pipeline.py          # prep -> features -> train -> evaluate (run this first)
.venv/Scripts/python src/predict.py BOS NYK   # one prediction from the command line
.venv/Scripts/streamlit run app.py            # demo web app
```

## Layout

| File | Purpose |
|---|---|
| `src/data_prep.py` | load + validate CSVs, pair team rows into home/away games |
| `src/features.py` | leak-free pre-game rolling features, matchup snapshots for the app |
| `src/train.py` | Logistic Regression + Random Forest, tuned on 2024-25, fit on 2022-25 |
| `src/evaluate.py` | metrics on 2025-26 (test) and 2026-27 (live), figures |
| `src/predict.py` | predict any matchup |
| `app.py` | Streamlit demo |
| `reports/` | metrics, predictions, figures, progress report |
