# NBA Game Outcome Prediction

Predicts each team's probability of winning an NBA regular-season game, using only information available before tipoff: recent team form, season stats, rest, and Elo ratings. Includes a Streamlit web app that predicts any matchup and explains the prediction.

![Streamlit demo](reports/figures/app.png)

## Results (held-out 2025-26 season, 1,225 games)

| Model | Accuracy | Log loss | ROC AUC |
|---|---|---|---|
| Always pick the home team (baseline) | 55.4% | 0.687 | 0.500 |
| Elo rating only (baseline) | 67.6% | 0.606 | 0.739 |
| Logistic Regression, proposal features | 68.2% | 0.606 | 0.734 |
| Logistic Regression, extended features | 67.6% | 0.604 | 0.736 |
| **Logistic Regression, full features (selected)** | **68.8%** | **0.595** | **0.742** |
| Random Forest, full features | 69.5% | 0.597 | 0.743 |
| Gradient Boosting, full features | 68.1% | 0.598 | 0.737 |

The final model was chosen by log loss on the 2024-25 validation season, before the test season was scored. Bootstrap 95% confidence intervals, walk-forward results, and a breakdown by season phase are in [`reports/`](reports/). All nine models are listed in `reports/metrics.csv`.

## Requirements

- Python 3.13 (tested). The pinned NumPy needs Python 3.12 or newer.
- Packages, pinned in [`requirements.txt`](requirements.txt): pandas, numpy, scikit-learn, matplotlib, joblib, streamlit, altair, pytest

## How to run

**1. Create a virtual environment and install the dependencies**

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2-5. Build, predict, run the app, and test** (same commands on every OS, with the environment active)

```bash
# 2. Build everything: data prep -> features -> training -> evaluation (~30 s)
python run_pipeline.py
#    or refresh the data from BoxScore Lab first:
#    python run_pipeline.py --download

# 3. Predict one game from the command line
python src/predict.py BOS NYK                    # home team first; default date = day after the data ends
python src/predict.py LAL DEN --date 2026-12-05 --model rf_full

# 4. Launch the demo app (opens http://localhost:8501)
streamlit run app.py

# 5. Run the tests (after step 2)
python -m pytest
```

`run_pipeline.py` must run before the app or `predict.py`, because they load the trained models from `models/` and the processed data from `data/processed/`. Neither folder is committed.

## Where the code is

| Stage | File | What it does |
|---|---|---|
| Data | [`src/download_data.py`](src/download_data.py) | Downloads the season CSVs into `data/raw/` |
| Data | [`src/data_prep.py`](src/data_prep.py) | Validates the CSVs and pairs the two team rows of each game into one home/away game |
| Features | [`src/features.py`](src/features.py) | Leak-free pre-game features, Elo ratings, last-season blend, and matchup snapshots for prediction |
| **Training** | [`src/train.py`](src/train.py) | Grid search for 3 models × 3 feature sets on a time-based split, then saves the models and picks the best one |
| Evaluation | [`src/evaluate.py`](src/evaluate.py) | Test and live metrics, baselines, bootstrap CIs, walk-forward evaluation, and figures |
| **Inference** | [`src/predict.py`](src/predict.py) | Predicts any matchup and explains the logistic regression's prediction feature by feature |
| **Demo** | [`app.py`](app.py) | Streamlit app |
| Tests | [`tests/test_pipeline.py`](tests/test_pipeline.py) | Checks for leakage and that prediction-time features match training features |
| Orchestration | [`run_pipeline.py`](run_pipeline.py) | Runs every step in order |

## How it works

1. **Data:** [BoxScore Lab](https://www.boxscorelab.com/downloads/) team game results, 2022-23 to 2026-27 (CC BY 4.0). That's about 10,500 team-game rows, paired into about 5,200 games. Neutral-site games (11) are dropped because they have no home team.
2. **Features:** each team is described only by games played *before* the one being predicted. Rolling stats are shifted by one game, and Elo is read before the game updates it. The model gets home-minus-away differences plus each team's rest:
   - *base* (from the proposal): last-5 win %, points scored and allowed per game, rest days
   - *extended*: adds season win %, net rating, last-10 point differential, effective FG %, and back-to-back flags
   - *full*: the extended set, except that season win % and net rating are blended with last season's values (last season counts as 10 games and fades out). It also adds an Elo rating that carries over between seasons. Both changes fix the early-season "cold start", where every matchup used to look even.
3. **Training:** a time-based split with no shuffling. Hyperparameters are tuned on 2022-23 and 2023-24 and checked against 2024-25. The models are then refit on 2022-23 through 2024-25 and tested on 2025-26. The 2026-27 games so far are an extra live check.
4. **Evaluation:** accuracy, log loss, Brier score, and ROC AUC; 2,000-sample bootstrap confidence intervals; and walk-forward testing. Each walk-forward fold retunes the hyperparameters of the two compared models using only earlier seasons: tune on the seasons before the test season, refit, then test. A fold needs one season to train and one to validate, so the folds test 2024-25 and 2025-26.

## Limitations

- Team-level stats only: injuries, trades, and lineup changes are not modeled.
- The Elo and last-season-blend settings are standard values chosen by hand, not tuned.
- The choice of model family and feature set was made on 2024-25, so the walk-forward folds compare those two chosen models rather than repeating that choice in every fold.
- `predict.py --date` only accepts dates after the training seasons (2025-26 on), because the saved models have already seen earlier games.
