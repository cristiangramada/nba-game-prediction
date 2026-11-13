"""Step 4 - Evaluation on held-out seasons.

Test season 2025-26 was never used for training or hyperparameter choice.
The current 2026-27 season (games so far) is scored as a "live" check.
"""
import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from data_prep import ROOT
from train import FIT_SEASONS, MODELS_DIR, TEST_SEASON, load_features

REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
LIVE_SEASON = "2026-27"
MODEL_NAMES = ["logreg_base", "rf_base", "logreg_extended", "rf_extended"]

# Chart styling (validated categorical palette, recessive axes)
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#ebeae6",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlecolor": INK,
})


def metrics(y, p) -> dict:
    return {"accuracy": accuracy_score(y, p > 0.5), "log_loss": log_loss(y, p),
            "brier": brier_score_loss(y, p), "roc_auc": roc_auc_score(y, p) if p.std() > 0 else 0.5}


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    df = load_features()
    home_rate = df[df.season.isin(FIT_SEASONS)].home_win.mean()

    rows, preds = [], {}
    for season in (TEST_SEASON, LIVE_SEASON):
        part = df[df.season == season]
        base_p = np.full(len(part), home_rate)
        rows.append({"season": season, "model": "baseline_home", **metrics(part.home_win, base_p)})
        for name in MODEL_NAMES:
            b = joblib.load(MODELS_DIR / f"{name}.joblib")
            p = b["model"].predict_proba(part[b["features"]])[:, 1]
            rows.append({"season": season, "model": name, **metrics(part.home_win, p)})
            preds[(season, name)] = p
    res = pd.DataFrame(rows)
    res.to_csv(REPORTS / "metrics.csv", index=False)
    print(f"Baseline home-win probability (from training seasons): {home_rate:.3f}\n")
    print(res.round(4).to_string(index=False))

    best = "logreg_extended"
    test = df[df.season == TEST_SEASON].copy()
    test["p_home_win"] = preds[(TEST_SEASON, best)]
    test["predicted_winner"] = np.where(test.p_home_win > 0.5, test.home_team, test.away_team)
    test["actual_winner"] = np.where(test.home_win == 1, test.home_team, test.away_team)
    test["correct"] = test.predicted_winner == test.actual_winner
    out_cols = ["game_date", "home_team", "away_team", "home_points", "away_points",
                "p_home_win", "predicted_winner", "actual_winner", "correct"]
    test[out_cols].to_csv(REPORTS / "test_predictions_2025_26.csv", index=False)

    # Accuracy by season phase (how many games the teams had played)
    gp = test[["home_games_played", "away_games_played"]].min(axis=1)
    test["phase"] = pd.cut(gp, [-1, 9, 29, 59, 100], labels=["0-9", "10-29", "30-59", "60+"])
    phase = test.groupby("phase", observed=True).agg(games=("correct", "size"), accuracy=("correct", "mean"))
    phase["baseline"] = test.groupby("phase", observed=True).home_win.mean()
    print("\nAccuracy by games already played (test season):\n", phase.round(3))
    phase.to_csv(REPORTS / "accuracy_by_phase.csv")

    # Confidence buckets: is the model more accurate when it is more confident?
    conf = np.maximum(test.p_home_win, 1 - test.p_home_win)
    test["conf"] = pd.cut(conf, [0.5, 0.6, 0.7, 0.8, 1.0], labels=["50-60%", "60-70%", "70-80%", "80%+"])
    cb = test.groupby("conf", observed=True).agg(games=("correct", "size"), accuracy=("correct", "mean"))
    print("\nAccuracy by model confidence:\n", cb.round(3))

    # ---------- Figure: 3 panels ----------
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), constrained_layout=True)

    # (a) Test accuracy by model
    ax = axes[0]
    t = res[res.season == TEST_SEASON].set_index("model").loc[["baseline_home"] + MODEL_NAMES]
    labels = ["Home\nbaseline", "LogReg\nbase", "RF\nbase", "LogReg\next.", "RF\next."]
    colors = [GRAY, BLUE, ORANGE, BLUE, ORANGE]
    bars = ax.bar(labels, t.accuracy * 100, color=colors, width=0.6)
    for b_, hatch in zip(bars, ["", "", "", "///", "///"]):
        b_.set_hatch(hatch); b_.set_edgecolor("white"); b_.set_linewidth(0)
    for b_, v in zip(bars, t.accuracy * 100):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", color=INK, fontsize=8)
    ax.set_ylim(50, 70); ax.set_ylabel("Accuracy (%)")
    ax.set_title("(a) 2025-26 test accuracy"); ax.tick_params(axis="x", labelsize=7.5)

    # (b) Calibration of the best model
    ax = axes[1]
    frac, mean_p = calibration_curve(test.home_win, test.p_home_win, n_bins=8, strategy="quantile")
    ax.plot([0, 1], [0, 1], ls="--", color=GRAY, lw=1, label="Perfect calibration")
    ax.plot(mean_p, frac, marker="o", ms=5, lw=2, color=BLUE, label="LogReg extended")
    ax.set_xlim(0.1, 0.95); ax.set_ylim(0.1, 0.95)
    ax.set_xlabel("Predicted P(home win)"); ax.set_ylabel("Actual home win rate")
    ax.set_title("(b) Probability calibration"); ax.legend(frameon=False, fontsize=7.5, loc="upper left")

    # (c) Accuracy by season phase
    ax = axes[2]
    x = np.arange(len(phase))
    ax.bar(x - 0.18, phase.accuracy * 100, 0.34, color=BLUE, label="LogReg extended")
    ax.bar(x + 0.18, phase.baseline * 100, 0.34, color=GRAY, label="Home baseline")
    ax.set_xticks(x, phase.index); ax.set_xlabel("Games already played (min of both teams)")
    ax.set_ylim(40, 80); ax.set_ylabel("Accuracy (%)")
    ax.set_title("(c) Accuracy by season phase"); ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.savefig(FIGS / "results.png", dpi=220)

    # Feature weights of the logistic regression (standardized inputs)
    b = joblib.load(MODELS_DIR / f"{best}.joblib")
    coefs = pd.Series(b["model"][-1].coef_[0], index=b["features"]).sort_values()
    coefs.to_csv(REPORTS / "logreg_coefficients.csv")
    print("\nLogReg extended standardized coefficients:\n", coefs.round(3))


if __name__ == "__main__":
    main()
