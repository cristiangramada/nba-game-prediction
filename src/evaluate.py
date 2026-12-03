"""Step 4 - Evaluation on held-out seasons.

1. Test season 2025-26 (never used for training or model selection): every
   model vs. two baselines (always pick the home team, Elo rating alone).
2. Bootstrap 95% confidence intervals for the test metrics.
3. Walk-forward evaluation: for each season from 2024-25 on, tune and train
   on earlier seasons only, then test on that season.
4. The current 2026-27 season so far as a "live" check.
Outputs go to reports/ (CSV tables) and reports/figures/ (charts).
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
from features import ELO_HOME, elo_win_prob
from train import (FEATURE_SETS, FIT_SEASONS, GRIDS, MODELS_DIR, TEST_SEASON, load_features,
                   load_summary, make_model, tune)

REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
LIVE_SEASON = "2026-27"
MODEL_NAMES = [f"{kind}_{fs}" for fs in FEATURE_SETS for kind in GRIDS]
N_BOOT, SEED = 2000, 0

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
    y, p = np.asarray(y), np.asarray(p)
    return {"accuracy": accuracy_score(y, p > 0.5), "log_loss": log_loss(y, p, labels=[0, 1]),
            "brier": brier_score_loss(y, p), "roc_auc": roc_auc_score(y, p) if p.std() > 0 else 0.5}


def baselines(part: pd.DataFrame, home_rate: float) -> dict:
    """Probabilities from the two non-ML baselines."""
    return {"baseline_home": np.full(len(part), home_rate),
            "elo_only": elo_win_prob(part["diff_elo"] + ELO_HOME)}


def bootstrap_ci(y, p, n=N_BOOT, seed=SEED) -> dict:
    """95% percentile intervals for accuracy and log loss (games resampled with replacement)."""
    y, p = np.asarray(y), np.clip(np.asarray(p), 1e-15, 1 - 1e-15)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    acc = ((p[idx] > 0.5) == y[idx]).mean(axis=1)
    ll = -(y[idx] * np.log(p[idx]) + (1 - y[idx]) * np.log(1 - p[idx])).mean(axis=1)
    return {"acc_lo": np.percentile(acc, 2.5), "acc_hi": np.percentile(acc, 97.5),
            "ll_lo": np.percentile(ll, 2.5), "ll_hi": np.percentile(ll, 97.5)}


def walk_forward(df: pd.DataFrame, summary: dict, names: list[str]) -> pd.DataFrame:
    """Repeat the whole train/validate/test recipe once per season, using only the past.

    For test season S: tune hyperparameters on the seasons before S (validating on
    the last one), refit on all seasons before S, then score S. Each fold needs two
    earlier seasons (one to train, one to validate), so the first fold tests 2024-25.
    """
    rows = []
    seasons = [s for s in sorted(df.season.unique()) if s != LIVE_SEASON]
    for i, season in enumerate(seasons):
        if i < 2:
            continue
        tune_tr, tune_va = df[df.season.isin(seasons[:i - 1])], df[df.season == seasons[i - 1]]
        fit, te = df[df.season.isin(seasons[:i])], df[df.season == season]
        row = {"test_season": season, "train_seasons": i}
        for name, p in baselines(te, fit.home_win.mean()).items():
            rows.append({**row, "model": name, **metrics(te.home_win, p)})
        for name in names:
            info = summary["models"][name]
            feats = FEATURE_SETS[info["feature_set"]]
            *_, params = tune(info["kind"], feats, tune_tr, tune_va)
            m = make_model(info["kind"], **params).fit(fit[feats], fit.home_win)
            p = m.predict_proba(te[feats])[:, 1]
            rows.append({**row, "model": name, "params": str(params), **metrics(te.home_win, p)})
    return pd.DataFrame(rows)


def main() -> None:
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    FIGS.mkdir(parents=True, exist_ok=True)
    df = load_features()
    summary = load_summary()
    best = summary["selected_model"]
    home_rate = df[df.season.isin(FIT_SEASONS)].home_win.mean()

    # ---------- 1. Test season + live season ----------
    rows, preds = [], {}
    for season in (TEST_SEASON, LIVE_SEASON):
        part = df[df.season == season]
        probs = baselines(part, home_rate)
        for name in MODEL_NAMES:
            b = joblib.load(MODELS_DIR / f"{name}.joblib")
            probs[name] = b["model"].predict_proba(part[b["features"]])[:, 1]
        for name, p in probs.items():
            rows.append({"season": season, "model": name, "games": len(part), **metrics(part.home_win, p)})
            preds[(season, name)] = p
    res = pd.DataFrame(rows)
    res.to_csv(REPORTS / "metrics.csv", index=False, lineterminator="\n")
    print(f"Selected model: {best}   (home-win rate in training seasons: {home_rate:.3f})\n")
    print(res.round(4).to_string(index=False))

    test = df[df.season == TEST_SEASON].copy()
    y = test.home_win.to_numpy()

    # ---------- 2. Bootstrap confidence intervals ----------
    ci_rows = []
    for name in ["baseline_home", "elo_only", "logreg_extended", best]:
        p = preds[(TEST_SEASON, name)]
        ci_rows.append({"model": name, **metrics(y, p), **bootstrap_ci(y, p)})
    ci = pd.DataFrame(ci_rows).drop_duplicates("model")
    ci.to_csv(REPORTS / "bootstrap_ci.csv", index=False, lineterminator="\n")
    print(f"\nBootstrap 95% CIs on {TEST_SEASON} ({N_BOOT} resamples):")
    for _, r in ci.iterrows():
        print(f"  {r.model:16s} acc {r.accuracy:.3f} [{r.acc_lo:.3f}, {r.acc_hi:.3f}]   "
              f"log loss {r.log_loss:.4f} [{r.ll_lo:.4f}, {r.ll_hi:.4f}]")
    # Paired difference: same resampled games for both models
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(y), size=(N_BOOT, len(y)))
    pa = np.clip(preds[(TEST_SEASON, best)], 1e-15, 1 - 1e-15)
    pb = np.clip(preds[(TEST_SEASON, "logreg_extended")], 1e-15, 1 - 1e-15)
    lla = -(y * np.log(pa) + (1 - y) * np.log(1 - pa))
    llb = -(y * np.log(pb) + (1 - y) * np.log(1 - pb))
    d = (lla[idx] - llb[idx]).mean(axis=1)
    print(f"  log loss change {best} vs logreg_extended: {(lla - llb).mean():+.4f} "
          f"[{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]  (negative = better)")

    # ---------- 3. Walk-forward ----------
    wf = walk_forward(df, summary, list(dict.fromkeys(["logreg_extended", best])))
    wf.to_csv(REPORTS / "walk_forward.csv", index=False, lineterminator="\n")
    print("\nWalk-forward (tune and train on earlier seasons only, test on the next):")
    print(wf.pivot(index="model", columns="test_season", values="log_loss").round(4))
    print(wf.pivot(index="model", columns="test_season", values="accuracy").round(3))

    # ---------- Test predictions + breakdowns for the selected model ----------
    test["p_home_win"] = preds[(TEST_SEASON, best)]
    test["predicted_winner"] = np.where(test.p_home_win > 0.5, test.home_team, test.away_team)
    test["actual_winner"] = np.where(test.home_win == 1, test.home_team, test.away_team)
    test["correct"] = test.predicted_winner == test.actual_winner
    out_cols = ["game_date", "home_team", "away_team", "home_points", "away_points",
                "p_home_win", "predicted_winner", "actual_winner", "correct"]
    test[out_cols].to_csv(REPORTS / "test_predictions_2025_26.csv", index=False, lineterminator="\n")

    gp = test[["home_games_played", "away_games_played"]].min(axis=1)
    test["phase"] = pd.cut(gp, [-1, 9, 29, 59, 100], labels=["0-9", "10-29", "30-59", "60+"])
    test["correct_ext"] = (preds[(TEST_SEASON, "logreg_extended")] > 0.5) == test.home_win
    phase = test.groupby("phase", observed=True).agg(
        games=("correct", "size"), selected=("correct", "mean"),
        logreg_extended=("correct_ext", "mean"), baseline=("home_win", "mean"))
    test["p_ext"] = preds[(TEST_SEASON, "logreg_extended")]
    test["p_base"] = home_rate
    for col, out in [("p_home_win", "selected_log_loss"), ("p_ext", "logreg_extended_log_loss"),
                     ("p_base", "baseline_log_loss")]:
        phase[out] = test.groupby("phase", observed=True).apply(
            lambda g, c=col: log_loss(g.home_win, g[c], labels=[0, 1]))
    phase.to_csv(REPORTS / "accuracy_by_phase.csv", lineterminator="\n")
    print("\nAccuracy by games already played (test season):\n", phase.round(3))

    conf = np.maximum(test.p_home_win, 1 - test.p_home_win)
    test["conf"] = pd.cut(conf, [0.5, 0.6, 0.7, 0.8, 1.0], labels=["50-60%", "60-70%", "70-80%", "80%+"])
    cb = test.groupby("conf", observed=True).agg(games=("correct", "size"), accuracy=("correct", "mean"))
    print("\nAccuracy by model confidence:\n", cb.round(3))

    b = joblib.load(MODELS_DIR / f"{best}.joblib")
    if b["kind"] == "logreg":
        coefs = pd.Series(b["model"][-1].coef_[0], index=b["features"]).sort_values()
        coefs.to_csv(REPORTS / "logreg_coefficients.csv", lineterminator="\n")
        print(f"\n{best} standardized coefficients:\n", coefs.round(3))

    # ---------- Figure: 3 panels ----------
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), constrained_layout=True)
    sel_label = best.replace("logreg", "LogReg").replace("gb", "GB").replace("rf", "RF").replace("_", " ")

    ax = axes[0]  # (a) test log loss for the main comparison
    show = ["baseline_home", "elo_only", "logreg_base", "logreg_extended", "logreg_full", "rf_full", "gb_full"]
    labels = ["Home\nbaseline", "Elo\nonly", "LogReg\nbase", "LogReg\next.", "LogReg\nfull", "RF\nfull", "GB\nfull"]
    t = res[res.season == TEST_SEASON].set_index("model").loc[show]
    colors = [GRAY, GRAY, BLUE, BLUE, BLUE, ORANGE, AQUA]
    bars = ax.bar(labels, t.log_loss, color=colors, width=0.62)
    for b_, name in zip(bars, show):
        b_.set_hatch("///" if name == "elo_only" else ""); b_.set_edgecolor("white"); b_.set_linewidth(0)
    for b_, v in zip(bars, t.log_loss):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", color=INK, fontsize=7.5)
    ax.set_ylim(0.58, 0.70); ax.set_ylabel("Log loss (lower is better)")
    ax.set_title("(a) 2025-26 test log loss"); ax.tick_params(axis="x", labelsize=7)

    ax = axes[1]  # (b) calibration of the selected model
    frac, mean_p = calibration_curve(test.home_win, test.p_home_win, n_bins=8, strategy="quantile")
    ax.plot([0, 1], [0, 1], ls="--", color=GRAY, lw=1, label="Perfect calibration")
    ax.plot(mean_p, frac, marker="o", ms=5, lw=2, color=BLUE, label=sel_label)
    ax.set_xlim(0.1, 0.95); ax.set_ylim(0.1, 0.95)
    ax.set_xlabel("Predicted P(home win)"); ax.set_ylabel("Actual home win rate")
    ax.set_title("(b) Probability calibration"); ax.legend(frameon=False, fontsize=7.5, loc="upper left")

    ax = axes[2]  # (c) log loss by season phase: did the cold-start fix help?
    x = np.arange(len(phase)); w = 0.27
    ax.bar(x - w, phase.baseline_log_loss, w, color=GRAY, label="Home baseline")
    ax.bar(x, phase.logreg_extended_log_loss, w, color=ORANGE, label="LogReg extended")
    ax.bar(x + w, phase.selected_log_loss, w, color=BLUE, label=sel_label)
    ax.set_xticks(x, phase.index); ax.set_xlabel("Games already played (min of both teams)")
    ax.set_ylim(0.45, 0.78); ax.set_ylabel("Log loss (lower is better)")
    ax.set_title("(c) Log loss by season phase"); ax.legend(frameon=False, fontsize=7, loc="upper right", ncol=1)
    fig.savefig(FIGS / "results.png", dpi=220)


if __name__ == "__main__":
    main()
