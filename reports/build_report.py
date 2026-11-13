"""Builds the 2-page intermediate progress report PDF (11 pt, 1-inch margins)."""
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = Path(__file__).parent
OUT = HERE / "Cristian-Gramada-Progress-Report.pdf"
FIG = HERE / "figures"

body = ParagraphStyle("body", fontName="Helvetica", fontSize=11, leading=13.4, alignment=TA_LEFT, spaceAfter=3)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=1.5)
h = ParagraphStyle("h", parent=body, fontName="Helvetica-Bold", fontSize=11.5, spaceBefore=5, spaceAfter=2)
title = ParagraphStyle("title", parent=body, fontName="Helvetica-Bold", fontSize=13, leading=16, spaceAfter=1)
cap = ParagraphStyle("cap", parent=body, fontSize=11, leading=12.6, textColor=colors.HexColor("#333333"))
cell = ParagraphStyle("cell", parent=body, fontSize=11, leading=12.4, spaceAfter=0)


def P(text, style=body):
    return Paragraph(text, style)


def B(text):
    return Paragraph(text, bullet, bulletText="•")


m = pd.read_csv(HERE / "metrics.csv").set_index(["season", "model"])
test, live = "2025-26", "2026-27"


def row(label, model):
    a, b = m.loc[(test, model)], m.loc[(live, model)]
    return [P(label, cell), f"{a.accuracy:.1%}", f"{a.log_loss:.3f}", f"{a.roc_auc:.3f}", f"{b.accuracy:.1%}", f"{b.log_loss:.3f}"]


story = [
    P("NBA Game Outcome Prediction Using Machine Learning", title),
    P("Cristian Gramada | Intermediate Progress Report | November 12, 2026 | Applied project"),

    P("Project Idea and Current Goal", h),
    P("I am building an app that predicts each team's probability of winning an NBA regular-season game, "
      "using only information available before tipoff. The data pipeline, the trained models, and a "
      "Streamlit demo all work end to end. Next I will improve the model and the demo."),

    P("Current Methods / Pipeline", h),
    B("<b>Data:</b> BoxScore Lab team game results, 2022-23 to 2026-27 (through Nov. 11), 10,180 "
      "team-game rows paired into 5,079 home/away games."),
    B("<b>Features (pre-game only):</b> for each team, stats from earlier games in the same season. "
      "<i>Proposal set:</i> last-5 win %, average points scored, average points allowed, and days of rest. "
      "<i>Extended set:</i> those plus season win %, average net rating, last-10 point differential, "
      "effective FG %, and back-to-back flags. The model gets home-minus-away differences plus each "
      "team's rest. The target is whether the home team wins."),
    B("<b>Models:</b> scikit-learn Logistic Regression (with standardized inputs) and Random Forest, "
      "each trained on both feature sets."),
    B("<b>Evaluation:</b> a time-based split with no shuffling. I tune hyperparameters by training on "
      "2022-23 and 2023-24 and checking log loss on 2024-25. I then refit on 2022-23 through 2024-25 "
      "(3,685 games) and test on 2025-26 (1,225 games), which is never used for training or tuning. "
      "Metrics are accuracy, log loss, Brier score, and ROC AUC against an always-pick-the-home-team "
      "baseline. The 2026-27 games so far are an extra live check."),

    P("Implementation Progress (all code written and running)", h),
    B("<font face='Courier'>data_prep.py</font>: loads and validates the CSVs (no missing values, no "
      "duplicates, every result matches its score) and builds the home/away game table."),
    B("<font face='Courier'>features.py</font>: leak-free rolling features (each stat is shifted by one "
      "game, so a game never sees its own result). It also builds features for any future date, using the "
      "same code the training data uses."),
    B("<font face='Courier'>train.py</font> / <font face='Courier'>evaluate.py</font>: grid search, final "
      "fit, saved models (joblib), metrics, and figures. <font face='Courier'>run_pipeline.py</font> "
      "rebuilds everything from the raw data in under a minute."),
    B("<font face='Courier'>predict.py</font> (command line) and <font face='Courier'>app.py</font> "
      "(Streamlit demo, Figure 2)."),

    P("Current Results / Prototype Status", h),
]

tbl = Table(
    [["Model", "Test acc.", "Log loss", "AUC", "Live acc.", "Live LL"],
     row("Always pick home team", "baseline_home"),
     row("LogReg, proposal features", "logreg_base"),
     row("RF, proposal features", "rf_base"),
     row("<b>LogReg, extended (selected)</b>", "logreg_extended"),
     row("RF, extended", "rf_extended")],
    colWidths=[2.35 * inch, 0.85 * inch, 0.8 * inch, 0.6 * inch, 0.85 * inch, 0.75 * inch],
)
tbl.setStyle(TableStyle([
    ("FONT", (0, 0), (-1, -1), "Helvetica", 11), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 11),
    ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
    ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
    ("BACKGROUND", (0, 4), (-1, 4), colors.HexColor("#eaf2fc")),
    ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
]))
story += [
    tbl,
    P("Table 1. Test = held-out 2025-26 (1,225 games). Live = 2026-27 so far (169 games).", cap),
    Spacer(1, 3),
    Image(str(FIG / "results.png"), width=6.5 * inch, height=6.5 * inch * 3.0 / 10.5),
    P("Figure 1. (a) Test accuracy by model. (b) Predicted vs. actual home-win rate for the selected "
      "model. (c) Accuracy by how many games each team had already played.", cap),
    Spacer(1, 2),
    P("<b>Observations.</b> Every model beats the home baseline by about 12-13 accuracy points and cuts "
      "log loss from 0.687 to 0.60-0.61. The selected model (best validation log loss) is well calibrated "
      "(Fig. 1b). It is right 83% of the time when at least 80% confident (142 games), but only 55% in "
      "toss-ups. The largest weights are on net-rating difference and last-10 point differential, and "
      "back-to-backs hurt as expected. The extended features improved log loss only slightly (0.606 to "
      "0.604) and did not improve accuracy. Live 2026-27 accuracy is lower (64-65%) because teams have "
      "played only about 11 games."),
    Table([[Image(str(FIG / "app_screenshot.png"), width=3.5 * inch, height=3.5 * inch * 355 / 710),
            P("<b>Figure 2. Working Streamlit prototype.</b> The user picks home and away teams, a date, "
              "rest days, and a model. The app shows both win probabilities, each team's current form, "
              "the evaluation results, and every 2025-26 test prediction next to the actual result.", cap)]],
          colWidths=[3.6 * inch, 2.9 * inch],
          style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]),

    P("Challenges and Changes from the Proposal", h),
    B("<b>Leakage and train/serve mismatch:</b> I shift every rolling stat by one game, and the app "
      "uses the same feature function as training (verified identical on 36 past games)."),
    B("<b>Early-season cold start:</b> stats reset each season, so on opening night every matchup gets the "
      "same 54% home probability (Fig. 1c). I also fixed a bug where early-season dates were missing "
      "teams that had not played yet."),
    B("<b>Changes:</b> I added the extended features, a separate validation season for tuning, Brier and "
      "AUC metrics, and the live 2026-27 check. I dropped neutral-site games. BoxScore Lab had all the "
      "data I needed, so I did not use nba_api."),

    P("Next Steps", h),
    B("Fix the cold start by carrying over a weighted version of last season's ratings, and add an Elo "
      "rating feature."),
    B("Try one more model (gradient boosting), add bootstrap confidence intervals for the test metrics, "
      "and run a walk-forward evaluation across seasons."),
    B("Improve the app: fill rest days in from the schedule, explain each prediction (feature "
      "contributions), and refresh the 2026-27 data. Then prepare the final report and demo."),
]

doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=inch, rightMargin=inch, topMargin=inch,
                        bottomMargin=inch, title="NBA Game Outcome Prediction - Progress Report",
                        author="Cristian Gramada")
doc.build(story)
print("wrote", OUT)
