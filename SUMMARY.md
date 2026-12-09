# Bot or Not: Project Summary

Our Cyber 207 final project asks three questions. Can a model tell a bot account from a human one by its profile? Can a bot operator get past it? And does it still work on X today?

The full analysis, with code and figures, is in `kevin_experiments.ipynb`. The numbers below come from it and from `results/` and `live/results/`, as of December 8, 2026.

## Team

- **Kevin** prepared the data, engineered the features, ran the classical ML and LLM experiments and wrote the conclusions (`kevin_experiments.ipynb`, `results/`, `dataset_notes.md`).
- **Akheem** tested how bots can evade the model and tried two defenses (`adversarial_test.ipynb`, `README_adversarial.md`; notebook Section 17).
- **Matt** ran the model on live X accounts through the X API v2 (`scripts/live_check.py`, `live/`; notebook Section 18).

## Data

- **Gilani-2017** (Botometer Bot Repository; same files as the Kaggle `hashemalsalmi/title-twitter-bot-dataset`): manually labelled Twitter accounts.
- We dropped 19 IDs with conflicting labels, which leaves **2,465 accounts (1,071 bots)**. We split them into train, validation and test sets (493 test accounts) so that no account appears in more than one.
- The data has **one profile snapshot per account and no tweet text** (see `dataset_notes.md`). So our models answer "is this *account* a bot, judging by its profile?", not "was this *tweet* written by a bot?".
- The models use the profile text (name, handle, location, URL, bio) and 51 features we built from the profile (posting rate, likes per post, account age, network ratios, profile flags, name and bio style).

## Results on Gilani-2017

Every model was scored on the same 493 held-out test accounts. ROC-AUC with 95% bootstrap CI (`results/results_table.csv`):

| Model | Test AUC |
|---|---|
| Blend: XGBoost + Qwen3.5-0.8B LoRA (profile text) | **0.859** [0.827, 0.892] |
| Qwen3.5-0.8B LoRA (engineered features written as text) | 0.851 [0.817, 0.881] |
| **XGBoost (engineered features)** | 0.838 [0.802, 0.874] |
| Qwen3.5-2B QLoRA 4-bit (engineered text) | 0.832 |
| LogReg (engineered features) | 0.808 |
| Qwen3.5-0.8B LoRA (profile text) | 0.766 |
| Qwen3.5-0.8B LoRA (raw JSON as-is) | 0.762 |
| Qwen3.5-2B 6-shot prompt | 0.749 |
| TF-IDF + LR (profile text) | 0.684 |
| Qwen3.5-2B 0-shot prompt | 0.59–0.62 |
| Majority class | 0.500 |

5-fold cross-validation over all 2,465 accounts (`results/cv5_results.csv`): XGBoost 0.861, best blend 0.870 (paired ΔAUC +0.008 [+0.002, +0.014]).

### Hypotheses

| # | Hypothesis | Verdict |
|---|---|---|
| H1 | Engineered features carry most of the signal | Supported (strongly): activity features alone reach 0.82 |
| H2 | Engineered features + boosting beat an LLM given raw JSON | Supported (strongly): 0.838 vs 0.762 |
| H3 | A LoRA-tuned LLM on profile text beats TF-IDF | Supported (modestly): 0.766 vs 0.684 |
| H4 | Zero/few-shot prompting is only modestly better than chance | Supported: 0.59–0.75, badly calibrated |
| H5 | LLM + engineered features beat either alone | Supported (small but significant) |
| H6 | A bot operator can cheaply evade the feature model | Supported (see below) |

The features that matter most (by SHAP and by dropping feature groups) are **posts per day, likes per post and total posts**. Removing the activity features hurts the model more than removing any other group.

## Security evaluation

### Adversarial robustness (Section 17)

We fixed the threshold so that 5% of humans get flagged, then measured how many of the 214 test bots each model still catches (`results/adversarial_results.csv`):

| Attack | Cost | Baseline | Defense 1: hard-to-fake features | Defense 2: adversarial training |
|---|---|---|---|---|
| No attack | – | 48% | 41% | 47% |
| Pad likes to human median + clean profile | cheap | **19%** | 41% | 86%* |
| Randomized likes + cleanup | cheap | 21% | 41% | 49% |
| Post half as much | costly | 31% | 26% | 30% |

- Cheap profile edits more than halve what the baseline model catches.
- Defense 1 ignores every cheap edit, and costs only about 0.013 test AUC.
- *Defense 2 scores high on the attacks it was trained on because it learned their fingerprint. Against a randomized attack it catches about 50%.
- Posting less beats all three models.
- We mapped this to MITRE ATLAS AML.T0015 (Evade AI Model), AML.T0043.003, AML.M0003 (Model Hardening); OWASP ML01:2023 (Input Manipulation).

### Live test on X, December 2026 (Section 18)

- The X API v2 no longer returns 16 of the 2017 fields (`default_profile`, `geo_enabled`, `lang`, colour flags and others), and `verified` now means the paid check. So we retrained XGBoost on the **34 features both APIs share**. It scores 0.833 test AUC against 0.838 with all 51, so we lose almost nothing.
- We fetched 101 accounts between December 3 and 5, 2026, for about $1.50 in API fees. Each account was fetched once and cached.
  - **Labelled set (45):** 18 bots that say they're automated (alert bots, feeds, a year-progress bar) and 27 humans we checked by hand.
  - **Side set (56):** accounts reported as "AI reply" bots on blockedforaireply.com. Being on that list doesn't prove automation, so we label them *suspected* and leave them out of the AUCs.

| Live result | XGBoost (34 features) | Profile-text LLM |
|---|---|---|
| All 45 labelled accounts | AUC **0.85** [0.73, 0.96]; 13/18 bots caught, 7/27 humans flagged | 0.92 [0.83, 0.99] |
| 28 active accounts (posted in last 6 months; only 4 bots) | AUC 0.82 [0.51, 1.00]; 3/4 bots caught | – |
| Suspected AI-reply side set: share flagged | 18–20% | 38% |

- XGBoost does about as well on 2026 accounts as it did on the 2017 data. But 14 of our 18 live bots have stopped posting, and the model reads inactivity as a bot sign.
- Its false alarms are people who post a lot and rarely like anything (for example Rainmaker1973, thegrugq, troyhunt). That's the same likes-per-post weak spot the adversarial attacks use.
- The LLM scores higher mostly because our live bots *say* they're automated in their name or bio (14 of 18 bots, against 1 of 27 humans). So this set tests honest bots, not hidden ones.
- The suspected AI-reply accounts post and like at human rates, so profile statistics miss most of them. Catching them would likely need what they write, and the Gilani data has no post text.
- The samples are small, so we read the live numbers as directions, not measurements.

The script results are in `live/results/`. Notebook Section 18 uses a redacted copy of the profiles, so its numbers differ by up to 0.01 AUC.

## Recommendations

1. Build on **engineered behaviour features and gradient boosting (XGBoost)**. It's the strongest single model, trains in seconds on a CPU, is easy to explain, works in any language, and still works with the X API v2.
2. Add a **small LoRA-tuned LLM as a second opinion** and blend the two scores. It takes about 7 GPU-minutes and under 2.5 GB of VRAM.
3. If you use an LLM, **write the engineered features into its input**. That added 0.09 AUC, more than a bigger model or more examples did.
4. Against attackers who adapt, **use features that are hard to fake** (Defense 1). Otherwise, expect cheap edits to get bots through.

## Limitations

- We only have profile snapshots, with no tweet text, and the labels and accounts are from 2017.
- The live labelled set is small (45 accounts, only 4 of them active bots) and its bots all say they're bots, so the confidence intervals are wide.
- We checked the live labels by hand, but they aren't ground truth, and the AI-reply list is crowd-reported.

## Reproducing

- Notebook setup and GPU notes: `README.md`.
- Adversarial test: `README_adversarial.md` (CPU only, under a minute).
- Live test: `live/README.md`. Fetching from the X API costs about $0.01 per account and needs a bearer token in `.env`. Scoring profiles that are already cached is free.
- The raw data (`data/raw/`), fetched profiles (`data/live/`) and model caches are gitignored, so they aren't in the repo.
