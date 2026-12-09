# Bot or Not: Project Summary

Cyber 207 final project. Can a model tell a bot account from a human one by its profile, can an attacker get past it, and does it still work on X today?

*Snapshot of the repository as of 2026-12-08. The full analysis, with code and figures, is in `kevin_experiments.ipynb`; the numbers below are taken from it and from `results/` and `live/results/`.*

## Who did what

| Part | Owner | Where |
|---|---|---|
| Data preparation, feature engineering, classical ML and LLM experiments, error analysis, conclusions | Kevin | `kevin_experiments.ipynb` (Parts 1–3, 19), `results/`, `dataset_notes.md` |
| Adversarial robustness: evasion attacks and two defenses | Akheem | `adversarial_test.ipynb`, `README_adversarial.md`; merged into notebook Section 17 |
| Live test on current X accounts via the X API v2 | Matt | `scripts/live_check.py`, `live/`; merged into notebook Section 18 |

## Data

- **Gilani-2017** (Botometer Bot Repository; same files as the Kaggle `hashemalsalmi/title-twitter-bot-dataset`): manually labelled Twitter accounts.
- After dropping 19 IDs with conflicting labels: **2,465 accounts (1,071 bots)**, split leak-free into train / validation / test (493 test accounts).
- **One profile snapshot per account, no tweet text** (see `dataset_notes.md`). So every model here answers "is this *account* a bot, judging by its profile?", not "was this *tweet* written by a bot?".
- Inputs used: profile free text (name, handle, location, URL, bio) and 51 engineered features (posting rate, likes per post, account age, network ratios, profile flags, name/bio stylometry).

## Results on Gilani-2017

Held-out test set (493 accounts), ROC-AUC with 95% bootstrap CI (`results/results_table.csv`):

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

Most important features (SHAP, feature-group ablation): **posts per day, likes per post, total posts**. Dropping the activity/temporal group costs the most AUC.

## Security evaluation

### Adversarial robustness (Akheem, Section 17)

Threshold fixed so 5% of humans are flagged; share of the 214 test bots still caught (`results/adversarial_results.csv`):

| Attack | Cost | Baseline | Defense 1: hard-to-fake features | Defense 2: adversarial training |
|---|---|---|---|---|
| No attack | – | 48% | 41% | 47% |
| Pad likes to human median + clean profile | cheap | **19%** | 41% | 86%* |
| Randomized likes + cleanup | cheap | 21% | 41% | 49% |
| Post half as much | costly | 31% | 26% | 30% |

- Cheap profile edits more than halve detection for the baseline model.
- Defense 1 is immune to every cheap edit, at a cost of about 0.013 test AUC.
- *Defense 2's high scores on the exact attacks it trained on reflect learning the attack's fingerprint; against a randomized attack it holds about 50%.
- Posting less beats all three models.
- Framework mapping: MITRE ATLAS AML.T0015 (Evade AI Model), AML.T0043.003, AML.M0003 (Model Hardening); OWASP ML01:2023 (Input Manipulation).

### Live test on X, December 2026 (Matt, Section 18)

- The X API v2 no longer returns 16 of the 2017 v1.1 fields (`default_profile`, `geo_enabled`, `lang`, colour flags, ...), and `verified` now means the paid check. XGBoost was retrained on the **34 features both APIs share**: test AUC 0.833 vs 0.838 for all 51, so almost nothing is lost.
- 101 accounts fetched once, 3–5 December 2026, about $1.50 in API fees in total (cached, never fetched twice):
  - **Labelled set (45):** 18 self-declared bots (alert bots, feeds, a year-progress bar) and 27 hand-checked humans.
  - **Side set (56):** crowd-reported "AI reply" accounts from blockedforaireply.com, labelled *suspected*, kept out of the AUCs.

| Live result | XGBoost (34 features) | Profile-text LLM |
|---|---|---|
| All 45 labelled accounts | AUC **0.85** [0.73, 0.96]; 13/18 bots caught, 7/27 humans flagged | 0.92 [0.83, 0.99] |
| 28 active accounts (posted in last 6 months; only 4 bots) | AUC 0.82 [0.51, 1.00]; 3/4 bots caught | – |
| Suspected AI-reply side set: share flagged | 18–20% | 38% |

- XGBoost transfers to 2026 accounts at about its 2017 level, but 14 of the 18 live bots are dormant, and dormancy looks bot-like.
- False alarms are heavy posters who rarely like (e.g. Rainmaker1973, thegrugq, troyhunt): the same likes-per-post weakness the adversarial attacks exploit.
- The LLM's higher score mostly comes from the bots *declaring* automation in their name or bio (14/18 bots vs 1/27 humans). The live set tests honest bots, not covert ones.
- Suspected AI-reply accounts post and like at human rates, so profile statistics miss most of them. Catching LLM-driven accounts likely needs their post text, which Gilani-2017 does not have.
- Small samples: treat live numbers as directions, not measurements.

Script results are in `live/results/`; the notebook's Section 18 uses a redacted copy of the profiles, so its numbers differ by ≤ 0.01 AUC.

## Recommendations

1. Use **engineered behavioural features + gradient boosting** as the backbone: strongest single model, trains in seconds on a CPU, explainable, language-independent, and it survives the move to the X API v2.
2. Add a **LoRA-tuned small LLM as a second opinion** and blend it in (about 7 GPU-minutes, under 2.5 GB VRAM).
3. If using an LLM, **write the engineered features into its input**: worth +0.09 AUC, more than a bigger model or more examples.
4. For deployment against adaptive attackers, **prefer hard-to-fake features** (Defense 1) and expect cheap evasion otherwise.

## Limitations

- Profile snapshots only, no tweet text; 2017 labels and accounts.
- The live labelled set is small (45 accounts, 4 active bots) and made of self-declared bots, so confidence intervals are wide.
- Live labels were checked by hand but are not ground truth; the AI-reply list is crowd-reported.

## Reproducing

- Notebook setup and GPU notes: `README.md`.
- Adversarial test: `README_adversarial.md` (CPU only, under a minute).
- Live test: `live/README.md`. Fetching from the X API is paid (about $0.01 per account) and needs a bearer token in `.env`; scoring cached profiles is free.
- The raw data (`data/raw/`), fetched profiles (`data/live/`) and model caches are gitignored.
