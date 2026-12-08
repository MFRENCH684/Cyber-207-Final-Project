# Live X test (Matt)

Tests the Bot-or-Not XGBoost model on real, current X accounts via the X API v2.

## Scope and credit

- **Base work (Kevin):** `kevin_experiments.ipynb` on branch `kevin-experiments` (commit `b76db65`):
  the Gilani-2017 data preparation, engineered features and XGBoost model construction.
- **This branch (Matt, `matt-live-test`):** applies that model in a live setting. It only adds
  `live/` and `scripts/live_check.py`, plus a pointer in the top-level `README.md` and `.env` in
  `.gitignore`. The analysis is now merged into Part 4 (Section 18) of `kevin_experiments.ipynb`. It reads a redacted
  copy of the fetched profiles, `data/live/live_profiles.jsonl` (gitignored, team use only), so its numbers differ slightly from
  `results/` here (see the note in Section 18.3).
- **Also merged in (Akheem):** `adversarial_test.ipynb` and its files (`README_adversarial.md`), from
  `kevin-experiments` commit `22ffb78`. It is separate work and is not part of the live test.
- The live model reuses the notebook's XGBoost hyper-parameters and feature definitions, limited
  to the features the X API v2 still returns (see below).

## Why a retrained "live" model

The notebook model was trained on 2017 Twitter v1.1 user objects. The v2 API does not return
`geo_enabled`, `default_profile`, `has_extended_profile`, profile colours/background flags,
translation flags or `lang`, so `scripts/live_check.py` retrains XGBoost (same hyper-parameters
as the notebook) on the 34 features both sources share. `verified` is also left out of the primary
model: the 2026 paid check is not the 2017 legacy badge. A `live + verified` variant is scored for comparison.

On Gilani-2017 this costs almost nothing (`results/gilani_feature_set_comparison.csv`):

| Feature set                  | Features | Test AUC | 5-fold CV AUC |
| ---------------------------- | -------- | -------- | ------------- |
| notebook (all v1.1 features) | 51       | 0.835    | 0.860 ± 0.017 |
| live + verified              | 35       | 0.831    | 0.858 ± 0.013 |
| live (no verified)           | 34       | 0.833    | 0.858 ± 0.015 |

v2 → feature mapping: `like_count` → favourites, `following_count` → friends, `tweet_count` →
statuses; the last-post date is decoded from `most_recent_tweet_id` (no extra paid call); a default
avatar is detected from `default_profile_images` in the image URL. Account age is measured from the fetch time.

## Run it (Debian, from the repo root)

```bash
python3 -m venv .venv && .venv/bin/pip install pandas==3.1.2 numpy==2.5.5 scikit-learn==1.9.1 xgboost==3.4.1 requests
mkdir -p data/raw && curl -fsSL https://botometer.osome.iu.edu/bot-repository/datasets/gilani-2017/gilani-2017.tar.gz | tar -xz -C data/raw

.venv/bin/python scripts/live_check.py train                     # free: retrain + Gilani comparison
# add accounts to live/accounts.csv, and X_BEARER_TOKEN=... to .env (gitignored)
.venv/bin/python scripts/live_check.py fetch                     # free dry run: shows count and cost
.venv/bin/python scripts/live_check.py fetch --only 1 --confirm  # $0.01 check that like_count comes back
.venv/bin/python scripts/live_check.py fetch --confirm           # ~$0.01 per account, batched 100/request
.venv/bin/python scripts/live_check.py score                     # free: writes results/
<<<<<<< HEAD
.venv/bin/python scripts/live_check.py score --max-inactive-days 183  # free: active accounts only (_active183d files)
```

Every API response is cached in `data/live/` (gitignored), so no account is ever paid for twice.

## Side set: suspected AI-reply accounts

`live/suspected_ai_reply.csv` holds 55 accounts from blockedforaireply.com (plus a few added by hand,
marked in the notes column), a crowd-reported list of
accounts posting "AI reply spam" on X. They are labelled `suspected`, not `bot`: listing is not proof
of automation. They are kept out of the main bot/human metrics and scored on their own:

```bash
.venv/bin/python scripts/live_check.py fetch --accounts live/suspected_ai_reply.csv --confirm
.venv/bin/python scripts/live_check.py score --accounts live/suspected_ai_reply.csv
```

This writes `suspected_ai_reply_scores.csv` and `suspected_ai_reply_metrics.json` (share flagged as bot).

=======

```
Every API response is cached in `data/live/` (gitignored), so no account is ever paid for twice.

>>>>>>> 82e05fc (Add live X test: live-compatible XGBoost retrain, X API fetch, scoring)
## Outputs (`live/results/`)
- `live_scores.csv`: per-account bot probability (both models), prediction, and key stats.
- `live_metrics.json`: ROC-AUC with bootstrap CI, accuracy, precision, recall, confusion matrix.
- `live_unavailable.csv`: accounts the API did not return (suspended, deleted, renamed).
- `live_model_feature_importance.csv`, `gilani_feature_set_comparison.csv`.

## Caveats for the write-up
- Labels and model are from 2017; 2026 bots and X itself have changed, so expect a lower AUC than on Gilani.
- X's "Automated" label marks self-declared, mostly benign bots: a narrower group than Gilani's bots.
- With ~100 accounts the AUC confidence interval is wide (roughly ±0.08); report the CI.
```
