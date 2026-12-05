# Live X test: slide content (Matt)

Slide-ready text for the live test section. Numbers come from `live/results/` (scored 2026-12-05).
Each slide has the on-slide text, then speaker notes.

---

## Slide 1: Does the model work on today's X?

**On the slide**
- Took Kevin's XGBoost bot model (trained on 2017 Gilani data) and ran it on live X accounts
- X API v2 no longer returns some 2017 fields, so we retrained on the **34 features both share**
- Cost of dropping those fields on the 2017 data: almost none (5-fold CV AUC **0.858** vs **0.860**)
- Pulled 45 labelled accounts (18 bots, 27 humans) + 56 suspected AI-reply accounts; **$1.46** in API fees

**Speaker notes**
- Same feature code and hyperparameters as Kevin's notebook; only the features the v2 API can't
  supply were left out (profile colours, geo, language, default-profile flags).
- Bots are accounts that describe themselves as automated (alert bots, quake feeds, year-progress
  bar). Humans are named individuals we checked by hand. Brands, meme pages and reply-farm-looking
  accounts were removed.
- The most important features are still posting rate, total posts and likes per post.

---

## Slide 2: Results

**On the slide**

| Test set | Bots / humans | AUC (95% CI) | Bots caught | Humans flagged |
|---|---|---|---|---|
| All accounts | 18 / 27 | **0.85** (0.73–0.96) | 13 / 18 | 7 / 27 |
| Active accounts only | 4 / 24 | **0.82** (0.51–1.00) | 3 / 4 | 6 / 24 |
| Suspected AI-reply accounts | 56 | n/a | 11 / 56 flagged (20%) | n/a |

- On 2017 test data the same model scored 0.83, so live performance is in the same range
- But 14 of 18 bots have stopped posting, and inactivity helps the model

**Speaker notes**
- "Active" means posted in the last 6 months. With only 4 active bots the interval runs from
  coin-flip (0.51) to perfect, so treat it as a direction, not a measurement.
- Threshold 0.5. Adding the "verified" field gives a similar AUC and fewer false alarms
  (4 of 27 humans instead of 7).

---

## Slide 3: What it gets wrong, and what that means

**On the slide**
- **False alarms: heavy posters who rarely like.** Rainmaker1973 (86 posts/day), thegrugq,
  troyhunt, journalists posting clips. The model treats high volume + low likes as bot-like
- **Missed bot: year_progress.** Posts every few days, human-like likes
- **Modern AI-reply accounts get through:** only 20% flagged. They look like normal users on
  profile statistics
- Links to Akheem's adversarial test: likes per post is the weak spot, both for evasion and for
  false alarms

**Speaker notes**
- A 2017 profile-statistics model detects old-style scheduled bots, not 2026 AI accounts that post
  at human rates. Catching those likely needs content features (what they write). The Gilani data
  has profile metadata only, no post text, so that would need a new labelled dataset.
- Limitations: small sample (4 active bots), bot labels not yet confirmed against X's
  "Automated by" label, humans skew towards public figures, AI-reply list is crowd-reported.
