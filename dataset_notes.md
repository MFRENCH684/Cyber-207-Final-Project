# Dataset notes: what's actually in the bot datasets

*Checked 2026-12-01 by inspecting the downloaded files, not just the dataset descriptions.*

## TL;DR
- **The dataset we use has no tweet text.** The Kaggle dataset `hashemalsalmi/title-twitter-bot-dataset` is a re-upload of **gilani-2017** from the Botometer Bot Repository. Its Kaggle description mentions a `tweet_text` column, but the files contain only one **user profile snapshot** per account (name, handle, bio, counts, flags).
- So our models answer *"is this **account** a bot, judging by its profile?"*, not *"was this **tweet** written by a bot?"*. The write-up and presentation should say so explicitly.
- If we want real tweet content, **cresci-2017** (on the same Botometer site, no sign-up) is the best option.

## 1. gilani-2017 (our current dataset)

**Source:** <https://botometer.osome.iu.edu/bot-repository/datasets.html> → `datasets/gilani-2017/gilani-2017.tar.gz` (683 KB).
**Botometer's own description:** *"Manually annotated human and bot accounts. Labels and user objects."*

| File | Contents |
|---|---|
| `gilani-2017.tsv` | `account_id <TAB> bot/human`. 2,652 rows, including duplicate IDs. |
| `gilani-2017_tweets.json` | A list of 2,494 objects, each `{"created_at": ..., "user": {...}}`. `created_at` is the timestamp of the account's latest status, and `user` is the Twitter v1.1 user object. **There is no `text` / `full_text` / `tweet` field anywhere.** |

**Fields in the `user` object:** `name`, `screen_name`, `description`, `location`, `url` (plus `entities` URLs), `created_at`, `lang`, `time_zone`, `utc_offset`, `verified`, `protected`, `geo_enabled`, `default_profile`, `default_profile_image`, `profile_*` colors and image URLs, `statuses_count`, `followers_count`, `friends_count`, `favourites_count`, `listed_count`, and a few others.

Other facts:
- The Botometer tarball and the Kaggle files are **byte-for-byte identical**. There is no richer version on either site.
- **19 IDs carry conflicting labels** (both bot and human). We drop them, leaving **2,465 labelled accounts (1,071 bots)**.
- Accounts were sampled in popularity bands (~1K / 100K / 1M / 10M followers).
- The authors' data page (<https://www.cl.cam.ac.uk/~szuhg2/data.html>) is listed as the contact. It blocks automated fetches (HTTP 403), so it is **unchecked**. Open it in a browser to see whether the raw tweets from the original paper were ever released.
- Re-fetching the tweets from the IDs is not realistic: the Twitter/X API is paid now, and many of these accounts no longer exist.

**What we use instead of tweet text** (`kevin_experiments.ipynb`):
- **Profile free text** (name, handle, location, URL, bio) as the text input for TF-IDF and the LLMs.
- **Count-based activity features**: tweets/day = `statuses_count` ÷ account age, likes per tweet, and so on.

## 2. Other datasets on the Botometer Bot Repository

The datasets page builds its list with JavaScript from `datasets/index` and `datasets/<name>/info.json`. All 19 entries were checked. For the ones marked ✅ we inspected the archive contents directly. Large zips were listed via HTTP range requests, without downloading them in full.

### Datasets WITH tweet text

| Dataset | Size | What's inside | Notes |
|---|---|---|---|
| **cresci-2017** ✅ | 444 MB zip | Groups: `genuine_accounts`, `social_spambots_1–3`, `traditional_spambots_1–4`, `fake_followers`, plus `crowdflower_results`. Each group is a nested zip holding **`tweets.csv`** and `users.csv`. `tweets.csv` columns include `id, text, source, user_id, in_reply_to_*, retweeted_status_id, retweet_count, reply_count, favorite_count, num_hashtags, num_urls, num_mentions, timestamps`. | **Best candidate for adding tweet text.** Plain CSV, no sign-up, supports both tweet-level and account-level work. Tweets are ~2009–2016. Widely regarded as "easy" (many models score > 0.95), so cross-dataset testing is more informative than in-dataset scores. `genuine_accounts` alone is 209 MB compressed. |
| **cresci-2015** (partly checked) | 221 MB | Groups: `E13`, `TFP` (genuine), `FSF`, `INT`, `TWT` (fake followers bought from three vendors), each a `.csv.zip`. | Only the outer archive was listed. It comes from the same "Fake Project" release as cresci-2017, which ships `tweets.csv` + `users.csv` per group, but we have not confirmed that layout here. The task is fake follower vs. real, which is narrower than bot vs. human. |
| **caverlee-2011** (social honeypot) ✅ | 251 MB zip | `content_polluters_tweets.txt` (313 MB) and `legitimate_users_tweets.txt` (398 MB). Tab-separated: user ID, tweet ID, text, timestamp. Also account files and following counts over time. | Old (Dec 2009 – Aug 2010). Content polluters are spammers caught by honeypots, not bots in general. |
| **twibot-20** ✅ | 3 MB | JSON records with `ID`, `profile`, **`tweet`** (a list of recent tweet texts), `neighbor` and `domain`. | **Only a 100-account sample** is hosted here. The full dataset must be requested from the creators. It does include follower-graph neighbours. |

### Datasets WITHOUT tweet text

| Dataset | What's provided |
|---|---|
| twibot-22 ✅ | The hosted sample is only `id,label`. The full benchmark (with tweets and graph) must be requested from the creators. |
| varol-2017 ✅ | `id <TAB> label` only. |
| astroturf | 5 KB archive, so labels/IDs only. |
| midterm-2018 | "Labels and processed user objects". |
| verified-2019, botwiki-2019, cresci-rtbust-2019, political-bots-2019, botometer-feedback-2019, vendor-purchased-2019, celebrity-2019, pronbots-2019, cresci-stock-2018 | "Labels and user objects" (same format as gilani-2017). |
| kaiser | The server did not report a file size, so this one is unchecked. Per its description: 27 German bots, plus German and US parliamentarians. |

The datasets with user objects only are still useful for **cross-dataset generalization**: train on gilani-2017, test on e.g. `midterm-2018` or `botometer-feedback-2019` with the same profile features.

## 3. Implications for the project
1. **Framing.** The baseline report asks whether a model can tell from Twitter *content* that a bot wrote it. With gilani-2017, every result answers whether a model can tell from an account's *profile* that it is a bot. State this in the problem description and the limitations.
2. **Adding tweet text.** Use cresci-2017's `tweets.csv` + `users.csv`. That makes possible the comparison the baseline report wanted: LLM on tweet text vs. engineered account features, plus tweet-to-account aggregation.
3. **Generalization.** Profile-only Botometer sets can serve as out-of-distribution test sets for the models trained on gilani-2017.
4. **Licensing.** Botometer data is "for academic research only", subject to Twitter's content-redistribution terms. cresci data must keep its README disclaimer if redistributed. **Don't commit raw data to the repo** (`data/` is gitignored).
