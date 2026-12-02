#!/usr/bin/env python3
"""Live X test for the Bot-or-Not XGBoost model.

Three steps, run from the repo root:

  python scripts/live_check.py train            # retrain on Gilani-2017 with live-compatible features; free
  python scripts/live_check.py fetch            # dry run: shows what would be fetched and the cost
  python scripts/live_check.py fetch --confirm  # calls the X API (paid), caches every response
  python scripts/live_check.py score            # scores cached accounts against live/accounts.csv; free

Both fetch and score take --accounts PATH for a side list (default live/accounts.csv). Rows labelled
"suspected" are scored but kept out of the bot/human metrics; their results get the file's own prefix,
e.g. live/suspected_ai_reply.csv -> live/results/suspected_ai_reply_scores.csv.

Why a separate "live" model: the notebook's model was trained on Twitter v1.1 user objects (2017).
The X API v2 does not return several of those fields (geo_enabled, default_profile, lang, profile
colours, ...), so the model is retrained here on only the features both sources share.
"""
import argparse, json, math, os, re, sys, time
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"                 # Gilani-2017 (gitignored)
LIVE_CACHE = ROOT / "data" / "live"              # raw X API responses (gitignored)
MODEL_DIR = ROOT / "models"                      # trained live models (gitignored)
LIVE_DIR = ROOT / "live"                         # accounts.csv + results (committed)
RESULTS_DIR = LIVE_DIR / "results"
ACCOUNTS_CSV = LIVE_DIR / "accounts.csv"

SEED = 42
PRICE_PER_USER = 0.010                           # USD per user read, X pay-per-use (check the Developer Console)
API_URL = "https://api.x.com/2/users/by"
USER_FIELDS = ("created_at,description,entities,location,most_recent_tweet_id,profile_banner_url,"
               "profile_image_url,protected,public_metrics,url,verified,verified_type")
TWITTER_EPOCH_MS = 1288834974657                 # snowflake epoch: post IDs encode their creation time
HANDLE_RE = re.compile(r"^[A-Za-z0-9_]{1,15}$")

# ---------------------------------------------------------------------------------------------
# Feature engineering: copied from kevin_experiments.ipynb (section 7) so the live model sees the
# same definitions. Fields the v2 API cannot supply are marked NOTEBOOK_ONLY and left out of the
# live feature sets.
# ---------------------------------------------------------------------------------------------
EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
AUTO_KW = re.compile(r"\b(news|update[sd]?|feed|bot|automated|rss|daily|quotes?|official|alerts?|deals?|"
                     r"breaking|weather|jobs?|radio|tv|live|24/7|follow)\b", re.I)
NUM_COLS = ["followers_count", "friends_count", "statuses_count", "favourites_count", "listed_count"]
DEFAULT_LINK, DEFAULT_SIDEBAR = "1DA1F2", "C0DEED"
TOP_LANGS = ["en", "es", "ja", "ar", "pt", "tr", "fr"]
NOTEBOOK_ONLY = (["default_profile", "geo_enabled", "has_extended_profile", "profile_use_background_image",
                  "profile_background_tile", "is_translation_enabled", "translator", "default_link_color",
                  "default_sidebar_color"] + [f"lang_{l}" for l in TOP_LANGS])


def rel(p):
    p = Path(p)
    return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p


def entropy(s):
    s = str(s or "")
    if not s:
        return 0.0
    c = Counter(s); n = len(s)
    return -sum(v / n * math.log2(v / n) for v in c.values())


def sim(a, b):
    a = re.sub(r"[^a-z0-9]", "", str(a).lower()); b = re.sub(r"[^a-z0-9]", "", str(b).lower())
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def engineer(d, now):
    """Notebook features. `d` needs the v1.1-style columns; `now` is the crawl/fetch time."""
    F = pd.DataFrame(index=d.index)
    age = (now - d.created_at).dt.total_seconds() / 86400
    F["account_age_days"] = age
    F["days_since_last_status"] = (now - d.last_status_at).dt.total_seconds() / 86400
    for c in NUM_COLS:
        F[f"log_{c}"] = np.log1p(d[c])
    F["log_statuses_per_day"] = np.log1p(d.statuses_count / age.clip(lower=1))
    F["log_favs_per_day"] = np.log1p(d.favourites_count / age.clip(lower=1))
    F["log_followers_per_day"] = np.log1p(d.followers_count / age.clip(lower=1))
    F["log_follower_friend_ratio"] = np.log1p(d.followers_count) - np.log1p(d.friends_count)
    F["log_favs_per_status"] = np.log1p(d.favourites_count) - np.log1p(d.statuses_count)
    F["listed_per_1k_followers"] = d.listed_count / (d.followers_count / 1000 + 1)
    for c in ["verified", "default_profile", "default_profile_image", "geo_enabled", "has_extended_profile",
              "profile_use_background_image", "profile_background_tile", "is_translation_enabled"]:
        F[c] = d[c].astype("boolean").fillna(False).astype(int) if c in d else 0
    F["has_banner"] = d.profile_banner_url.notna().astype(int)
    F["has_url"] = d.expanded_url.notna().astype(int)
    F["has_location"] = d.location.fillna("").str.strip().ne("").astype(int)
    F["translator"] = d.translator_type.ne("none").astype(int) if "translator_type" in d else 0
    F["default_link_color"] = d.profile_link_color.eq(DEFAULT_LINK).astype(int) if "profile_link_color" in d else 0
    F["default_sidebar_color"] = (d.profile_sidebar_border_color.eq(DEFAULT_SIDEBAR).astype(int)
                                  if "profile_sidebar_border_color" in d else 0)
    sn, nm, ds = d.screen_name.fillna(""), d.name.fillna(""), d.description.fillna("")
    F["handle_len"] = sn.str.len(); F["handle_digits"] = sn.str.count(r"\d"); F["handle_underscores"] = sn.str.count("_")
    F["handle_entropy"] = sn.map(entropy); F["name_len"] = nm.str.len()
    F["name_handle_sim"] = [sim(a, b) for a, b in zip(nm, sn)]
    F["name_has_emoji"] = nm.str.contains(EMOJI_RE).astype(int)
    F["bio_len"] = ds.str.len(); F["bio_words"] = ds.str.split().str.len().fillna(0)
    F["bio_urls"] = ds.str.count(r"https?://"); F["bio_hashtags"] = ds.str.count("#"); F["bio_mentions"] = ds.str.count("@")
    F["bio_emoji"] = ds.str.count(EMOJI_RE); F["bio_upper_ratio"] = ds.str.count(r"[A-Z]") / ds.str.len().clip(lower=1)
    F["bio_entropy"] = ds.map(entropy); F["bio_auto_keywords"] = (ds + " " + nm).str.count(AUTO_KW)
    F["bio_has_pipe_or_bullets"] = ds.str.contains(r"[|•►▶]").astype(int)
    for l in TOP_LANGS:
        F[f"lang_{l}"] = d.lang.eq(l).astype(int) if "lang" in d else 0
    return F.astype(float)


def feature_sets(all_cols):
    live = [c for c in all_cols if c not in NOTEBOOK_ONLY and c != "verified"]
    return {
        "notebook (all v1.1 features)": list(all_cols),
        "live + verified": live + ["verified"],
        "live (no verified)": live,
    }


PRIMARY = "live (no verified)"   # the paid blue check of 2026 is not the legacy 2017 verified badge


def make_xgb():
    # same hyper-parameters as the notebook's make_xgb()
    return xgb.XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7,
                             min_child_weight=2, reg_lambda=1.0, eval_metric="logloss", random_state=SEED, n_jobs=8)


def bootstrap_auc_ci(y, p, n=1000):
    rng = np.random.default_rng(SEED); y = np.asarray(y); p = np.asarray(p); aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            aucs.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(aucs, [2.5, 97.5])


# ---------------------------------------------------------------------------------------------
# Gilani-2017 loading (same cleaning as notebook section 2)
# ---------------------------------------------------------------------------------------------
def load_gilani():
    tsv, js = DATA_DIR / "gilani-2017.tsv", DATA_DIR / "gilani-2017_tweets.json"
    if not tsv.exists() or not js.exists():
        sys.exit(f"Gilani-2017 not found in {DATA_DIR}. See README for the download step.")
    labels = pd.read_csv(tsv, sep="\t", header=None, names=["id", "label"])
    conflict = labels.groupby("id").label.nunique()
    labels = labels[~labels.id.isin(set(conflict[conflict > 1].index))].drop_duplicates("id")
    recs = []
    for r in json.loads(js.read_text(encoding="utf-8")):
        u = dict(r["user"]); u["last_status_at"] = r["created_at"]
        urls = (u.get("entities") or {}).get("url", {}).get("urls", [])
        u["expanded_url"] = urls[0].get("expanded_url") if urls else None
        recs.append(u)
    df = pd.DataFrame(recs).merge(labels, on="id", how="inner")
    df["y"] = (df.label == "bot").astype(int)
    for c in ("created_at", "last_status_at"):
        df[c] = pd.to_datetime(df[c], format="%a %b %d %H:%M:%S %z %Y")
    return df, df.last_status_at.max()


def cmd_train(args):
    df, crawl = load_gilani()
    FEAT = engineer(df, crawl)
    print(f"Gilani-2017: {len(df)} labelled accounts ({df.y.sum()} bots), crawl date ~ {crawl.date()}")
    sets = feature_sets(FEAT.columns)
    idx_trf, idx_te = train_test_split(df.index, test_size=0.20, stratify=df.y, random_state=SEED)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED + 1).split(df.index, df.y))
    rows = []
    for name, cols in sets.items():
        X = FEAT[cols]
        p_te = make_xgb().fit(X.loc[idx_trf], df.y[idx_trf]).predict_proba(X.loc[idx_te])[:, 1]
        lo, hi = bootstrap_auc_ci(df.y[idx_te], p_te)
        fold_auc = []
        for tr, va in folds:
            m = make_xgb().fit(X.iloc[tr], df.y.iloc[tr])
            fold_auc.append(roc_auc_score(df.y.iloc[va], m.predict_proba(X.iloc[va])[:, 1]))
        rows.append(dict(feature_set=name, n_features=len(cols), test_auc=round(roc_auc_score(df.y[idx_te], p_te), 4),
                         test_auc_ci=f"[{lo:.3f}, {hi:.3f}]", cv5_mean_auc=round(np.mean(fold_auc), 4),
                         cv5_std_auc=round(np.std(fold_auc), 4)))
        print(f"  {name:<30s} {len(cols):>2d} feats | test AUC {rows[-1]['test_auc']:.3f} [{lo:.3f}, {hi:.3f}]"
              f" | 5-fold CV {np.mean(fold_auc):.3f} ± {np.std(fold_auc):.3f}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "gilani_feature_set_comparison.csv", index=False)

    # final live models: fit on all of Gilani
    MODEL_DIR.mkdir(exist_ok=True)
    for name in ("live (no verified)", "live + verified"):
        cols = sets[name]
        m = make_xgb().fit(FEAT[cols], df.y)
        slug = "live_xgb" if name == PRIMARY else "live_xgb_verified"
        m.save_model(MODEL_DIR / f"{slug}.json")
        (MODEL_DIR / f"{slug}.features.json").write_text(json.dumps(cols))
        imp = pd.Series(m.feature_importances_, index=cols).sort_values(ascending=False)
        if name == PRIMARY:
            imp.rename("gain_importance").round(4).to_csv(RESULTS_DIR / "live_model_feature_importance.csv",
                                                          index_label="feature")
    print(f"Saved models to {rel(MODEL_DIR)}/ and comparison to "
          f"{rel(RESULTS_DIR / 'gilani_feature_set_comparison.csv')}")


# ---------------------------------------------------------------------------------------------
# X API fetch (paid) with a disk cache so no account is ever fetched twice
# ---------------------------------------------------------------------------------------------
<<<<<<< HEAD
LABELS = ["bot", "human", "suspected"]


def read_accounts(path=ACCOUNTS_CSV):
    path = Path(path)
    if not path.exists():
        sys.exit(f"{rel(path)} not found.")
    acc = pd.read_csv(path, dtype=str, comment="#").fillna("")
    acc["handle"] = acc.handle.str.strip().str.lstrip("@")
    acc["expected_label"] = acc.expected_label.str.strip().str.lower()
    bad = acc[~acc.handle.str.match(HANDLE_RE) | ~acc.expected_label.isin(LABELS)]
    if len(bad):
        sys.exit(f"Invalid rows in {path.name} (handle must be 1-15 of A-Z 0-9 _, label {'|'.join(LABELS)}):\n"
                 + bad.to_string())
    dup = acc.handle.str.lower().duplicated(keep=False)
    if dup.any():
        sys.exit(f"Duplicate handles in {path.name}:\n" + acc[dup].to_string())
=======
def read_accounts():
    if not ACCOUNTS_CSV.exists():
        sys.exit(f"{rel(ACCOUNTS_CSV)} not found.")
    acc = pd.read_csv(ACCOUNTS_CSV, dtype=str, comment="#").fillna("")
    acc["handle"] = acc.handle.str.strip().str.lstrip("@")
    acc["expected_label"] = acc.expected_label.str.strip().str.lower()
    bad = acc[~acc.handle.str.match(HANDLE_RE) | ~acc.expected_label.isin(["bot", "human"])]
    if len(bad):
        sys.exit("Invalid rows in accounts.csv (handle must be 1-15 of A-Z 0-9 _, label bot|human):\n"
                 + bad.to_string())
    dup = acc.handle.str.lower().duplicated(keep=False)
    if dup.any():
        sys.exit("Duplicate handles in accounts.csv:\n" + acc[dup].to_string())
>>>>>>> 82e05fc (Add live X test: live-compatible XGBoost retrain, X API fetch, scoring)
    return acc


def cache_path(handle):
    return LIVE_CACHE / "users" / f"{handle.lower()}.json"


def load_token():
    tok = os.environ.get("X_BEARER_TOKEN")
    env = ROOT / ".env"
    if not tok and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[7:]
            if line.startswith("X_BEARER_TOKEN="):
                tok = line.split("=", 1)[1].strip().strip("'\"")
    if not tok:
        sys.exit("X_BEARER_TOKEN is not set. Add a line X_BEARER_TOKEN=... to .env (it is gitignored).")
    return tok


def cmd_fetch(args):
<<<<<<< HEAD
    acc = read_accounts(args.accounts)
=======
    acc = read_accounts()
>>>>>>> 82e05fc (Add live X test: live-compatible XGBoost retrain, X API fetch, scoring)
    todo = [h for h in acc.handle if not cache_path(h).exists()]
    if args.only:
        todo = todo[:args.only]
    cached = len(acc) - len([h for h in acc.handle if not cache_path(h).exists()])
<<<<<<< HEAD
    print(f"{len(acc)} accounts in {Path(args.accounts).name} | {cached} already cached | {len(todo)} to fetch")
=======
    print(f"{len(acc)} accounts in accounts.csv | {cached} already cached | {len(todo)} to fetch")
>>>>>>> 82e05fc (Add live X test: live-compatible XGBoost retrain, X API fetch, scoring)
    if not todo:
        print("Nothing to fetch."); return
    print(f"Estimated cost: {len(todo)} x ${PRICE_PER_USER:.3f} = ${len(todo) * PRICE_PER_USER:.2f} "
          f"in {math.ceil(len(todo) / 100)} request(s)")
    if not args.confirm:
        print("Dry run: nothing was sent. Re-run with --confirm to call the X API."); return

    import requests
    token = load_token()
    (LIVE_CACHE / "users").mkdir(parents=True, exist_ok=True)
    (LIVE_CACHE / "responses").mkdir(parents=True, exist_ok=True)
    for i in range(0, len(todo), 100):
        batch = todo[i:i + 100]
        r = requests.get(API_URL, params={"usernames": ",".join(batch), "user.fields": USER_FIELDS},
                         headers={"Authorization": f"Bearer {token}"}, timeout=30)
        fetched_at = datetime.now(timezone.utc).isoformat()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"text": r.text}
        (LIVE_CACHE / "responses" / f"{stamp}_{i // 100}.json").write_text(
            json.dumps({"status": r.status_code, "fetched_at": fetched_at, "body": body}, indent=1))
        if r.status_code != 200:
            sys.exit(f"X API returned HTTP {r.status_code}: {json.dumps(body)[:800]}")
        found = {u["username"].lower(): u for u in body.get("data", [])}
        for h in batch:
            u = found.get(h.lower())
            if u is not None:
                cache_path(h).write_text(json.dumps({"fetched_at": fetched_at, "user": u}, indent=1))
        missing = {e.get("value", "").lower(): e for e in body.get("errors", [])}
        for h in batch:
            if h.lower() not in found:
                e = missing.get(h.lower(), {})
                cache_path(h).write_text(json.dumps({"fetched_at": fetched_at, "user": None,
                                                     "error": e.get("detail") or e.get("title") or "not returned"}))
        print(f"  request {i // 100 + 1}: {len(found)} found, {len(batch) - len(found)} not available")
        if found:
            pm = next(iter(found.values())).get("public_metrics", {})
            if "like_count" not in pm:
                print("  WARNING: public_metrics has no like_count. Likes-per-post features will be missing; "
                      f"fields returned: {sorted(pm)}")
        remaining = r.headers.get("x-rate-limit-remaining")
        if remaining is not None and i + 100 < len(todo) and int(remaining) == 0:
            time.sleep(max(0, int(r.headers.get("x-rate-limit-reset", time.time())) - time.time()) + 1)
    print(f"Cached under {rel(LIVE_CACHE)}/ (gitignored). Re-running never re-fetches these.")


# ---------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------
def snowflake_time(post_id):
    try:
        return pd.Timestamp((int(post_id) >> 22) + TWITTER_EPOCH_MS, unit="ms", tz="UTC")
    except (TypeError, ValueError):
        return pd.NaT


def v2_to_v1(u, fetched_at):
    """Map a v2 user object onto the v1.1 column names the feature code expects."""
    pm = u.get("public_metrics") or {}
    url_ents = ((u.get("entities") or {}).get("url") or {}).get("urls") or []
    created = pd.Timestamp(u["created_at"])
    last = snowflake_time(u.get("most_recent_tweet_id") or u.get("most_recent_post_id"))
    return dict(
        screen_name=u.get("username", ""), name=u.get("name", ""), description=u.get("description", ""),
        location=u.get("location"), created_at=created,
        # never posted: treat the account as dormant since creation
        last_status_at=last if pd.notna(last) else created,
        followers_count=pm.get("followers_count", np.nan), friends_count=pm.get("following_count", np.nan),
        statuses_count=pm.get("tweet_count", pm.get("post_count", np.nan)),
        favourites_count=pm.get("like_count", np.nan), listed_count=pm.get("listed_count", np.nan),
        verified=bool(u.get("verified")), verified_type=u.get("verified_type"),
        default_profile_image="default_profile_images" in (u.get("profile_image_url") or ""),
        profile_banner_url=u.get("profile_banner_url"),
        expanded_url=(url_ents[0].get("expanded_url") if url_ents else None) or (u.get("url") or None),
        protected=bool(u.get("protected")), fetched_at=pd.Timestamp(fetched_at),
    )


def cmd_score(args):
<<<<<<< HEAD
    acc = read_accounts(args.accounts)
    stem = Path(args.accounts).stem
    prefix = ("live" if stem == "accounts" else stem) + (f"_active{args.max_inactive_days}d" if args.max_inactive_days else "")
=======
    acc = read_accounts()
>>>>>>> 82e05fc (Add live X test: live-compatible XGBoost retrain, X API fetch, scoring)
    rows, unavailable = [], []
    for h, lab in zip(acc.handle, acc.expected_label):
        p = cache_path(h)
        if not p.exists():
            continue
        c = json.loads(p.read_text())
        if c.get("user") is None:
            unavailable.append(dict(handle=h, expected_label=lab, reason=c.get("error", "")))
            continue
        rows.append(dict(handle=h, expected_label=lab, **v2_to_v1(c["user"], c["fetched_at"])))
    not_fetched = len(acc) - len(rows) - len(unavailable)
    if not rows:
        sys.exit("No cached profiles to score. Run `fetch --confirm` first.")
    d = pd.DataFrame(rows)
    if d.favourites_count.isna().all():
        print("WARNING: no like counts in the API data; likes-based features are NaN (XGBoost treats as missing).")
    now = d.fetched_at.max()
    F = engineer(d, now)
    for slug in ("live_xgb", "live_xgb_verified"):
        if not (MODEL_DIR / f"{slug}.json").exists():
            sys.exit("Trained live models not found. Run `train` first.")
        cols = json.loads((MODEL_DIR / f"{slug}.features.json").read_text())
        m = xgb.XGBClassifier(); m.load_model(MODEL_DIR / f"{slug}.json")
        d[f"p_bot_{'verified' if 'verified' in slug else 'live'}"] = m.predict_proba(F[cols])[:, 1]
<<<<<<< HEAD
    d["y"] = (d.expected_label == "bot").astype(int)          # "suspected" rows are excluded from metrics below
    n_dropped_inactive = 0
    if args.max_inactive_days:
        keep = (F.days_since_last_status <= args.max_inactive_days).to_numpy()
        n_dropped_inactive = int((~keep).sum())
        d, F = d[keep].reset_index(drop=True), F[keep].reset_index(drop=True)
        print(f"Leaving out {n_dropped_inactive} accounts with no post in the last {args.max_inactive_days} days")
=======
    d["y"] = (d.expected_label == "bot").astype(int)
>>>>>>> 82e05fc (Add live X test: live-compatible XGBoost retrain, X API fetch, scoring)
    d["predicted"] = np.where(d.p_bot_live >= args.threshold, "bot", "human")

    out_cols = ["handle", "expected_label", "predicted", "p_bot_live", "p_bot_verified", "verified", "verified_type",
                "protected", "followers_count", "friends_count", "statuses_count", "favourites_count", "listed_count"]
    out = d[out_cols].copy()
    out["account_age_years"] = (F.account_age_days / 365).round(1)
    out["posts_per_day"] = (d.statuses_count / F.account_age_days.clip(lower=1)).round(2)
    out["likes_per_post"] = (d.favourites_count / d.statuses_count.clip(lower=1)).round(3)
    out["days_since_last_post"] = F.days_since_last_status.round(0)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.sort_values("p_bot_live", ascending=False).round({"p_bot_live": 4, "p_bot_verified": 4}).to_csv(
<<<<<<< HEAD
        RESULTS_DIR / f"{prefix}_scores.csv", index=False)
    if unavailable:
        pd.DataFrame(unavailable).to_csv(RESULTS_DIR / f"{prefix}_unavailable.csv", index=False)

    sus = d[d.expected_label == "suspected"]
    d = d[d.expected_label != "suspected"]

    metrics = dict(scored_at=now.isoformat(), threshold=args.threshold, n_scored=len(d) + len(sus),
                   n_bots=int(d.y.sum()), n_humans=int((1 - d.y).sum()), n_suspected=len(sus),
                   n_unavailable=len(unavailable), n_not_fetched=not_fetched,
                   max_inactive_days=args.max_inactive_days, n_dropped_inactive=n_dropped_inactive)
    print(f"Scored {len(d) + len(sus)} accounts ({d.y.sum()} bot / {(1 - d.y).sum()} human / {len(sus)} suspected); "
          f"{len(unavailable)} unavailable, {not_fetched} not fetched yet")
    if len(sus):
        metrics["suspected"] = {}
        for col, name in (("p_bot_live", "live (no verified)"), ("p_bot_verified", "live + verified")):
            flagged = int((sus[col] >= args.threshold).sum())
            metrics["suspected"][name] = dict(flagged_as_bot=flagged, share_flagged=round(flagged / len(sus), 4),
                                              median_p_bot=round(float(sus[col].median()), 4))
            print(f"  suspected, {name:<20s} flagged as bot {flagged}/{len(sus)} ({flagged / len(sus):.0%}), "
                  f"median p_bot {sus[col].median():.3f}")
    if len(d) and d.y.nunique() == 2:
=======
        RESULTS_DIR / "live_scores.csv", index=False)
    if unavailable:
        pd.DataFrame(unavailable).to_csv(RESULTS_DIR / "live_unavailable.csv", index=False)

    metrics = dict(scored_at=now.isoformat(), threshold=args.threshold, n_scored=len(d), n_bots=int(d.y.sum()),
                   n_humans=int((1 - d.y).sum()), n_unavailable=len(unavailable), n_not_fetched=not_fetched)
    print(f"Scored {len(d)} accounts ({d.y.sum()} bot / {(1 - d.y).sum()} human); "
          f"{len(unavailable)} unavailable, {not_fetched} not fetched yet")
    if d.y.nunique() == 2:
>>>>>>> 82e05fc (Add live X test: live-compatible XGBoost retrain, X API fetch, scoring)
        for col, name in (("p_bot_live", "live (no verified)"), ("p_bot_verified", "live + verified")):
            yhat = (d[col] >= args.threshold).astype(int)
            lo, hi = bootstrap_auc_ci(d.y, d[col])
            tn, fp, fn, tp = confusion_matrix(d.y, yhat, labels=[0, 1]).ravel()
            metrics[name] = dict(roc_auc=round(roc_auc_score(d.y, d[col]), 4), auc_ci=[round(lo, 3), round(hi, 3)],
                                 accuracy=round(accuracy_score(d.y, yhat), 4),
                                 precision=round(precision_score(d.y, yhat, zero_division=0), 4),
                                 recall=round(recall_score(d.y, yhat), 4), f1=round(f1_score(d.y, yhat), 4),
                                 confusion=dict(tp=int(tp), fn=int(fn), fp=int(fp), tn=int(tn)))
            mm = metrics[name]
            print(f"  {name:<20s} AUC {mm['roc_auc']:.3f} [{lo:.3f}, {hi:.3f}] | acc {mm['accuracy']:.3f} "
                  f"| bots caught {tp}/{tp + fn} | humans flagged {fp}/{fp + tn}")
<<<<<<< HEAD
    elif len(d):
        print("  Only one class scored so far; AUC needs both bots and humans.")
    (RESULTS_DIR / f"{prefix}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Wrote {rel(RESULTS_DIR)}/{prefix}_scores.csv and {prefix}_metrics.json")
=======
    else:
        print("  Only one class scored so far; AUC needs both bots and humans.")
    (RESULTS_DIR / "live_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Wrote {rel(RESULTS_DIR)}/live_scores.csv and live_metrics.json")
>>>>>>> 82e05fc (Add live X test: live-compatible XGBoost retrain, X API fetch, scoring)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train", help="retrain live-compatible XGBoost on Gilani-2017 (free)")
    f = sub.add_parser("fetch", help="fetch accounts.csv profiles from the X API (paid only with --confirm)")
    f.add_argument("--confirm", action="store_true", help="actually call the API and spend credits")
    f.add_argument("--only", type=int, default=0, help="fetch only the first N uncached accounts (e.g. 1 for a test)")
    s = sub.add_parser("score", help="score cached profiles (free)")
    s.add_argument("--threshold", type=float, default=0.5)
<<<<<<< HEAD
    s.add_argument("--max-inactive-days", type=int, default=0,
                   help="score only accounts that posted within N days (e.g. 183); results get an _active<N>d suffix")
    for p in (f, s):
        p.add_argument("--accounts", default=str(ACCOUNTS_CSV),
                       help="account list to use (default live/accounts.csv); e.g. live/suspected_ai_reply.csv")
=======
>>>>>>> 82e05fc (Add live X test: live-compatible XGBoost retrain, X API fetch, scoring)
    args = ap.parse_args()
    {"train": cmd_train, "fetch": cmd_fetch, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
