# Adversarial test (Akheem)

`adversarial_test.ipynb` checks how easily a bot operator can get past our XGBoost model by editing the bot's profile, and tests two defenses. It uses Kevin's data loading, 51 features and XGBoost settings, so the numbers line up with `kevin_experiments.ipynb`.

## Run it
Same setup as Kevin's README. The data goes in `data/raw/` (`gilani-2017.tsv`, `gilani-2017_tweets.json`). It only needs pandas, numpy, scikit-learn, xgboost and matplotlib, all already in `requirements.txt`. No GPU, runs in under a minute.

## Files
- `adversarial_test.ipynb`: the experiment, with outputs saved
- `results/adversarial_recall.png`: chart for slide 9
- `results/adversarial_results.csv`: full results table

## Reading the chart
Every bar shows the same thing: the % of the 214 test bots the model still catches, with the threshold fixed so 5% of real humans get flagged. Bar color = which model (gray baseline, blue Defense 1, orange Defense 2). Longer bars are better for the defender. Compare each row to the "No attack" row at the top.

## Short version
- Padding likes to the human level plus a free profile cleanup cuts bots caught from 45% to about 21%.
- Defense 1 (only features that are hard to fake) isn't affected by any of the cheap attacks and gives up a little clean accuracy.
- Defense 2 (adversarial training) holds about 50% against a randomized attack. Its 79% and 86% scores come from learning our attack's fingerprint, so don't quote them as real robustness.
- Posting less beats all three models.

## Framework mapping
MITRE ATLAS AML.T0015 (Evade AI Model), AML.T0043.003 (Craft Adversarial Data: Manual Modification), AML.M0003 (Model Hardening). OWASP ML Security Top 10 ML01:2023 (Input Manipulation Attack). Not mapped to ATT&CK, which covers enterprise IT rather than ML models.
