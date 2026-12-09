# Bot or Not: Cyber 207 Final Project

We classify Twitter/X accounts as bots or humans from their profiles, compare classical ML with LLMs, test how cheaply a bot operator can evade the model, and run it on live X accounts. The write-up, code and results are all in `submission.ipynb`.

## Team

- **Kevin**: data preparation, feature engineering, the classical ML and LLM experiments, and the conclusions (Parts 1–3 of `submission.ipynb`).
- **Akheem**: evasion attacks and the two defenses (Section 17).
- **Matt**: the live X test through the X API v2 (Section 18, `live/`, `scripts/live_check.py`).

## Files

| Path | Contents |
|---|---|
| `submission.ipynb` | The full project: data, features, models, error analysis, security evaluation and conclusions |
| `results/` | Figures and result tables written by the notebook |
| `live/` | Account lists and results for the live X test; see [`live/README.md`](live/README.md) |
| `scripts/live_check.py` | Fetches current X profiles and scores them |
| `Cyber 207 Final Project Baseline Report.pdf` | Our earlier baseline report |

## Setup

Windows, with uv installed:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe -m ipykernel install --user --name bot-or-not
# data -> data/raw/ (gitignored)
.venv/Scripts/python.exe -c "import kagglehub,shutil; p=kagglehub.dataset_download('hashemalsalmi/title-twitter-bot-dataset'); shutil.copytree(p,'data/raw',dirs_exist_ok=True)"
```

The notebook caps each neural network at 3 GB of GPU memory. GPU results are cached in `models/cache/`. Set `RETRAIN = True` in the notebook to retrain. Figures and result tables are written to `results/`.

The raw data (`data/raw/`), the fetched live profiles (`data/live/`) and the model cache (`models/cache/`) are gitignored, so they are not in the repo.
