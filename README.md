# Cyber-207-Final-Project

Deliverables, test data and models stored within repository.

## `live/`: live X test of the XGBoost model

Retrains XGBoost on the features the X API v2 still provides, then scores current X accounts. The analysis is merged into Part 4 (Section 18) of `kevin_experiments.ipynb`; `scripts/live_check.py` is still the tool for fetching new accounts. See [`live/README.md`](live/README.md).

## `kevin_experiments.ipynb`: classical ML and LLM experiments for Bot or Not

This notebook first applies classical ML (engineered features with logistic regression and XGBoost), then experiments with adapting LLMs to the same task (frozen embeddings, LoRA / 4-bit QLoRA fine-tuning of Qwen3.5, and zero/few-shot prompting), and finally tests the models against evasion attacks and on live X accounts (Part 4, Sections 17 and 18). It uses the Gilani-2017 Twitter bot dataset, with one profile per account. Every neural network is capped at 3 GB of GPU memory.

Setup (Windows, with uv installed):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe -m ipykernel install --user --name bot-or-not
# data -> data/raw/ (gitignored)
.venv/Scripts/python.exe -c "import kagglehub,shutil; p=kagglehub.dataset_download('hashemalsalmi/title-twitter-bot-dataset'); shutil.copytree(p,'data/raw',dirs_exist_ok=True)"
```

GPU results are cached in `models/cache/` (gitignored). Set `RETRAIN = True` in the notebook to retrain. Figures and result tables are written to `results/`.
