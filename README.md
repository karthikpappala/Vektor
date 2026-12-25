# Vektor

## Problem

A spreadsheet needs data-quality checks and a reproducible baseline before a model score is useful.

## Approach

Profile CSV or Excel data, inspect Pearson correlations, choose a target, and fit preprocessing inside the training folds. Compare models against a dummy baseline on a separate holdout.

## Results

A fresh run on the bundled sample gave **0.953 holdout macro F1** for LightGBM, versus **0.387** for the dummy baseline on 114 holdout rows.

![Reproduced benchmark output from the Vektor sample.](docs/project-output.png)

*Reproduced benchmark output from the Vektor sample.*

## Project notes

Explore a spreadsheet, compare tabular ML baselines, and inspect the evidence behind the results.

[Hugging Face Space](https://huggingface.co/spaces/Karthikp1703/Vektor)

Open **Overview → Load sample dataset → Model benchmark → Run benchmark** to try the demo. Data exploration, benchmarks, calculations, and script exports run without an API key. The optional AI report and chat use a session-only Groq key.

## Reproducible sample benchmark

The demo uses scikit-learn’s breast cancer dataset with ten numeric predictors and 5% simulated missing values in two columns. These are software benchmark results for this dataset.

| Model | Training CV macro F1 | Holdout macro F1 |
| --- | ---: | ---: |
| Dummy majority class | 0.385 | 0.387 |
| Logistic regression | 0.920 | |
| Random forest | 0.922 | |
| LightGBM | 0.929 | 0.953 |

The local run used 455 training rows, three stratified training folds and 114 holdout rows. Each fold independently fits its feature screen, imputation, scaling and encoding. The holdout measures the selected model and dummy baseline after cross-validation. Scores depend on the dataset and installed library versions.

## Run locally

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Workload limits

- Imports accept CSV or the first sheet of XLS/XLSX files, up to 25 MB, 150 columns, 100,000 rows and 2 million cells.
- Charts use up to 10,000 rows. Benchmark runs use up to 12,000 unique labeled rows, at most three training folds and one training job per app process.
- Identical selected predictor rows stay together in the holdout and training folds. Use a time-aware or entity-aware split when your dataset has dependencies beyond exact repeats.
- Uploaded datasets and computed results are scoped to the active Streamlit session. Starting a new dataset clears derived results. AI requests send computed summaries, column names and any aggregate preview shown in the chat disclosure to Groq.

Built by [Karthik Pappala](https://github.com/karthikpappala).
