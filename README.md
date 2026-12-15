# Predicting Salary Disclosure in AI Job Postings

HarvardX Data Science Capstone — Choose Your Own project.

**Task:** predict whether an AI job posting discloses a salary figure
(`salary_disclosed`, 7.55% positive) from posting metadata — source ATS
platform, role attributes, geography, and required skills — using the
[Global AI Job Market: Real Jobs & Skills](https://www.kaggle.com/datasets/irfanahmad1/global-ai-job-market-real-jobs-and-skills)
dataset (36,250 real postings, CC0 1.0).

## Files

- `analysis.R` — standalone script: downloads the data, cleans it, explores it,
  and trains/evaluates three models (logistic regression, k-NN,
  class-weighted random forest).
- `report.Rmd` — the report source (knits to `report.pdf`).
- `report.pdf` — knitted report.
- `figures/` — plots written by the script.
- `data/` — dataset CSVs (created by the download step; not committed).

## Running

```bash
Rscript analysis.R
```

The script automatically downloads the dataset zip from the public Kaggle
API endpoint on first run and extracts it into `data/`. If the download
fails, download the dataset manually from the Kaggle link above and place
`ai_jobs.csv` in `data/`.

To render the report:

```r
rmarkdown::render("report.Rmd")
```

(tinytex is used for PDF output.)

## Requirements

R >= 4.4 with packages: `dplyr`, `tidyr`, `ggplot2`, `randomForest`,
`caret`, `rmarkdown`, `tinytex`.

## Results (test set, n = 7,249)

| Model | ROC-AUC | Accuracy | Sensitivity (yes) | Balanced acc. |
|---|---|---|---|---|
| Majority baseline | — | 0.925 | — | — |
| Logistic regression | 0.962 | 0.935 | 0.559 | 0.763 |
| k-NN (k = 11, 5-fold CV) | 0.936 | 0.936 | 0.463 | 0.719 |
| Random forest (300 trees) | **0.973** | **0.947** | **0.709** | **0.838** |
