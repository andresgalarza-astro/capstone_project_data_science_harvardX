# =====================================================================
# HarvardX Data Science Capstone - Choose Your Own Project
# Predicting Salary Disclosure in AI Job Postings
#
# Dataset: "Global AI Job Market: Real Jobs & Skills"
# https://www.kaggle.com/datasets/irfanahmad1/global-ai-job-market-real-jobs-and-skills
# Licence: CC0 1.0
#
# Task: predict whether a posting discloses a salary figure
# (salary_disclosed, 7.55% positive) from posting metadata and skills.
# Models: logistic regression, k-nearest neighbours, random forest.
# Metrics: ROC-AUC (headline), accuracy, sensitivity/specificity,
# balanced accuracy.
#
# Run with: Rscript analysis.R
# =====================================================================

set.seed(2026)

## ---- 1. Packages ------------------------------------------------------
required <- c("dplyr", "tidyr", "ggplot2", "randomForest", "caret")
for (p in required) {
  if (!requireNamespace(p, quietly = TRUE)) install.packages(p)
  suppressPackageStartupMessages(library(p, character.only = TRUE))
}

## ---- 2. Data acquisition ---------------------------------------------
data_dir <- "data"
jobs_path    <- file.path(data_dir, "ai_jobs.csv")
dataset_url  <- "https://www.kaggle.com/api/v1/datasets/download/irfanahmad1/global-ai-job-market-real-jobs-and-skills"

if (!file.exists(jobs_path)) {
  message("Data file not found - downloading dataset from Kaggle...")
  dir.create(data_dir, showWarnings = FALSE)
  zip_path <- file.path(data_dir, "dataset.zip")
  download.file(dataset_url, zip_path, mode = "wb", quiet = TRUE)
  unzip(zip_path, exdir = data_dir)
  file.remove(zip_path)
  if (!file.exists(jobs_path)) {
    stop("Automatic download failed. Please download the dataset manually from\n",
         "  https://www.kaggle.com/datasets/irfanahmad1/global-ai-job-market-real-jobs-and-skills\n",
         "and place ai_jobs.csv in the 'data/' folder.")
  }
}

## ---- 3. Load and clean ------------------------------------------------
jobs <- read.csv(jobs_path, stringsAsFactors = FALSE)
cat("Postings loaded:", nrow(jobs), "\n")

# Outcome: salary_disclosed ("true"/"false" -> factor yes/no).
jobs <- jobs %>%
  mutate(salary_disclosed = factor(ifelse(salary_disclosed == "true",
                                          "yes", "no"),
                                   levels = c("no", "yes")))
cat("Salary disclosed:\n")
print(table(jobs$salary_disclosed))

# Helper: turn NA into an explicit level for categorical predictors.
na_level <- function(x, level = "not_stated") {
  x[is.na(x) | x == ""] <- level
  x
}

jobs <- jobs %>%
  mutate(
    job_category       = factor(job_category),
    ai_job_type        = factor(ai_job_type),
    source_platform    = factor(source_platform),
    seniority_level    = factor(na_level(seniority_level)),
    employment_type    = factor(na_level(employment_type)),
    continent          = factor(na_level(continent)),
    work_arrangement   = factor(work_arrangement),
    education_minimum  = factor(na_level(education_minimum)),
    phd_required       = factor(phd_required),
    is_multi_location  = factor(is_multi_location),
    experience_missing = factor(is.na(experience_min_years)),
    experience_min_years = ifelse(is.na(experience_min_years),
                                  median(experience_min_years, na.rm = TRUE),
                                  experience_min_years)
  )

# Country: keep the 10 most frequent, collapse the rest.
top_countries <- names(head(sort(table(jobs$country_code), decreasing = TRUE), 10))
jobs$country_grp <- factor(ifelse(jobs$country_code %in% top_countries,
                                  jobs$country_code, "Other"))

# Skill indicators: indicator columns for the 30 most frequent skills.
skill_counts <- jobs %>%
  select(job_id, all_skills) %>%
  tidyr::separate_rows(all_skills, sep = "; ") %>%
  filter(all_skills != "")

top_skills <- skill_counts %>%
  count(all_skills, sort = TRUE) %>%
  slice_head(n = 30) %>%
  pull(all_skills)

skill_wide <- skill_counts %>%
  filter(all_skills %in% top_skills) %>%
  distinct() %>%
  mutate(value = 1,
         all_skills = paste0("skill_", make.names(all_skills))) %>%
  tidyr::pivot_wider(names_from = all_skills, values_from = value,
                     values_fill = 0)

model_data <- jobs %>%
  select(job_id, salary_disclosed, source_platform, job_category,
         ai_job_type, seniority_level, employment_type, work_arrangement,
         continent, country_grp, education_minimum, experience_min_years,
         experience_missing, skill_count, phd_required, is_multi_location) %>%
  left_join(skill_wide, by = "job_id") %>%
  mutate(across(starts_with("skill_"), ~ ifelse(is.na(.x), 0, .x))) %>%
  select(-job_id)

cat("Modelling frame:", nrow(model_data), "rows x", ncol(model_data) - 1,
    "predictors\n")

## ---- 4. Train / test split ---------------------------------------------
train_idx <- caret::createDataPartition(model_data$salary_disclosed,
                                        p = 0.8, list = FALSE)
train <- model_data[train_idx, ]
test  <- model_data[-train_idx, ]
cat("Train:", nrow(train), " Test:", nrow(test), "\n")

## ---- 5. EDA ------------------------------------------------------------
dir.create("figures", showWarnings = FALSE)

p1 <- ggplot(jobs, aes(salary_disclosed, fill = salary_disclosed)) +
  geom_bar() + theme_minimal() +
  labs(title = "Salary disclosure in AI job postings",
       x = "Salary disclosed?", y = "Postings") +
  theme(legend.position = "none")
ggsave("figures/class_distribution.png", p1, width = 6, height = 4)

p2 <- jobs %>%
  group_by(continent) %>%
  summarise(disclosure_rate = mean(salary_disclosed == "yes"),
            n = n()) %>%
  filter(n > 100) %>%
  ggplot(aes(reorder(continent, disclosure_rate), disclosure_rate)) +
  geom_col(fill = "steelblue") + coord_flip() + theme_minimal() +
  labs(title = "Salary disclosure rate by continent",
       x = NULL, y = "Share of postings disclosing pay")
ggsave("figures/disclosure_by_continent.png", p2, width = 7, height = 4)

p3 <- jobs %>%
  group_by(source_platform) %>%
  summarise(disclosure_rate = mean(salary_disclosed == "yes"),
            n = n()) %>%
  ggplot(aes(reorder(source_platform, disclosure_rate), disclosure_rate)) +
  geom_col(fill = "steelblue") + coord_flip() + theme_minimal() +
  labs(title = "Salary disclosure rate by source platform (ATS)",
       x = NULL, y = "Share of postings disclosing pay")
ggsave("figures/disclosure_by_platform.png", p3, width = 7, height = 5)

p4 <- jobs %>%
  group_by(country_grp) %>%
  summarise(disclosure_rate = mean(salary_disclosed == "yes")) %>%
  ggplot(aes(reorder(country_grp, disclosure_rate), disclosure_rate)) +
  geom_col(fill = "steelblue") + coord_flip() + theme_minimal() +
  labs(title = "Salary disclosure rate by country (top 10)",
       x = NULL, y = "Share of postings disclosing pay")
ggsave("figures/disclosure_by_country.png", p4, width = 7, height = 4)

## ---- 6. Helpers ----------------------------------------------------------
# ROC-AUC via the Mann-Whitney rank statistic (no extra package needed).
auc_score <- function(prob, truth) {
  y <- truth == "yes"
  n1 <- sum(y); n0 <- length(y) - n1
  r <- rank(prob)
  (sum(r[y]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

## ---- 7. Baseline ---------------------------------------------------------
baseline_acc <- mean(test$salary_disclosed == "no")   # always predict "no"
cat(sprintf("Majority-class baseline accuracy: %.4f\n", baseline_acc))

## ---- 8. Model 1: logistic regression -------------------------------------
fit_lr <- glm(salary_disclosed ~ ., data = train, family = binomial)
prob_lr <- predict(fit_lr, test, type = "response")
pred_lr <- factor(ifelse(prob_lr > 0.5, "yes", "no"), levels = c("no", "yes"))
cm_lr <- caret::confusionMatrix(pred_lr, test$salary_disclosed,
                                positive = "yes")
auc_lr <- auc_score(prob_lr, test$salary_disclosed)
cat("\n--- Logistic regression ---\n")
cat("AUC:", round(auc_lr, 4), "\n")
print(cm_lr)

## ---- 9. Model 2: k-nearest neighbours ------------------------------------
# caret::train dummy-encodes factors and scales predictors for distance
# computations. k is tuned with 5-fold cross-validation.
ctrl <- caret::trainControl(method = "cv", number = 5,
                            classProbs = TRUE)
fit_knn <- caret::train(salary_disclosed ~ ., data = train,
                        method = "knn",
                        preProcess = c("center", "scale"),
                        trControl = ctrl,
                        tuneGrid = data.frame(k = c(5, 11, 21, 31)))
cat("\n--- k-NN tuning results ---\n")
print(fit_knn)
prob_knn <- predict(fit_knn, test, type = "prob")[, "yes"]
pred_knn <- predict(fit_knn, test)
cm_knn <- caret::confusionMatrix(pred_knn, test$salary_disclosed,
                                 positive = "yes")
auc_knn <- auc_score(prob_knn, test$salary_disclosed)
cat("AUC:", round(auc_knn, 4), "\n")
print(cm_knn)

## ---- 10. Model 3: random forest ------------------------------------------
# classwt upweights the rare "yes" class so the forest does not simply
# ignore it.
fit_rf <- randomForest::randomForest(salary_disclosed ~ ., data = train,
                                     ntree = 300, importance = TRUE,
                                     classwt = c(0.1, 0.9))
prob_rf <- predict(fit_rf, test, type = "prob")[, "yes"]
pred_rf <- predict(fit_rf, test)
cm_rf <- caret::confusionMatrix(pred_rf, test$salary_disclosed,
                                positive = "yes")
auc_rf <- auc_score(prob_rf, test$salary_disclosed)
cat("\n--- Random forest ---\n")
cat("AUC:", round(auc_rf, 4), "\n")
print(cm_rf)

png("figures/rf_importance.png", width = 900, height = 700)
randomForest::varImpPlot(fit_rf, n.var = 15,
                         main = "Random forest variable importance (top 15)")
dev.off()

## ---- 11. Results summary --------------------------------------------------
results <- data.frame(
  Model = c("Majority baseline", "Logistic regression", "k-NN",
            "Random forest"),
  AUC = c(NA, auc_lr, auc_knn, auc_rf),
  Accuracy = c(baseline_acc,
               cm_lr$overall["Accuracy"],
               cm_knn$overall["Accuracy"],
               cm_rf$overall["Accuracy"]),
  Sensitivity = c(NA,
                  cm_lr$byClass["Sensitivity"],
                  cm_knn$byClass["Sensitivity"],
                  cm_rf$byClass["Sensitivity"]),
  Specificity = c(NA,
                  cm_lr$byClass["Specificity"],
                  cm_knn$byClass["Specificity"],
                  cm_rf$byClass["Specificity"]),
  Balanced_Accuracy = c(NA,
                        cm_lr$byClass["Balanced Accuracy"],
                        cm_knn$byClass["Balanced Accuracy"],
                        cm_rf$byClass["Balanced Accuracy"])
)
cat("\n===== Final comparison =====\n")
print(results)
write.csv(results, "model_results.csv", row.names = FALSE)
cat("Done. Figures written to figures/ and metrics to model_results.csv\n")
