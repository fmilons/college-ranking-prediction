# College ranking: predicting "elite" colleges

Final project for CSC 532 Machine Learning, University of Illinois Springfield, Summer 2026.

The script classifies U.S. colleges as elite or not elite from admissions, cost and outcome data, compares two models, and combines them in a soft-voting ensemble. The full write-up is in `report.txt`.

## Data

`data/colleges.csv` is the College dataset from *An Introduction to Statistical Learning* (ISLR): 777 colleges, 18 variables.

A college is labeled `Elite = Yes` when more than 50% of its new students came from the top 10% of their high school class. That gives 78 elite and 699 non-elite colleges (about 10% positive). `Top10perc` is dropped after the label is created, since it defines the label.

## Method

- Stratified 80/20 train/test split with `caret::createDataPartition` (`set.seed(123)`): 623 training rows (63 elite), 154 test rows (15 elite).
- 10-fold cross-validation, models selected on ROC.
- Model 1: logistic regression (`glm`).
- Model 2: radial-kernel SVM (`svmRadial`, centered and scaled, `tuneLength = 10`). Best tune: sigma = 0.07525842, C = 2; cross-validated ROC AUC about 0.9905.
- Ensemble: average of the two models' predicted probabilities. The cutoff (about 0.0528) was chosen with Youden's index on the out-of-fold training predictions, not on the test set.

## Test-set results

| Model | Accuracy | Sensitivity | Specificity | Precision | F1 | ROC AUC |
|---|---|---|---|---|---|---|
| Logistic regression | 0.9416 | 0.5333 | 0.9856 | 0.8000 | 0.6400 | 0.9621 |
| Radial SVM | 0.9416 | 0.4667 | 0.9928 | 0.8750 | 0.6087 | 0.9655 |
| Soft-voting ensemble | 0.9156 | 0.8667 | 0.9209 | 0.5417 | 0.6667 | 0.9669 |

The ensemble found 13 of the 15 elite colleges in the test set (logistic regression found 8, the SVM 7) at the cost of 11 false positives. With only 15 positive test cases these numbers move a lot with a single prediction.

## Running it

Requires R with `caret`, `kernlab` and `pROC`:

```r
install.packages(c("caret", "kernlab", "pROC"))
source("college_ranking.R")
```

The script calls `file.choose()` to load the data; pick `data/colleges.csv` when prompted. It writes `final_model_comparison.csv` to the working directory.

## Homework

`homework/hw3_regression_c50.R` is an earlier assignment from the same course: multiple linear regression for mpg and a C5.0 decision tree for car origin on the ISLR Auto dataset (`homework/Auto.csv`). Answers are in `homework/hw3_answers.txt` (C5.0 test error rate 0.1443 on 97 held-out cars).
