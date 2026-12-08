# CSC 532 Machine Learning
# Final Project: College Ranking

# Required packages:
# install.packages("caret")
# install.packages("kernlab")
# install.packages("pROC")

library(caret)
library(kernlab)
library(pROC)

# ---------------------------------------------------------
# 1. LOAD AND PREPARE THE DATA
# ---------------------------------------------------------

rm(list = ls())

college <- read.csv(file.choose(), stringsAsFactors = TRUE)

# Preserve college names and remove the first column from predictors
college.names <- college[, 1]
college <- college[, -1]

college$Private <- as.factor(college$Private)

# Create the qualitative response variable
college$Elite <- ifelse(college$Top10perc > 50, "Yes", "No")
college$Elite <- factor(college$Elite, levels = c("Yes", "No"))

# Check class distribution and missing values
table(college$Elite)
prop.table(table(college$Elite)) * 100
sum(is.na(college))

# Remove Top10perc because it directly defines Elite
college$Top10perc <- NULL

# ---------------------------------------------------------
# 2. CREATE TRAINING AND TEST SETS
# ---------------------------------------------------------

set.seed(123)

train.index <- createDataPartition(
  college$Elite,
  p = 0.80,
  list = FALSE
)

train.data <- college[train.index, ]
test.data <- college[-train.index, ]

dim(train.data)
dim(test.data)
table(train.data$Elite)
table(test.data$Elite)

# Ten-fold cross-validation using ROC as the selection metric
train.control <- trainControl(
  method = "cv",
  number = 10,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)

# ---------------------------------------------------------
# 3. MODEL 1: LOGISTIC REGRESSION
# ---------------------------------------------------------

# Logistic regression has no caret tuning parameter, so caret fits the
# model with 10-fold cross-validation and evaluates it by ROC.
set.seed(123)

log.model <- train(
  Elite ~ .,
  data = train.data,
  method = "glm",
  family = binomial,
  metric = "ROC",
  trControl = train.control
)

log.model

log.pred <- predict(log.model, newdata = test.data)
log.prob <- predict(
  log.model,
  newdata = test.data,
  type = "prob"
)[, "Yes"]

log.cm <- confusionMatrix(
  log.pred,
  test.data$Elite,
  positive = "Yes"
)

log.roc <- roc(
  response = test.data$Elite,
  predictor = log.prob,
  levels = c("No", "Yes"),
  direction = "<"
)

log.results <- data.frame(
  Model = "Logistic Regression",
  Accuracy = as.numeric(log.cm$overall["Accuracy"]),
  Sensitivity = as.numeric(log.cm$byClass["Sensitivity"]),
  Specificity = as.numeric(log.cm$byClass["Specificity"]),
  Precision = as.numeric(log.cm$byClass["Precision"]),
  Recall = as.numeric(log.cm$byClass["Recall"]),
  F1 = as.numeric(log.cm$byClass["F1"]),
  ROC_AUC = as.numeric(auc(log.roc))
)

log.cm
log.results

# ---------------------------------------------------------
# 4. MODEL 2: TUNED RADIAL SUPPORT VECTOR MACHINE
# ---------------------------------------------------------

set.seed(123)

svm.model <- train(
  Elite ~ .,
  data = train.data,
  method = "svmRadial",
  preProcess = c("center", "scale"),
  metric = "ROC",
  tuneLength = 10,
  trControl = train.control
)

svm.model
svm.model$bestTune

svm.pred <- predict(svm.model, newdata = test.data)
svm.prob <- predict(
  svm.model,
  newdata = test.data,
  type = "prob"
)[, "Yes"]

svm.cm <- confusionMatrix(
  svm.pred,
  test.data$Elite,
  positive = "Yes"
)

svm.roc <- roc(
  response = test.data$Elite,
  predictor = svm.prob,
  levels = c("No", "Yes"),
  direction = "<"
)

svm.results <- data.frame(
  Model = "Tuned Radial SVM",
  Accuracy = as.numeric(svm.cm$overall["Accuracy"]),
  Sensitivity = as.numeric(svm.cm$byClass["Sensitivity"]),
  Specificity = as.numeric(svm.cm$byClass["Specificity"]),
  Precision = as.numeric(svm.cm$byClass["Precision"]),
  Recall = as.numeric(svm.cm$byClass["Recall"]),
  F1 = as.numeric(svm.cm$byClass["F1"]),
  ROC_AUC = as.numeric(auc(svm.roc))
)

svm.cm
svm.results

# ---------------------------------------------------------
# 5. ENSEMBLE LEARNING: SOFT VOTING
# ---------------------------------------------------------

# Match the out-of-fold predictions produced by caret.
log.oof <- log.model$pred[, c("rowIndex", "Resample", "obs", "Yes")]
svm.oof <- svm.model$pred[, c("rowIndex", "Resample", "obs", "Yes")]

names(log.oof)[4] <- "Logistic_Probability"
names(svm.oof)[4] <- "SVM_Probability"

ensemble.oof <- merge(
  log.oof,
  svm.oof,
  by = c("rowIndex", "Resample", "obs")
)

# Soft voting averages the two predicted probabilities.
ensemble.oof$Ensemble_Probability <- (
  ensemble.oof$Logistic_Probability +
  ensemble.oof$SVM_Probability
) / 2

# Select the classification threshold from cross-validated training
# predictions, not from the test set.
ensemble.train.roc <- roc(
  response = ensemble.oof$obs,
  predictor = ensemble.oof$Ensemble_Probability,
  levels = c("No", "Yes"),
  direction = "<"
)

ensemble.threshold <- coords(
  ensemble.train.roc,
  x = "best",
  best.method = "youden",
  ret = "threshold"
)

ensemble.prob <- (log.prob + svm.prob) / 2

ensemble.pred <- ifelse(
  ensemble.prob >= as.numeric(ensemble.threshold),
  "Yes",
  "No"
)

ensemble.pred <- factor(
  ensemble.pred,
  levels = c("Yes", "No")
)

ensemble.cm <- confusionMatrix(
  ensemble.pred,
  test.data$Elite,
  positive = "Yes"
)

ensemble.roc <- roc(
  response = test.data$Elite,
  predictor = ensemble.prob,
  levels = c("No", "Yes"),
  direction = "<"
)

ensemble.results <- data.frame(
  Model = "Soft-Voting Ensemble",
  Accuracy = as.numeric(ensemble.cm$overall["Accuracy"]),
  Sensitivity = as.numeric(ensemble.cm$byClass["Sensitivity"]),
  Specificity = as.numeric(ensemble.cm$byClass["Specificity"]),
  Precision = as.numeric(ensemble.cm$byClass["Precision"]),
  Recall = as.numeric(ensemble.cm$byClass["Recall"]),
  F1 = as.numeric(ensemble.cm$byClass["F1"]),
  ROC_AUC = as.numeric(auc(ensemble.roc))
)

# ---------------------------------------------------------
# 6. FINAL COMPARISON
# ---------------------------------------------------------

final.comparison <- rbind(
  log.results,
  svm.results,
  ensemble.results
)

ensemble.threshold
ensemble.cm
final.comparison

# Optional: save the comparison table to the working directory
write.csv(
  final.comparison,
  "final_model_comparison.csv",
  row.names = FALSE
)
