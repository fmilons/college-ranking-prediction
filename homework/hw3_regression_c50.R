# CSC 532 Machine Learning
# Homework 3: Linear Regression and Decision Trees

library(C50)

# 1. Load the Auto dataset
auto <- read.csv(file.choose(), stringsAsFactors = FALSE)

# 2. Convert horsepower to numeric and replace missing values
auto$horsepower[auto$horsepower == "?"] <- NA
auto$horsepower <- as.numeric(auto$horsepower)

mean_horsepower <- round(mean(auto$horsepower, na.rm = TRUE))
auto$horsepower[is.na(auto$horsepower)] <- mean_horsepower

mean_horsepower
sum(is.na(auto$horsepower))

# 3. Multiple linear regression
lm_model <- lm(
  mpg ~ cylinders + displacement + horsepower +
    weight + acceleration + year + origin,
  data = auto
)

summary(lm_model)

# 7. Predict mpg for the specified car
new_car <- data.frame(
  cylinders = 4,
  displacement = 100,
  horsepower = 50,
  weight = 3000,
  acceleration = 15,
  year = 75,
  origin = 1
)

predicted_mpg <- predict(lm_model, newdata = new_car)
predicted_mpg

# 8. Fit a C5.0 decision tree
auto$origin <- as.factor(auto$origin)

set.seed(123)
training_rows <- sample(1:nrow(auto), 300)

training_data <- auto[training_rows, ]
testing_data <- auto[-training_rows, ]

tree_model <- C5.0(
  origin ~ mpg + cylinders + displacement + horsepower +
    weight + acceleration + year,
  data = training_data
)

summary(tree_model)

# 10. Confusion matrix and testing error rate
tree_predictions <- predict(tree_model, testing_data)

confusion_matrix <- table(
  Actual = testing_data$origin,
  Predicted = tree_predictions
)

confusion_matrix

error_rate <- mean(tree_predictions != testing_data$origin)
error_rate

# 11. Predict origin for the specified car
origin_car <- data.frame(
  mpg = 23,
  cylinders = 4,
  displacement = 100,
  horsepower = 50,
  weight = 3000,
  acceleration = 15,
  year = 75
)

predicted_origin <- predict(tree_model, origin_car)
predicted_origin
