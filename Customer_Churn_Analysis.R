# Customer Churn Prediction and Retention Analytics
# Source: IBM Telco Customer Churn (7,043 records)
# Run in RStudio after placing the source CSV in Downloads.
# Required packages: readr, dplyr, ggplot2, pROC, ranger

library(readr)
library(dplyr)
library(ggplot2)
library(pROC)
library(ranger)

input_path <- "C:/Users/thrhn/Downloads/WA_Fn-UseC_-Telco-Customer-Churn.csv"
output_dir <- "C:/Users/thrhn/Downloads/Churn_Portfolio_Output"
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

# 1. Load and validate input
churn <- read_csv(input_path, show_col_types = FALSE)
stopifnot(nrow(churn) == 7043, !anyDuplicated(churn$customerID))
print(colSums(is.na(churn)))

# 2. Clean. For zero-tenure customers, missing total charges are set to zero.
stopifnot(all(is.na(churn$TotalCharges) == (is.na(churn$TotalCharges) & churn$tenure == 0)))
churn_clean <- churn %>%
  mutate(
    TotalCharges = if_else(is.na(TotalCharges) & tenure == 0, 0, TotalCharges),
    Churn = factor(Churn, levels = c("No", "Yes"))
  )
stopifnot(!anyNA(churn_clean))

# 3. Descriptive analysis
contract_churn <- churn_clean %>% group_by(Contract) %>%
  summarise(customers = n(), churned = sum(Churn == "Yes"),
            churn_rate = round(100 * mean(Churn == "Yes"), 1), .groups = "drop") %>%
  arrange(desc(churn_rate))
internet_churn <- churn_clean %>% group_by(InternetService) %>%
  summarise(customers = n(), churned = sum(Churn == "Yes"),
            churn_rate = round(100 * mean(Churn == "Yes"), 1), .groups = "drop") %>%
  arrange(desc(churn_rate))
charges_churn <- churn_clean %>% group_by(Churn) %>%
  summarise(customers = n(), avg_monthly_charge = round(mean(MonthlyCharges), 2),
            median_monthly_charge = round(median(MonthlyCharges), 2), .groups = "drop")
write_csv(contract_churn, file.path(output_dir, "Churn_By_Contract.csv"))
write_csv(internet_churn, file.path(output_dir, "Churn_By_Internet_Service.csv"))
write_csv(charges_churn, file.path(output_dir, "Churn_By_Monthly_Charges.csv"))

# 4. Original reproducible 80/20 holdout split
set.seed(123)
train_index <- sample(seq_len(nrow(churn_clean)), size = floor(.8 * nrow(churn_clean)))
train_model <- churn_clean[train_index, ] %>% select(-customerID)
test_model <- churn_clean[-train_index, ] %>% select(-customerID)

# 5. Select threshold using only the training partition.
# Internal 80/20 split for exploratory threshold selection.
set.seed(456)
internal_index <- sample(seq_len(nrow(train_model)), size = floor(.8 * nrow(train_model)))
internal_train <- train_model[internal_index, ]
internal_valid <- train_model[-internal_index, ]

fit_logistic <- function(dat) glm(Churn ~ ., data = dat, family = binomial)
fit_forest <- function(dat) ranger(Churn ~ ., data = dat, probability = TRUE,
                                  num.trees = 500, importance = "permutation", seed = 123)

logistic_internal <- fit_logistic(internal_train)
forest_internal <- fit_forest(internal_train)
valid_logistic_prob <- as.numeric(predict(logistic_internal, newdata = internal_valid,
                                          type = "response"))
valid_forest_prob <- predict(forest_internal, data = internal_valid)$predictions[, "Yes"]

metrics <- function(prob, actual, threshold) {
  pred <- ifelse(prob >= threshold, "Yes", "No")
  truth <- as.character(actual)
  tp <- sum(pred == "Yes" & truth == "Yes")
  fp <- sum(pred == "Yes" & truth == "No")
  fn <- sum(pred == "No" & truth == "Yes")
  tn <- sum(pred == "No" & truth == "No")
  data.frame(Threshold = threshold, Accuracy = (tp + tn) / length(truth),
             Precision = if ((tp + fp) == 0) NA_real_ else tp / (tp + fp),
             Recall = if ((tp + fn) == 0) NA_real_ else tp / (tp + fn),
             TP = tp, FP = fp, FN = fn, TN = tn)
}

# Operational objective: maximize F1 on validation, among 0.20 to 0.60 thresholds.
threshold_grid <- seq(.20, .60, by = .05)
choose_threshold <- function(prob, actual) {
  grid <- bind_rows(lapply(threshold_grid, function(t) metrics(prob, actual, t)))
  grid$F1 <- with(grid, ifelse(is.na(Precision) | (Precision + Recall) == 0,
                               NA_real_, 2 * Precision * Recall / (Precision + Recall)))
  grid <- grid[order(-grid$F1, -grid$Recall), ]
  list(best = grid$Threshold[1], grid = grid)
}
logistic_choice <- choose_threshold(valid_logistic_prob, internal_valid$Churn)
forest_choice <- choose_threshold(valid_forest_prob, internal_valid$Churn)
write_csv(mutate(logistic_choice$grid, Model = "Logistic Regression"),
          file.path(output_dir, "Logistic_Validation_Thresholds.csv"))
write_csv(mutate(forest_choice$grid, Model = "Random Forest"),
          file.path(output_dir, "Random_Forest_Validation_Thresholds.csv"))

# 6. Refit on entire training partition, then evaluate holdout ONCE.
logistic_model <- fit_logistic(train_model)
rf_model <- fit_forest(train_model)
test_prob <- as.numeric(predict(logistic_model, newdata = test_model, type = "response"))
rf_prob <- predict(rf_model, data = test_model)$predictions[, "Yes"]
auc_logistic <- as.numeric(pROC::auc(pROC::roc(test_model$Churn, test_prob,
                                               levels = c("No", "Yes"), direction = "<", quiet = TRUE)))
auc_forest <- as.numeric(pROC::auc(pROC::roc(test_model$Churn, rf_prob,
                                             levels = c("No", "Yes"), direction = "<", quiet = TRUE)))

comparison <- bind_rows(
  mutate(metrics(test_prob, test_model$Churn, .5), Model = "Logistic Regression", AUC = auc_logistic,
         Threshold_Method = "Default 0.50"),
  mutate(metrics(rf_prob, test_model$Churn, .5), Model = "Random Forest", AUC = auc_forest,
         Threshold_Method = "Default 0.50"),
  mutate(metrics(test_prob, test_model$Churn, logistic_choice$best),
         Model = "Logistic Regression", AUC = auc_logistic, Threshold_Method = "Validation F1"),
  mutate(metrics(rf_prob, test_model$Churn, forest_choice$best),
         Model = "Random Forest", AUC = auc_forest, Threshold_Method = "Validation F1")
) %>% select(Model, Threshold_Method, Threshold, AUC, Accuracy, Precision, Recall, TP, FP, FN, TN)
print(comparison)
write_csv(comparison, file.path(output_dir, "Churn_Model_Comparison_Validated.csv"))

# 7. Visualize permutation importance (model fitted on training data)
importance_df <- data.frame(Variable = names(rf_model$variable.importance),
                            Importance = as.numeric(rf_model$variable.importance)) %>%
  arrange(desc(Importance))
write_csv(importance_df, file.path(output_dir, "Churn_Feature_Importance.csv"))
top_features <- head(importance_df, 10)
p_importance <- ggplot(top_features, aes(x = reorder(Variable, Importance), y = Importance)) +
  geom_col(fill = "#176B87", width = .7) + coord_flip() +
  labs(title = "Key Predictors of Customer Churn",
       subtitle = "Random Forest | Training-set permutation importance",
       x = NULL, y = "Permutation Importance",
       caption = "Source: IBM Telco Customer Churn Dataset") +
  theme_minimal(base_size = 12)
ggsave(file.path(output_dir, "Churn_Feature_Importance.png"),
       plot = p_importance, width = 11, height = 7, dpi = 300)

cat("Saved outputs to:", output_dir, "\n")
cat("Validation-selected thresholds:", logistic_choice$best, "(logistic),",
    forest_choice$best, "(forest)\n")
# Interpretation cautions: public demonstration dataset; cross-sectional association
# is not causation. Thresholds optimize F1, not business ROI; evaluate intervention
# costs, calibration, and generalizability before operational use.
