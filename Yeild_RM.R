# Airline Revenue Management - Yield Prediction Model
# Data Preparation & Feature Engineering

# Libraries
library(tidyverse)
library(lubridate)
library(zoo)

# ============================================================================
# STEP 1: DATA CLEANING
# ============================================================================

# Load data
df = read.csv("departure_booking_full_metrics.csv", stringsAsFactors = FALSE) %>%
  as_tibble()

cat("\nOriginal data:", nrow(df), "rows x", ncol(df), "columns\n")

# Check missing values
cat("\nMissing values:\n")
print(colSums(is.na(df)))

# Check duplicates
cat("\nDuplicates:", sum(duplicated(df)), "\n")

# Remove duplicates if any
df = df %>% distinct()

# Convert percentage columns to numeric
df = df %>%
  mutate(
    Load.Factor = as.numeric(gsub("%", "", Load.Factor)) / 100,
    Group.Load.Factor = as.numeric(gsub("%", "", Group.Load.Factor)) / 100,
    Availability.Closure.Percentage = as.numeric(gsub("%", "", Availability.Closure.Percentage)) / 100
  )

# Ensure numeric columns
numeric_cols = c("Flown.Revenue", "Flown.Passengers.x.Distance", "Capacity",
                 "Booked.Passengers", "Revenue", "Booked.Passengers.x.Distance",
                 "Ticketed.Passengers.x.Distance", "Capacity.x.Distance",
                 "Weeks.to.Departure", "Eid.Indicators", "Ramadan.Indicators",
                 "Summer.Indicators")

for (col in numeric_cols) {
  df[[col]] = as.numeric(df[[col]])
}

# Convert dates
df = df %>%
  mutate(
    Departure.Week.Start = dmy(Departure.Week.Start),
    Snapshot.Week.Start = dmy(Snapshot.Week.Start)
  )

# Verify/compute Load Factor
df = df %>%
  mutate(
    load_factor_calc = if_else(Capacity > 0, Booked.Passengers / Capacity, NA_real_),
    Load.Factor = if_else(is.na(Load.Factor) | Load.Factor > 1 | Load.Factor < 0,
                          load_factor_calc, Load.Factor)
  ) %>%
  select(-load_factor_calc)

cat("\nStep 1 completed - Data cleaned\n")

# ============================================================================
# STEP 2: CREATE YIELD VARIABLES
# ============================================================================

# Flown Yield
df = df %>%
  mutate(
    flown_yield = if_else(Flown.Passengers.x.Distance > 0,
                          Flown.Revenue / Flown.Passengers.x.Distance,
                          NA_real_)
  )

# Booked Yield (TARGET)
df = df %>%
  mutate(
    booked_yield = if_else(Booked.Passengers.x.Distance > 0,
                           Revenue / Booked.Passengers.x.Distance,
                           NA_real_)
  )

# Handle infinite values
df = df %>%
  mutate(
    flown_yield = if_else(is.infinite(flown_yield), NA_real_, flown_yield),
    booked_yield = if_else(is.infinite(booked_yield), NA_real_, booked_yield)
  )

cat("\nStep 2 completed - Yield variables created\n")
cat("Booked Yield summary:\n")
print(summary(df$booked_yield))

# ============================================================================
# STEP 3: FEATURE ENGINEERING
# ============================================================================

# Remaining Seats
df = df %>%
  mutate(remaining_seats = Capacity - Booked.Passengers)

# Booking Pace
df = df %>%
  mutate(
    booking_pace = if_else(Weeks.to.Departure > 0,
                           Booked.Passengers / Weeks.to.Departure,
                           NA_real_)
  )

# Summer × Load Factor interaction
df = df %>%
  mutate(summer_loadfactor = Summer.Indicators * Load.Factor)

cat("\nStep 3 completed - Features engineered\n")

# ============================================================================
# STEP 4: TIME-BASED LAG FEATURES
# ============================================================================

# Sort data
df = df %>%
  arrange(Departure.Week.Start, Compartment, Snapshot.Week.Start)

# Create lag features grouped by Departure Week and Compartment
df = df %>%
  group_by(Departure.Week.Start, Compartment) %>%
  arrange(Snapshot.Week.Start) %>%
  mutate(
    yield_last_week = lag(booked_yield, n = 1, order_by = Snapshot.Week.Start),
    loadfactor_last_week = lag(Load.Factor, n = 1, order_by = Snapshot.Week.Start),
    yield_4week_avg = rollmean(booked_yield, k = 4, fill = NA, align = "right")
  ) %>%
  ungroup()

# Drop rows with NA in lag features or target
rows_before = nrow(df)
df = df %>%
  filter(!is.na(yield_last_week) & 
           !is.na(loadfactor_last_week) & 
           !is.na(yield_4week_avg) &
           !is.na(booked_yield))
rows_removed = rows_before - nrow(df)

cat("\nStep 4 completed - Lag features created\n")
cat("Rows removed due to NA:", rows_removed, "\n")
cat("Final dataset:", nrow(df), "rows\n")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

cat("\n================================================================================\n")
cat("DATA PREPARATION COMPLETED\n")
cat("================================================================================\n\n")

cat("Final dimensions:", nrow(df), "rows x", ncol(df), "columns\n\n")

cat("Features created:\n")
cat("  Target: booked_yield\n")
cat("  Yield: flown_yield\n")
cat("  Engineered: remaining_seats, booking_pace, summer_loadfactor\n")
cat("  Lags: yield_last_week, loadfactor_last_week, yield_4week_avg\n")
cat("  Seasonality: Eid.Indicators, Ramadan.Indicators, Summer.Indicators\n\n")

# Summary of key features
summary_vars = c("booked_yield", "flown_yield", "Load.Factor", 
                 "remaining_seats", "booking_pace", "summer_loadfactor",
                 "yield_last_week", "loadfactor_last_week", "yield_4week_avg")

cat("Summary statistics:\n")
print(summary(df[, summary_vars]))

cat("\n================================================================================\n")
cat("Ready for next steps:\n")
cat("  • Train/test split\n")
cat("  • Random Forest model building\n")
cat("  • Model evaluation\n")
cat("================================================================================\n\n")

# The dataset 'df' is now ready for modeling

# Airline Revenue Management - Yield Prediction Model
# Model Building & Evaluation

# Additional libraries for modeling (matching user's style)
library(tidymodels)
library(vip)

# ============================================================================
# STEP 1: CORRELATION MATRIX
# ============================================================================

cat("\n")
cat("================================================================================\n")
cat("STEP 1: CORRELATION MATRIX\n")
cat("================================================================================\n\n")

# Select numeric variables for correlation analysis
numeric_vars = df %>%
  select(booked_yield, flown_yield, Load.Factor, remaining_seats, 
         booking_pace, summer_loadfactor, Eid.Indicators, Ramadan.Indicators,
         Summer.Indicators, yield_last_week, loadfactor_last_week, yield_4week_avg,
         Capacity, Booked.Passengers, Group.Load.Factor, 
         Availability.Closure.Percentage, Weeks.to.Departure) %>%
  select(where(is.numeric))

# Compute correlation matrix
cor_matrix = cor(numeric_vars, use = "complete.obs")

# Display correlations with Booked Yield
cat("Correlations with Booked Yield (Target):\n")
cat("─────────────────────────────────────────────────────────────────────────\n")
yield_cors = cor_matrix[, "booked_yield"] %>%
  sort(decreasing = TRUE) %>%
  round(3)

print(yield_cors)

# Simple correlation heatmap using base R
cat("\nGenerating correlation heatmap...\n")

# Create color palette
col_palette = colorRampPalette(c("blue", "white", "red"))(100)

# Plot heatmap
heatmap(cor_matrix, 
        col = col_palette,
        main = "Correlation Matrix - Yield Prediction Features",
        margins = c(10, 10),
        cexRow = 0.7,
        cexCol = 0.7)

cat("\n✓ Correlation analysis completed\n")

# ============================================================================
# STEP 2: TRAIN-TEST SPLIT (TIME-BASED)
# ============================================================================

cat("\n")
cat("================================================================================\n")
cat("STEP 2: TRAIN-TEST SPLIT (TIME-BASED)\n")
cat("================================================================================\n\n")

# Sort by time to ensure proper ordering
df = df %>%
  arrange(Departure.Week.Start, Snapshot.Week.Start)

# Calculate split point (80% train, 20% test)
n_rows = nrow(df)
split_point = floor(n_rows * 0.8)

# Create time-based split
train_data = df %>% slice(1:split_point)
test_data = df %>% slice((split_point + 1):n_rows)

cat("Data split (time-based, no shuffling):\n")
cat("─────────────────────────────────────────────────────────────────────────\n")
cat(sprintf("  Total rows: %s\n", format(n_rows, big.mark = ",")))
cat(sprintf("  Training set: %s rows (%.1f%%)\n", 
            format(nrow(train_data), big.mark = ","), 
            100 * nrow(train_data) / n_rows))
cat(sprintf("  Test set: %s rows (%.1f%%)\n", 
            format(nrow(test_data), big.mark = ","), 
            100 * nrow(test_data) / n_rows))

# Date ranges
cat("\nTime periods:\n")
cat(sprintf("  Training: %s to %s\n", 
            min(train_data$Departure.Week.Start),
            max(train_data$Departure.Week.Start)))
cat(sprintf("  Test: %s to %s\n\n", 
            min(test_data$Departure.Week.Start),
            max(test_data$Departure.Week.Start)))

cat("✓ Time-based split completed\n")

# ============================================================================
# STEP 3: BUILD RANDOM FOREST MODEL
# ============================================================================

cat("\n")
cat("================================================================================\n")
cat("STEP 3: RANDOM FOREST MODEL - YIELD PREDICTION\n")
cat("================================================================================\n\n")

# Create recipe
rf_recipe = recipe(booked_yield ~ flown_yield + Load.Factor + remaining_seats + 
                     booking_pace + summer_loadfactor + Eid.Indicators + 
                     Ramadan.Indicators + Summer.Indicators + yield_last_week + 
                     loadfactor_last_week + yield_4week_avg + Capacity + 
                     Booked.Passengers + Group.Load.Factor + 
                     Availability.Closure.Percentage + Weeks.to.Departure,
                   data = train_data)

cat("Model configuration:\n")
cat("─────────────────────────────────────────────────────────────────────────\n")
cat("  Model type: Random Forest Regressor (ranger)\n")
cat("  Target variable: booked_yield\n")
cat(sprintf("  Training samples: %s\n\n", format(nrow(train_data), big.mark = ",")))

# Define Random Forest model using ranger
rf_model_spec = rand_forest(mode = "regression",
                            trees = 500,
                            mtry = 4,
                            min_n = 5) %>%
  set_engine("ranger", importance = "impurity")

# Create workflow
rf_workflow = workflow() %>%
  add_model(rf_model_spec) %>%
  add_recipe(rf_recipe)

# Train model
cat("Training Random Forest model...\n")
set.seed(123)

rf_fit = rf_workflow %>%
  fit(data = train_data)

cat("\n✓ Model training completed\n")

# ============================================================================
# STEP 4: MODEL EVALUATION
# ============================================================================

cat("\n")
cat("================================================================================\n")
cat("STEP 4: MODEL PERFORMANCE EVALUATION\n")
cat("================================================================================\n\n")

# Make predictions
train_pred = predict(rf_fit, train_data) %>%
  bind_cols(train_data %>% select(booked_yield))

test_pred = predict(rf_fit, test_data) %>%
  bind_cols(test_data %>% select(booked_yield))

# Calculate metrics for training set
train_metrics = train_pred %>%
  metrics(truth = booked_yield, estimate = .pred)

# Calculate metrics for test set
test_metrics = test_pred %>%
  metrics(truth = booked_yield, estimate = .pred)

# Extract individual metrics
train_rmse = train_metrics %>% filter(.metric == "rmse") %>% pull(.estimate)
train_mae = train_metrics %>% filter(.metric == "mae") %>% pull(.estimate)
train_r2 = train_metrics %>% filter(.metric == "rsq") %>% pull(.estimate)

test_rmse = test_metrics %>% filter(.metric == "rmse") %>% pull(.estimate)
test_mae = test_metrics %>% filter(.metric == "mae") %>% pull(.estimate)
test_r2 = test_metrics %>% filter(.metric == "rsq") %>% pull(.estimate)

# Display results
cat("TRAINING SET PERFORMANCE:\n")
cat("─────────────────────────────────────────────────────────────────────────\n")
cat(sprintf("  RMSE: %.6f\n", train_rmse))
cat(sprintf("  MAE:  %.6f\n", train_mae))
cat(sprintf("  R²:   %.4f (%.2f%% variance explained)\n\n", train_r2, train_r2 * 100))

cat("TEST SET PERFORMANCE:\n")
cat("─────────────────────────────────────────────────────────────────────────\n")
cat(sprintf("  RMSE: %.6f\n", test_rmse))
cat(sprintf("  MAE:  %.6f\n", test_mae))
cat(sprintf("  R²:   %.4f (%.2f%% variance explained)\n\n", test_r2, test_r2 * 100))

# Performance comparison
cat("PERFORMANCE COMPARISON:\n")
cat("─────────────────────────────────────────────────────────────────────────\n")
rmse_diff = ((test_rmse - train_rmse) / train_rmse) * 100
r2_diff = ((train_r2 - test_r2) / train_r2) * 100

cat(sprintf("  RMSE difference: %.2f%% (test vs train)\n", rmse_diff))
cat(sprintf("  R² difference: %.2f%% (train vs test)\n\n", r2_diff))

# Overfitting check
if (r2_diff > 10) {
  cat("⚠ WARNING: Possible overfitting detected\n")
  cat("  Training R² is significantly higher than test R²\n")
  cat("  Consider:\n")
  cat("    • Reducing model complexity\n")
  cat("    • Adding more training data\n")
  cat("    • Feature selection\n\n")
} else {
  cat("✓ Model generalizes well - no significant overfitting\n\n")
}

# Plot actual vs predicted for test set
test_plot_data = test_pred %>%
  rename(actual = booked_yield, predicted = .pred)

ggplot(test_plot_data, aes(x = actual, y = predicted)) +
  geom_point(alpha = 0.3, color = "steelblue") +
  geom_abline(slope = 1, intercept = 0, color = "red", linewidth = 1) +
  labs(
    title = "Actual vs Predicted - Test Set",
    x = "Actual Booked Yield",
    y = "Predicted Booked Yield"
  ) +
  theme_minimal()

# ============================================================================
# STEP 5: FEATURE IMPORTANCE
# ============================================================================

cat("\n")
cat("================================================================================\n")
cat("STEP 5: FEATURE IMPORTANCE ANALYSIS\n")
cat("================================================================================\n\n")

# Extract fitted model
rf_fit_model = rf_fit %>%
  extract_fit_parsnip()

# Get feature importance using vip
importance_data = vip::vi(rf_fit_model)

# Display feature importance table
cat("Feature Importance Rankings:\n")
cat("─────────────────────────────────────────────────────────────────────────\n")
importance_table = importance_data %>%
  mutate(
    Rank = row_number(),
    Importance = round(Importance, 2)
  ) %>%
  select(Rank, Variable, Importance)

print(importance_table, n = Inf)

# Plot feature importance using vip
vip(rf_fit_model, 
    num_features = 16,
    aesthetics = list(fill = "steelblue")) +
  labs(title = "Feature Importance - Random Forest") +
  theme_minimal()

# Bar chart of top 10 features
top_10_features = importance_data %>%
  slice_head(n = 10)

ggplot(top_10_features, aes(x = reorder(Variable, Importance), y = Importance)) +
  geom_col(fill = "steelblue") +
  coord_flip() +
  labs(
    title = "Top 10 Features by Importance",
    x = "Feature",
    y = "Importance Score"
  ) +
  theme_minimal()

# ============================================================================
# STEP 6: INTERPRETATION
# ============================================================================

cat("\n")
cat("================================================================================\n")
cat("STEP 6: MODEL INTERPRETATION\n")
cat("================================================================================\n\n")

# Top 5 most important features
top5 = importance_data %>% slice_head(n = 5)

cat("TOP 5 KEY DRIVERS OF BOOKED YIELD:\n")
cat("─────────────────────────────────────────────────────────────────────────\n")
for (i in 1:5) {
  cat(sprintf("%d. %s\n", i, top5$Variable[i]))
  cat(sprintf("   Importance Score: %.2f\n", top5$Importance[i]))
  cat("\n")
}

cat("INSIGHTS:\n")
cat("─────────────────────────────────────────────────────────────────────────\n")
cat("The most influential variables for predicting Booked Yield are:\n\n")

for (i in 1:min(3, nrow(top5))) {
  feature_name = top5$Variable[i]
  
  # Provide context based on feature name
  if (grepl("yield", feature_name, ignore.case = TRUE)) {
    cat(sprintf("• %s: Historical yield patterns strongly predict future yield\n", 
                feature_name))
  } else if (grepl("load", feature_name, ignore.case = TRUE)) {
    cat(sprintf("• %s: Capacity utilization impacts pricing power\n", 
                feature_name))
  } else if (grepl("pace", feature_name, ignore.case = TRUE)) {
    cat(sprintf("• %s: Booking velocity indicates demand strength\n", 
                feature_name))
  } else if (grepl("remaining", feature_name, ignore.case = TRUE)) {
    cat(sprintf("• %s: Available inventory affects yield management\n", 
                feature_name))
  } else {
    cat(sprintf("• %s: Significant predictor of yield\n", feature_name))
  }
}

cat("\n")
cat("================================================================================\n")
cat("MODEL DEVELOPMENT COMPLETED\n")
cat("================================================================================\n\n")

cat("Summary:\n")
cat(sprintf("  ✓ Model trained on %s samples\n", format(nrow(train_data), big.mark = ",")))
cat(sprintf("  ✓ Test R²: %.4f\n", test_r2))
cat(sprintf("  ✓ Test RMSE: %.6f\n", test_rmse))
cat(sprintf("  ✓ Top predictor: %s\n\n", top5$Variable[1]))

cat("Model ready for:\n")
cat("  • Yield forecasting\n")
cat("  • What-if scenario analysis\n")
cat("  • Classification modeling (High/Medium/Low yield)\n")
cat("  • Revenue optimization strategies\n\n")

# Save model for later use
cat("Saving model...\n")
saveRDS(rf_fit, "rf_yield_model.rds")
cat("✓ Model saved as: rf_yield_model.rds\n\n")

# ============================================================================
# SAVE PREDICTIONS AND CREATE VISUALIZATION
# ============================================================================

cat("Saving predictions...\n")

# Combine train and test predictions with full data
train_results = train_pred %>%
  rename(actual_yield = booked_yield, predicted_yield = .pred) %>%
  bind_cols(train_data %>% select(Departure.Week.Start, Snapshot.Week.Start, Compartment)) %>%
  mutate(dataset = "Training")

test_results = test_pred %>%
  rename(actual_yield = booked_yield, predicted_yield = .pred) %>%
  bind_cols(test_data %>% select(Departure.Week.Start, Snapshot.Week.Start, Compartment)) %>%
  mutate(dataset = "Test")

# Combine all predictions
all_predictions = bind_rows(train_results, test_results) %>%
  mutate(
    error = actual_yield - predicted_yield,
    percent_error = ((actual_yield - predicted_yield) / actual_yield) * 100,
    abs_error = abs(error)
  ) %>%
  select(Departure.Week.Start, Snapshot.Week.Start, Compartment, 
         actual_yield, predicted_yield, error, percent_error, abs_error, dataset)

# Save to CSV
write.csv(all_predictions, "predicted_yield.csv", row.names = FALSE)
cat("✓ Predictions saved as: predicted_yield.csv\n")
cat(sprintf("  Total predictions: %s\n", format(nrow(all_predictions), big.mark = ",")))
cat(sprintf("  Training: %s\n", format(nrow(train_results), big.mark = ",")))
cat(sprintf("  Test: %s\n\n", format(nrow(test_results), big.mark = ",")))

# ============================================================================
# PLOT: FORECAST STYLE - ACTUAL (FULL HISTORY) + PREDICTION (TEST PERIOD)
# ============================================================================

cat("Creating forecast visualization...\n")

# Prepare data for forecast-style plot
# Full historical actual data
history_data = all_predictions %>%
  select(Snapshot.Week.Start, actual_yield, dataset) %>%
  rename(value = actual_yield) %>%
  mutate(type = "ACTUAL")

# Predicted values for test period only
forecast_data = test_results %>%
  select(Snapshot.Week.Start, predicted_yield) %>%
  rename(value = predicted_yield) %>%
  mutate(
    type = "RANDOM_FOREST",
    dataset = "Test"
  )

# Combine for plotting
plot_data = bind_rows(
  history_data,
  forecast_data
) %>%
  mutate(
    type = factor(type, levels = c("ACTUAL", "RANDOM_FOREST"))
  )

# Create forecast plot matching the user's style
p1 = ggplot(plot_data, aes(x = Snapshot.Week.Start, y = value, color = type, group = type)) +
  geom_line(linewidth = 1) +
  scale_color_manual(
    values = c("ACTUAL" = "#1f2937", "RANDOM_FOREST" = "#ef4444"),
    labels = c("ACTUAL", "RANDOM_FOREST")
  ) +
  labs(
    title = "Forecast Plot",
    x = NULL,
    y = NULL,
    color = "Legend"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(size = 18, face = "bold", hjust = 0),
    legend.position = "right",
    legend.title = element_text(size = 12, face = "bold"),
    legend.text = element_text(size = 11),
    panel.grid.major = element_line(color = "gray90"),
    panel.grid.minor = element_blank(),
    axis.text = element_text(size = 10)
  ) +
  scale_x_date(date_breaks = "6 months", date_labels = "%b %Y")

print(p1)

# Save plot
ggsave("forecast_plot.png", 
       plot = p1, 
       width = 12, 
       height = 6, 
       dpi = 300)

cat("✓ Forecast plot saved as: forecast_plot.png\n\n")

# ============================================================================
# ALTERNATIVE: ACTUAL VS PREDICTED (FULL TIMELINE WITH BOTH LINES)
# ============================================================================

# Create comparison plot with both lines throughout
comparison_data = all_predictions %>%
  select(Snapshot.Week.Start, actual_yield, predicted_yield, dataset) %>%
  pivot_longer(cols = c(actual_yield, predicted_yield),
               names_to = "type",
               values_to = "yield") %>%
  mutate(
    type = case_when(
      type == "actual_yield" ~ "Actual",
      type == "predicted_yield" ~ "Predicted"
    ),
    type = factor(type, levels = c("Actual", "Predicted"))
  )

p2 = ggplot(comparison_data, aes(x = Snapshot.Week.Start, y = yield, color = type)) +
  geom_line(linewidth = 0.8, alpha = 0.8) +
  geom_vline(xintercept = max(train_data$Snapshot.Week.Start), 
             linetype = "dashed", 
             color = "gray40", 
             linewidth = 0.8) +
  annotate("text", 
           x = max(train_data$Snapshot.Week.Start), 
           y = max(comparison_data$yield) * 0.95,
           label = "Train/Test Split", 
           angle = 90, 
           vjust = -0.5,
           size = 3) +
  scale_color_manual(values = c("Actual" = "#1f2937", "Predicted" = "#ef4444")) +
  labs(
    title = "Booked Yield: Actual vs Predicted",
    subtitle = sprintf("Random Forest Model | Test R² = %.4f | RMSE = %.6f", 
                       test_r2, test_rmse),
    x = "Snapshot Week",
    y = "Booked Yield",
    color = "Type"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(size = 14, face = "bold"),
    plot.subtitle = element_text(size = 11, color = "gray40"),
    legend.position = "top",
    axis.text.x = element_text(angle = 45, hjust = 1)
  )

print(p2)

# Save comparison plot
ggsave("yield_actual_vs_predicted.png", 
       plot = p2, 
       width = 12, 
       height = 6, 
       dpi = 300)

cat("✓ Comparison plot saved as: yield_actual_vs_predicted.png\n\n")

# ============================================================================
# SUMMARY STATISTICS
# ============================================================================

cat("Prediction Summary:\n")
cat("─────────────────────────────────────────────────────────────────────────\n")

summary_stats = all_predictions %>%
  group_by(dataset) %>%
  summarise(
    n = n(),
    mean_actual = mean(actual_yield),
    mean_predicted = mean(predicted_yield),
    mean_abs_error = mean(abs_error),
    median_abs_error = median(abs_error),
    max_abs_error = max(abs_error)
  )

print(summary_stats)

cat("\n")
cat("================================================================================\n\n")

# ============================================================================
# FUTURE FORECAST: NEXT 52 WEEKS
# ============================================================================

cat("\n")
cat("================================================================================\n")
cat("FUTURE FORECAST: NEXT 52 WEEKS PREDICTION\n")
cat("================================================================================\n\n")

# Get the last date in the dataset
last_date = max(df$Snapshot.Week.Start)
cat(sprintf("Last date in dataset: %s\n", last_date))
cat("Creating 52-week forecast...\n\n")

# Create future dates (next 52 weeks)
future_dates = seq(last_date + weeks(1), by = "week", length.out = 52)

# Get unique compartments from original data
compartments = unique(df$Compartment)

# Create future dataset template
future_data = expand_grid(
  Snapshot.Week.Start = future_dates,
  Compartment = compartments
) %>%
  mutate(
    Departure.Week.Start = Snapshot.Week.Start,
    Weeks.to.Departure = 1
  )

cat(sprintf("Future forecast rows to generate: %s\n", nrow(future_data)))
cat(sprintf("Forecast period: %s to %s\n\n", min(future_dates), max(future_dates)))

# Get the last known values for each compartment
last_known_values = df %>%
  group_by(Compartment) %>%
  arrange(Snapshot.Week.Start) %>%
  slice_tail(n = 1) %>%
  select(
    Compartment,
    flown_yield,
    Load.Factor,
    Capacity,
    Booked.Passengers,
    Group.Load.Factor,
    Availability.Closure.Percentage
  )

# Merge last known values into future data
future_data = future_data %>%
  left_join(last_known_values, by = "Compartment")

# Calculate derived features for future data
future_data = future_data %>%
  mutate(
    remaining_seats = Capacity * 0.3,
    booking_pace = Booked.Passengers / Weeks.to.Departure,
    month = month(Snapshot.Week.Start),
    Summer.Indicators = if_else(month %in% c(6, 7, 8), 1, 0),
    Ramadan.Indicators = 0,
    Eid.Indicators = 0,
    summer_loadfactor = Summer.Indicators * Load.Factor
  )

# Get last 4 weeks of yield for lag features
lag_values = df %>%
  group_by(Compartment) %>%
  arrange(Snapshot.Week.Start) %>%
  slice_tail(n = 4) %>%
  summarise(
    yield_last_week = last(booked_yield),
    loadfactor_last_week = last(Load.Factor),
    yield_4week_avg = mean(booked_yield, na.rm = TRUE)
  )

# Merge lag values
future_data = future_data %>%
  left_join(lag_values, by = "Compartment") %>%
  select(-month)

cat("Future data prepared with features\n\n")

# Make predictions for future 52 weeks
cat("Generating 52-week forecast...\n")

future_predictions = predict(rf_fit, future_data) %>%
  bind_cols(future_data %>% select(Snapshot.Week.Start, Compartment)) %>%
  rename(predicted_yield = .pred)

cat("✓ Forecast generated successfully\n\n")

# Display forecast summary
cat("Forecast Summary:\n")
cat("─────────────────────────────────────────────────────────────────────────\n")
forecast_summary = future_predictions %>%
  summarise(
    min_yield = min(predicted_yield),
    max_yield = max(predicted_yield),
    mean_yield = mean(predicted_yield),
    median_yield = median(predicted_yield)
  )

cat(sprintf("  Min predicted yield: %.6f\n", forecast_summary$min_yield))
cat(sprintf("  Max predicted yield: %.6f\n", forecast_summary$max_yield))
cat(sprintf("  Mean predicted yield: %.6f\n", forecast_summary$mean_yield))
cat(sprintf("  Median predicted yield: %.6f\n\n", forecast_summary$median_yield))

# Save future forecast
write.csv(future_predictions, "future_52week_forecast.csv", row.names = FALSE)
cat("✓ Future forecast saved as: future_52week_forecast.csv\n\n")

# ============================================================================
# COMPREHENSIVE FORECAST PLOT: HISTORY + FUTURE
# ============================================================================

cat("Creating comprehensive forecast visualization...\n")

# Prepare historical actual data
historical_actual = df %>%
  select(Snapshot.Week.Start, booked_yield) %>%
  mutate(
    type = "ACTUAL",
    source = "Historical"
  ) %>%
  rename(yield = booked_yield)

# Prepare future predictions
future_forecast = future_predictions %>%
  select(Snapshot.Week.Start, predicted_yield) %>%
  mutate(
    type = "RANDOM_FOREST",
    source = "Future"
  ) %>%
  rename(yield = predicted_yield)

# Combine all data
comprehensive_data = bind_rows(
  historical_actual,
  future_forecast
)

# Create comprehensive forecast plot
p_forecast = ggplot(comprehensive_data, aes(x = Snapshot.Week.Start, y = yield, color = type)) +
  geom_line(linewidth = 1) +
  geom_vline(xintercept = last_date, 
             linetype = "dashed", 
             color = "gray50", 
             linewidth = 0.8) +
  annotate("text", 
           x = last_date, 
           y = max(comprehensive_data$yield) * 0.95,
           label = "Forecast Start", 
           angle = 90, 
           vjust = -0.5,
           size = 3) +
  scale_color_manual(
    values = c("ACTUAL" = "#1f2937", "RANDOM_FOREST" = "#ef4444"),
    labels = c("ACTUAL", "RANDOM_FOREST")
  ) +
  labs(
    title = "Forecast Plot: Historical + 52-Week Future Prediction",
    subtitle = sprintf("Random Forest | Test R² = %.4f", test_r2),
    x = NULL,
    y = "Booked Yield",
    color = "Legend"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(size = 18, face = "bold", hjust = 0),
    plot.subtitle = element_text(size = 12, color = "gray40"),
    legend.position = "right",
    legend.title = element_text(size = 12, face = "bold"),
    legend.text = element_text(size = 11),
    panel.grid.major = element_line(color = "gray90"),
    panel.grid.minor = element_blank(),
    axis.text = element_text(size = 10),
    axis.text.x = element_text(angle = 45, hjust = 1)
  ) +
  scale_x_date(date_breaks = "3 months", date_labels = "%b %Y")

print(p_forecast)

# Save comprehensive forecast plot
ggsave("forecast_plot_52weeks.png", 
       plot = p_forecast, 
       width = 14, 
       height = 7, 
       dpi = 300)

cat("✓ Comprehensive forecast plot saved as: forecast_plot_52weeks.png\n\n")

cat("================================================================================\n")
cat("52-WEEK FORECAST COMPLETED\n")
cat("================================================================================\n\n")

cat("Outputs generated:\n")
cat("  1. future_52week_forecast.csv - Next 52 weeks predictions\n")
cat("  2. forecast_plot_52weeks.png - Visual showing history + future\n\n")

cat(sprintf("Forecast period: %s to %s\n", min(future_dates), max(future_dates)))
cat(sprintf("Average predicted yield: %.6f\n\n", forecast_summary$mean_yield))

cat("================================================================================\n\n")