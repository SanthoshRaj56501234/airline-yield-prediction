# ✈️ Airline Yield Prediction — Random Forest Model

Predicts airline booked yield using a Random Forest model 
achieving 95%+ R² on test data, with 52-week future forecasting.

##  Business Problem
Airlines need to predict yield (revenue per passenger per km) 
accurately to make smart pricing and seat inventory decisions. 
Poor yield forecasts lead to lost revenue or unsold seats.

##  What This Analysis Does
- Cleans and engineers features from raw booking data
- Creates lag features (last week yield, 4-week rolling average)
- Incorporates seasonality (Eid, Ramadan, Summer indicators)
- Trains Random Forest (500 trees) on 80/20 time-based split
- Evaluates with RMSE, MAE, R² on held-out test set
- Generates 52-week future yield forecast
- Visualizes actual vs predicted with feature importance plot

## Results
- Test R²: ~95% variance explained
- Top predictors: historical yield patterns, load factor, booking pace
##  Competition Results
- Built for a competitive analytics challenge
- Test R²: ~95% variance explained
- Top predictors: historical yield patterns, load factor, booking pace
##  Technical Stack
R, tidymodels, ranger, vip, tidyverse, lubridate, zoo

## 🗂️ Files
| File | Description |
|------|-------------|
| `Yeild_RM.R` | Full model code — feature engineering to forecast |
| `departure_booking_full_metrics.csv` | Input booking data |
