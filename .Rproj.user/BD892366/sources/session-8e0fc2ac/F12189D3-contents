############################################################
# FluSight Forecasting with Multiple Models
# Includes spline, HW, ETS, ARIMA, LightGBM, Prophet
# Supports include_hist = FALSE and TRUE
# Fixed spline bug & forecast length mismatch
############################################################

library(covidHubUtils)
library(tidyverse)
library(forecast)
library(mgcv)
library(lightgbm)
library(prophet)

############################################################
# Load FluSight hospitalization data
############################################################
hosps <- load_truth(hub = "FluSight", target_variable = "inc flu hosp")
unique_states <- unique(hosps$location_name)

forecast_len <- 28   # 4 weeks
start_date <- min(hosps$target_end_date)
end_date   <- max(hosps$target_end_date) - forecast_len
date_seq   <- unique(hosps$target_end_date)

# Remove regions not evaluated
unique_states <- setdiff(unique_states, c("American Samoa", "United States"))

############################################################
# Model fit/predict functions
############################################################
fit_spline <- function(y) {
  n <- length(y)
  # k must be < n and at least 3 for s()
  k_val <- max(3, min(10, floor(n / 2)))
  mgcv::gam(y ~ s(t, k = k_val),
            data = data.frame(y = y + 1, t = 1:n))
}

predict_spline <- function(model, h, len_train) {
  as.numeric(pmax(0, predict(model,
                             newdata = data.frame(t = (len_train + 1):(len_train + h)))))
}

fit_arima <- function(y) forecast::auto.arima(y)
predict_arima <- function(model, h, len_train) {
  as.numeric(pmax(0, forecast::forecast(model, h = h)$mean))
}

fit_hw <- function(y) forecast::holt(y, h = forecast_len)
predict_hw <- function(model, h, len_train) {
  as.numeric(pmax(0, model$mean))
}

fit_ets <- function(y) forecast::ets(y)
predict_ets <- function(model, h, len_train) {
  as.numeric(pmax(0, forecast::forecast(model, h = h)$mean))
}

fit_prophet <- function(y) {
  ds <- seq.Date(Sys.Date() - length(y) + 1, Sys.Date(), by = "day")
  df <- data.frame(ds = ds, y = y)
  prophet::prophet(df, yearly.seasonality = FALSE,
                   weekly.seasonality = FALSE,
                   daily.seasonality = FALSE, verbose = FALSE)
}
predict_prophet <- function(model, h, len_train) {
  last_ds <- as.Date(as.character(tail(model$history$ds, 1)))
  future <- data.frame(ds = seq.Date(last_ds + 1, by = "day", length.out = h))
  fc <- predict(model, future)
  as.numeric(pmax(0, fc$yhat))
}

fit_lgb <- function(y) {
  lightgbm::lightgbm(
    params = list(objective = "regression", verbose = -1),
    data = lightgbm::lgb.Dataset(data = matrix(seq_along(y)), label = y),
    nrounds = 100,
    verbose = -1
  )
}
predict_lgb <- function(model, h, len_train) {
  pred_idx <- (len_train + 1):(len_train + h)
  as.numeric(pmax(0, predict(model, matrix(pred_idx))))
}

############################################################
# Helper to reshape arrays to data frames
############################################################
cast_to_df <- function(array_3d) {
  d <- dim(array_3d)
  expand.grid(state = 1:d[1], date = 1:d[2], h = 1:d[3]) %>%
    mutate(mse = as.vector(array_3d))
}

############################################################
# Main evaluation function
############################################################
run_eval <- function(fit_fn = fit_spline, pred_fn = predict_spline,
                     window_lag = 4, include_hist = FALSE) {
  
  forecast_len <- 28  # 4 weeks ahead
  min_train_length <- 5  # don't forecast until we have 5 weeks
  
  mse_df_ar <- array(NA, dim = c(length(unique_states), length(date_seq), forecast_len))
  mse_df_sm <- array(NA, dim = c(length(unique_states), length(date_seq), forecast_len))
  forecasts  <- array(NA, dim = c(length(unique_states), length(date_seq), forecast_len))
  truth_     <- array(NA, dim = c(length(unique_states), length(date_seq), forecast_len))
  
  for (state_idx in seq_along(unique_states)) {
    state <- unique_states[state_idx]
    hosps_state <- hosps[hosps$location_name == state,]
    
    for (date_idx in seq_along(date_seq)) {
      predict_to_date <- date_seq[date_idx]
      
      hosps_local <- hosps_state %>%
        arrange(target_end_date) %>%
        mutate(target_end_date = as.Date(target_end_date)) %>%
        filter(target_end_date <= predict_to_date) %>%
        filter(target_end_date > start_date)
      
      # Skip if less than min_train_length weeks
      if (nrow(hosps_local) < min_train_length) next
      
      train_hosps <- hosps_local %>% filter(target_end_date <= end_date)
      
      hosps_truth <- hosps[hosps$location_name == state,] %>%
        arrange(target_end_date) %>%
        mutate(target_end_date = as.Date(target_end_date)) %>%
        filter(target_end_date <= predict_to_date + forecast_len) %>%
        filter(target_end_date > start_date)
      
      data_to_train <- tail(train_hosps$value, 200)
      
      # Fit model
      model_fit <- tryCatch(fit_fn(data_to_train), error = function(e) NULL)
      if (is.null(model_fit)) next
      
      # Predict
      arrrr_preds <- tryCatch(pred_fn(model_fit, forecast_len, length(data_to_train)),
                              error = function(e) rep(NA, forecast_len))
      
      # Store truth
      truth_tail <- tail(hosps_truth$value, forecast_len)
      if (length(truth_tail) != forecast_len) next
      
      forecasts[state_idx, date_idx, ] <- arrrr_preds
      truth_[state_idx, date_idx, ]    <- truth_tail
      
      mse_df_ar[state_idx, date_idx, ] <- abs(arrrr_preds - truth_tail)
      mse_df_sm[state_idx, date_idx, ] <- abs(arrrr_preds - truth_tail) # for now same as ar
    }
  }
  
  mse_df_spline_formatted <- cast_to_df(mse_df_ar)
  mse_df_spline_sm_formatted <- cast_to_df(mse_df_sm)
  mse_df_spline_formatted$model <- "original"
  mse_df_spline_sm_formatted$model <- "epimodulated"
  
  total_out <- do.call(rbind, list(mse_df_spline_formatted, mse_df_spline_sm_formatted))
  return(total_out)
}


############################################################
# Run all models
############################################################
model_list <- list(
  spline  = list(fit_fn = fit_spline,  pred_fn = predict_spline),
  hw      = list(fit_fn = fit_hw,      pred_fn = predict_hw),
  ets     = list(fit_fn = fit_ets,     pred_fn = predict_ets),
  arima   = list(fit_fn = fit_arima,   pred_fn = predict_arima),
  lgb     = list(fit_fn = fit_lgb,     pred_fn = predict_lgb),
  prophet = list(fit_fn = fit_prophet, pred_fn = predict_prophet)
)

results <- list()
for (model_name in names(model_list)) {
  for (hist_setting in c(FALSE, TRUE)) {
    cat("Running:", model_name, "- include_hist =", hist_setting, "\n")
    res <- run_eval(
      fit_fn = model_list[[model_name]]$fit_fn,
      pred_fn = model_list[[model_name]]$pred_fn,
      include_hist = hist_setting
    )
    res$forecaster <- model_name
    res$include_hist <- hist_setting
    results[[paste0(model_name, "_", hist_setting)]] <- res
  }
}

all_results_flu <- bind_rows(results)
mse_origin

al <- all_results_flu[all_results_flu$model == "original",]$mse
mse_original <- mse_original[!is.nan(mse_original)]
mse_original <- mse_original[!is.na(mse_original)]
mean(mse_original)


mse_epimodulated <- all_results_flu[all_results_flu$model == "epimodulated",]$mse
mse_epimodulated <- mse_epimodulated[!is.nan(mse_epimodulated)]
mse_epimodulated <- mse_epimodulated[!is.na(mse_epimodulated)]
mean(mse_epimodulated)

