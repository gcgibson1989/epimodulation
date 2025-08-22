################################################################
# Run single model and calculate mean absolute error from
#  the true reported hospitalizations
# Hospitalizations cannot be negative => projection min = 0
# Emily Javan - 2023.10.09 - ATX
################################################################

# Abstractable fit/predict section for any model
fit_spline <- function(y) {
  mgcv::gam(y ~ s(t, k=20), data = data.frame(y=y+1, t=1:length(y)))
}
predict_spline <- function(model, h, len_train) {
  as.numeric(pmax(0, predict(model, newdata = data.frame(t = (len_train+1):(len_train+h)))))
}
# ETS model
fit_ets <- function(y) {
  forecast::ets(y)
}
predict_ets <- function(model, h, len_train) {
  as.numeric(pmax(0, forecast::forecast(model, h = h)$mean))
}

fit_arima <- function(y) {
  forecast::auto.arima(y)
}
predict_arima <- function(model, h, len_train) {
  as.numeric(pmax(0, forecast::forecast(model, h=h)$mean))
}

fit_hw <- function(y) {
  forecast::holt(y, h=28)
}
predict_hw <- function(model, h, len_train) {
  # model$mean already contains h forecasts
  as.numeric(pmax(0, model$mean))
}
fit_prophet <- function(y) {
  # Use explicit Date sequence for ds
  n <- length(y)
  ds <- seq.Date(Sys.Date() - n + 1, Sys.Date(), by = "day")
  df <- data.frame(ds = ds, y = y)
  m <- prophet::prophet(
    df,
    yearly.seasonality = FALSE,
    weekly.seasonality = FALSE,
    daily.seasonality = FALSE,
    verbose = FALSE
  )
  m
}

predict_prophet <- function(model, h, len_train) {
  # Ensure ds is always Date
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
  # Naive: Predict on next integer time points (not recursive, but for demo)
  pred_idx <- (len_train + 1):(len_train + h)
  as.numeric(pmax(0, predict(model, matrix(pred_idx))))
}


cast_to_df <- function(array_3d) {
  d <- dim(array_3d)
  values <- array_3d[1, 1, 1]  # dummy just to predefine
  
  # Preallocate vectors
  n <- prod(d)
  idx1 <- integer(n)
  idx2 <- integer(n)
  idx3 <- integer(n)
  values <- numeric(n)
  
  count <- 1
  for (i in 1:d[1]) {
    for (j in 1:d[2]) {
      for (k in 1:d[3]) {
        idx1[count] <- i
        idx2[count] <- j
        idx3[count] <- k
        values[count] <- array_3d[i, j, k]
        count <- count + 1
      }
    }
  }
  
  df <- data.frame(
    state = idx1,
    date  = idx2,
    h     = idx3,
    mse   = values
  )
  return(df)
}



library(rjags)
library(jagsUI)
library(covidHubUtils)
library(tidyverse)
library(forecast)

hosps = load_truth(truth_source="HealthData", target_variable="inc hosp")
unique_states <- unique(hosps$location_name)

start_date    = as.Date("2020-07-14")
end_date      = as.Date("2023-09-15")-(4*7)
date_seq <- seq(start_date,end_date,by=7)
forecast_len <- 28

unique_states <- setdiff(unique_states,"American Samoa")
unique_states <- setdiff(unique_states,"United States")
#≥unique_states <- c("California")
run_eval <- function(fit_fn = fit_spline, pred_fn = predict_spline, window_lag=10000, include_hist=F) {
  mse_df_ar <- array(NA,dim=c(length(unique_states),length(date_seq),28))
  mse_df_sm <- array(NA,dim=c(length(unique_states),length(date_seq),28))
  forecasts <- array(NA,dim=c(length(unique_states),length(date_seq),28))
  truth_ <- array(NA,dim=c(length(unique_states),length(date_seq),28))
  min_date_idx <- 10
  for (state_idx in seq_along(unique_states)){
    state <- unique_states[state_idx]
    hosps_state <- hosps[hosps$location_name == state,]
    for (date_idx in min_date_idx:length(date_seq)){
      predict_to_date <- date_seq[date_idx]
      hosps_local <- hosps_state %>%
        arrange(target_end_date) %>%
        mutate(target_end_date = as.Date(target_end_date)) %>%
        filter(target_end_date <= predict_to_date) %>%
        filter(target_end_date > start_date)
      train_hosps = hosps_local %>% filter(target_end_date <= end_date)
      hosps_truth <- hosps[hosps$location_name == state,] %>%
        arrange(target_end_date) %>%
        mutate(target_end_date = as.Date(target_end_date)) %>%
        filter(target_end_date <= predict_to_date + 28) %>%
        filter(target_end_date > start_date)
      data_to_train <- tail(train_hosps$value,200)
      model_fit <- fit_fn(data_to_train)
      arrrr_preds <- pred_fn(model_fit, 28, length(data_to_train))
      if (date_idx > min_date_idx){
        prev_indices <- max((date_idx-window_lag),1):(date_idx-1)
        n_prev <- length(prev_indices)
        forecasts_modified <- matrix(forecasts[state_idx, prev_indices, ], nrow=n_prev, ncol=28)
        truths_modified     <- matrix(truth_[state_idx, prev_indices, ], nrow=n_prev, ncol=28)
        # Compose cumsum matrix with/without true history as you desire
        if (include_hist) {
          # Use the 1st value of each row as "known truth" and rest as forecast
          cumsum_mat <- matrix(NA, nrow=n_prev, ncol=28)
          for (k in seq_len(n_prev)) {
            hist_val <- truths_modified[k, 1] # only first step, rest forecast
            fc_vals  <- forecasts_modified[k, ]
            vals     <- c(hist_val, fc_vals[-1])
            cumsum_mat[k, ] <- cumsum(ifelse(is.na(vals), 0, vals))
          }
        } else {
          # Only forecast values
          cumsum_mat <- matrix(NA, nrow=n_prev, ncol=28)
          for (k in seq_len(n_prev)) {
            fc_vals   <- forecasts_modified[k, ]
            cumsum_mat[k, ] <- cumsum(ifelse(is.na(fc_vals), 0, fc_vals))
          }
        }
        # mask for valid comparisons
        mask <- (!is.na(forecasts_modified)) & (!is.na(cumsum_mat)) & (!is.na(truths_modified))
        loss_f <- function(theta){
          f_theta <- forecasts_modified * exp(-theta * cumsum_mat)
          if (sum(mask, na.rm=TRUE) == 0) return(1e10)
          mean(abs(f_theta[mask] - truths_modified[mask]), na.rm=TRUE)
        }
        optim_call <- optim(1e-5, f=loss_f, lower=0, upper=1, method='L-BFGS-B')
        temp_proj <- arrrr_preds * exp(-optim_call$par * cumsum(arrrr_preds))
      } else{
        temp_proj <- arrrr_preds
      }
      mse_df_ar[state_idx,date_idx,] <- abs(tail(arrrr_preds,28)-tail(hosps_truth$value,28))
      mse_df_sm[state_idx,date_idx,] <- abs(tail(temp_proj,28)-tail(hosps_truth$value,28))
      forecasts[state_idx,date_idx,] <-tail(arrrr_preds,28)
      truth_[state_idx,date_idx,] <- tail(hosps_truth$value,28)
    }
  }
  mse_df_spline_formatted <-cast_to_df(mse_df_ar)
  mse_df_spline_sm_formatted <-cast_to_df(mse_df_sm)
  mse_df_spline_formatted$model <- "original"
  mse_df_spline_sm_formatted$model <- "epimodulated"
  # mse_df_spline_formatted$diff <- mse_df_spline_formatted$mse - mse_df_spline_sm_formatted$mse
  cat((1-mean(mse_df_spline_sm_formatted$mse,na.rm=T)/mean(mse_df_spline_formatted$mse,na.rm=T))*100, "\n")
  total_out <- do.call(rbind,list(mse_df_spline_formatted, mse_df_spline_sm_formatted))
  return (total_out)
}

# Run all models with both include_hist = FALSE and TRUE

model_list <- list(
  spline = list(fit_fn = fit_spline, pred_fn = predict_spline),
  hw     = list(fit_fn = fit_hw,     pred_fn = predict_hw),
  ets    = list(fit_fn = fit_ets,    pred_fn = predict_ets),
  arima  = list(fit_fn = fit_arima,  pred_fn = predict_arima),
  lgb    = list(fit_fn = fit_lgb,    pred_fn = predict_lgb),
  prophet= list(fit_fn = fit_prophet,pred_fn = predict_prophet)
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

tot_df
write.csv(x=results,file = "covid_results_full_history.csv")
#results <- read.csv("results.csv")
