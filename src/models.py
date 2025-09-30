# src/models.py

import pandas as pd
import numpy as np
import statsmodels.api as sm
from prophet import Prophet

# ------------------------
# 1. SARIMAX MODEL
# ------------------------
def train_sarimax(df, endog_col="log_price", exog_cols=None, order=(1, 1, 1), seasonal_order=(0,0,0,12)):
    """
    Train SARIMAX model with optional exogenous variables.
    
    Parameters:
        df : pd.DataFrame
            Dataframe with processed features
        endog_col : str
            Column to predict (log_price)
        exog_cols : list of str
            Columns to use as exogenous variables
        order : tuple
            ARIMA(p,d,q) order
        seasonal_order : tuple
            Seasonal order (P,D,Q,s)
            
    Returns:
        results : SARIMAXResults
            Fitted SARIMAX model
    """
    exog = df[exog_cols] if exog_cols else None
    model = sm.tsa.statespace.SARIMAX(df[endog_col],
                                      exog=exog,
                                      order=order,
                                      seasonal_order=seasonal_order,
                                      enforce_stationarity=False,
                                      enforce_invertibility=False)
    res = model.fit(disp=False)
    print(res.summary())
    return res

# ------------------------
# 2. FORECAST FUNCTION
# ------------------------
def forecast_sarimax(res, steps, exog_future=None):
    """
    Produce forecast from SARIMAX model with confidence intervals.
    
    Parameters:
        res : SARIMAXResults
        steps : int
            Number of periods to forecast
        exog_future : pd.DataFrame
            Future values of exogenous variables (steps rows)
    
    Returns:
        forecast_df : pd.DataFrame
            Predicted mean and 95% confidence intervals
    """
    fc = res.get_forecast(steps=steps, exog=exog_future)
    pred_mean = np.exp(fc.predicted_mean)  # revert log transformation
    conf_int = np.exp(fc.conf_int())       # revert CI
    forecast_df = pd.DataFrame({
        "forecast": pred_mean,
        "lower_ci": conf_int.iloc[:, 0],
        "upper_ci": conf_int.iloc[:, 1]
    })
    return forecast_df

# ------------------------
# 3. PROPHET MODEL (optional)
# ------------------------
def train_prophet(df, date_col="Date", target_col="Brent_Price", extra_regressors=None):
    """
    Train Prophet model with optional extra regressors
    """
    df_prophet = df[[date_col, target_col]].rename(columns={date_col:"ds", target_col:"y"})
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    
    # Add extra regressors
    if extra_regressors:
        for reg in extra_regressors:
            m.add_regressor(reg)
    
    m.fit(df_prophet)
    return m

def forecast_prophet(model, periods, freq='M'):
    future = model.make_future_dataframe(periods=periods, freq=freq)
    forecast = model.predict(future)
    return forecast[["ds","yhat","yhat_lower","yhat_upper"]]
