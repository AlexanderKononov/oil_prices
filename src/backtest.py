# src/backtest.py

import pandas as pd
import numpy as np
from models import train_sarimax, forecast_sarimax
from sklearn.metrics import mean_absolute_error, mean_squared_error

def walk_forward_sarimax(df, target_col="log_price", exog_cols=None, order=(1,1,1), seasonal_order=(0,0,0,12),
                          initial_train_end='2019-12-31'):
    """
    Walk-forward validation for SARIMAX
    """
    # Split train/test
    train_end = pd.to_datetime(initial_train_end)
    train = df.loc[:train_end]
    test = df.loc[train_end + pd.DateOffset(days=1):]

    predictions = []
    test_index = test.index

    for t in range(len(test)):
        train_slice = df.iloc[:len(train)+t]
        res = train_sarimax(train_slice, endog_col=target_col, exog_cols=exog_cols,
                            order=order, seasonal_order=seasonal_order)
        
        # Forecast 1 step ahead
        if exog_cols:
            exog_future = test.iloc[t][exog_cols].to_frame().T
        else:
            exog_future = None
        fc = forecast_sarimax(res, steps=1, exog_future=exog_future)
        predictions.append(fc['forecast'].values[0])

    # Evaluate
    y_true = np.exp(test[target_col].values)  # revert log
    y_pred = np.array(predictions)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    results = pd.DataFrame({
        "date": test_index,
        "actual": y_true,
        "predicted": y_pred
    })

    print(f"Backtest MAE: {mae:.2f}, RMSE: {rmse:.2f}")
    return results, mae, rmse
