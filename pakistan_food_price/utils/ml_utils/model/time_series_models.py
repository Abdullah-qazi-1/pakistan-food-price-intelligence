"""
Time-Series Forecasting Models
LSTM only — ARIMA hata diya (convergence issues ki wajah se)
ARIMAForecast class dummy rakhi hai taake baaki code break na ho
"""

import numpy as np
import pandas as pd
import warnings
from typing import Tuple, Dict, List
import sys

from pakistan_food_price.logging.logger import logger
from pakistan_food_price.exception.exception import PakistanFoodException

warnings.filterwarnings('ignore')

try:
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.metrics import mean_absolute_error, mean_squared_error
except ImportError as e:
    logger.warning(f"Some dependencies not available: {e}")


# ── Dummy ARIMA — sirf isliye rakhi hai taake import break na ho ─────────────
class ARIMAForecast:
    """Disabled — compatibility ke liye sirf class rakhi hai."""
    def __init__(self, order=(1, 1, 1), seasonal_order=None):
        self.order = order
    def fit(self, timeseries):
        return 0.0
    def forecast(self, periods):
        zeros = np.zeros(periods)
        return zeros, zeros, zeros
    def evaluate(self, test_data):
        return {"mae": 0, "rmse": 0, "mape": 0}


# ── LSTM Model ────────────────────────────────────────────────────────────────
class LSTMForecast:
    """
    LSTM Neural Network — food prices predict karta hai.
    12 mahine ka history dekh ke next N months forecast karta hai.
    """

    def __init__(self, lookback_window=12, lstm_units=50,
                 epochs=50, batch_size=16, dropout=0.2):
        self.lookback_window = lookback_window
        self.lstm_units = lstm_units
        self.epochs = epochs
        self.batch_size = batch_size
        self.dropout = dropout
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.data_mean = None
        self.data_std = None

    def _create_sequences(self, data):
        X, y = [], []
        for i in range(len(data) - self.lookback_window):
            X.append(data[i:i + self.lookback_window])
            y.append(data[i + self.lookback_window])
        return np.array(X), np.array(y)

    def fit(self, timeseries):
        try:
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import LSTM, Dense, Dropout
            from tensorflow.keras.optimizers import Adam

            logger.info(f"LSTM fitting (lookback={self.lookback_window}, epochs={self.epochs})")

            self.data_mean = np.mean(timeseries)
            self.data_std = np.std(timeseries)
            scaled = self.scaler.fit_transform(timeseries.reshape(-1, 1))

            if len(scaled) < self.lookback_window + 1:
                logger.warning("Data kam hai LSTM ke liye")
                return 0.0

            X, y = self._create_sequences(scaled.flatten())
            if len(X) == 0:
                return 0.0

            self.model = Sequential([
                LSTM(self.lstm_units, activation='relu',
                     input_shape=(self.lookback_window, 1)),
                Dropout(self.dropout),
                Dense(25, activation='relu'),
                Dense(1, activation='linear')
            ])
            self.model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
            self.model.fit(
                X.reshape(-1, self.lookback_window, 1), y,
                epochs=self.epochs, batch_size=self.batch_size,
                verbose=0, validation_split=0.1
            )

            preds = self.model.predict(
                X.reshape(-1, self.lookback_window, 1), verbose=0)
            mae = mean_absolute_error(y, preds)
            logger.info(f"LSTM trained. MAE: {mae:.2f}")
            return mae

        except Exception as e:
            raise PakistanFoodException(e, sys)

    def forecast(self, timeseries, periods):
        try:
            if self.model is None:
                raise ValueError("Pehle fit() call karo")

            scaled = self.scaler.transform(timeseries.reshape(-1, 1)).flatten()
            seq = scaled[-self.lookback_window:].copy()
            preds = []

            for _ in range(periods):
                p = self.model.predict(
                    seq.reshape(1, self.lookback_window, 1), verbose=0)[0, 0]
                preds.append(p)
                seq = np.append(seq[1:], p)

            preds = self.scaler.inverse_transform(
                np.array(preds).reshape(-1, 1)).flatten()

            std = np.std(timeseries) * 0.1
            return preds, preds - 1.96 * std, preds + 1.96 * std

        except Exception as e:
            raise PakistanFoodException(e, sys)

    def evaluate(self, test_data, timeseries):
        try:
            if self.model is None:
                raise ValueError("Model fit nahi hua")
            fv, _, _ = self.forecast(timeseries, len(test_data))
            fv = np.asarray(fv).flatten()
            td = np.asarray(test_data).flatten()
            n = min(len(td), len(fv))
            mae  = mean_absolute_error(td[:n], fv[:n])
            rmse = np.sqrt(mean_squared_error(td[:n], fv[:n]))
            mape = np.mean(np.abs((td[:n] - fv[:n]) / (td[:n] + 1e-8))) * 100
            return {"mae": mae, "rmse": rmse, "mape": mape}
        except Exception as e:
            logger.error(f"LSTM evaluate failed: {e}")
            return {"mae": 0, "rmse": 0, "mape": 0}


# ── Ensemble — sirf LSTM wrapper ─────────────────────────────────────────────
class TimeSeriesEnsemble:
    """
    Ensemble — ARIMA hata diya, sirf LSTM use hota hai.
    Class naam same rakha taake app.py break na ho.
    """

    def __init__(self, arima_weight=0.0, lstm_weight=1.0):
        self.arima_weight = 0.0
        self.lstm_weight  = 1.0
        self.lstm = LSTMForecast()

    def fit(self, timeseries):
        try:
            logger.info("Ensemble (LSTM only): training...")
            lstm_mae = self.lstm.fit(timeseries)
            logger.info(f"Ensemble done. LSTM MAE: {lstm_mae:.2f}")
            return 0.0, lstm_mae
        except Exception as e:
            raise PakistanFoodException(e, sys)

    def forecast(self, timeseries, periods):
        try:
            return self.lstm.forecast(timeseries, periods)
        except Exception as e:
            raise PakistanFoodException(e, sys)

    def evaluate(self, test_data, timeseries):
        try:
            return self.lstm.evaluate(test_data, timeseries)
        except Exception as e:
            logger.error(f"Ensemble evaluate failed: {e}")
            return {"mae": 0, "rmse": 0, "mape": 0}