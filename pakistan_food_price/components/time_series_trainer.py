"""
Time-Series Trainer Component
Trains ARIMA and LSTM models for forecasting commodity prices
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from typing import Dict, Tuple
from datetime import datetime

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TF info/warning/error logs
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Suppress oneDNN warnings
import warnings
warnings.filterwarnings('ignore')

from pakistan_food_price.entity.config_entity import TrainingPipelineConfig
from pakistan_food_price.entity.artifact_entity import TimeSeriesTrainerArtifact, TimeSeriesForecastMetric
from pakistan_food_price.utils.main_utils.utils import save_object, load_numpy_array_data
from pakistan_food_price.utils.ml_utils.model.time_series_models import ARIMAForecast, LSTMForecast, TimeSeriesEnsemble
from pakistan_food_price.logging.logger import logger
from pakistan_food_price.exception.exception import PakistanFoodException


class TimeSeriesTrainer:
    """
    Time-Series Trainer Component
    
    This component:
    - Loads historical data
    - Prepares time-series for each city
    - Trains ARIMA model per city/product
    - Trains LSTM model per city/product
    - Creates ensemble models
    - Saves all models to artifacts
    """
    
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        try:
            logger.info("TimeSeriesTrainer initialization started")
            
            self.training_pipeline_config = training_pipeline_config
            self.artifact_dir = self.training_pipeline_config.artifact_dir
            self.time_series_model_dir = os.path.join(self.artifact_dir, "time_series_models")
            self.arima_dir = os.path.join(self.time_series_model_dir, "arima")
            self.lstm_dir = os.path.join(self.time_series_model_dir, "lstm")
            self.ensemble_dir = os.path.join(self.time_series_model_dir, "ensemble")
            
            # Create directories
            os.makedirs(self.arima_dir, exist_ok=True)
            os.makedirs(self.lstm_dir, exist_ok=True)
            os.makedirs(self.ensemble_dir, exist_ok=True)
            
            logger.info("TimeSeriesTrainer initialized successfully")
            
        except Exception as e:
            raise PakistanFoodException(e, sys)
    
    def _prepare_timeseries_data(self, csv_file_path: str) -> Dict[str, Dict[str, np.ndarray]]:
        """
        Load and organize time-series data from CSV
        Returns: {city: {product: [prices]}}
        """
        try:
            logger.info(f"Preparing time-series data from: {csv_file_path}")
            
            df = pd.read_csv(csv_file_path)
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
            
            timeseries_data = {}
            
            # Extract time-series for each city
            for city in df['city'].unique():
                city_data = df[df['city'] == city].sort_values('date')
                timeseries_data[city] = {}
                
                # Extract time-series for each product
                for product in ['ghee_price', 'lentils_price', 'cooking_oil_price', 'rice_price', 'wheat_price']:
                    if product in city_data.columns:
                        prices = city_data[product].values
                        if len(prices) > 12:  # Need at least 12 months
                            timeseries_data[city][product] = prices
                            logger.info(f"  {city:12} - {product:18} : {len(prices):3} data points")
            
            logger.info(f"Time-series data ready: {len(timeseries_data)} cities")
            return timeseries_data
            
        except Exception as e:
            raise PakistanFoodException(e, sys)
    
    def train_arima_models(self, timeseries_data: Dict) -> Dict:
        """
        Train ARIMA models for all cities and products
        """
        try:
            logger.info("\nStep 1: ARIMA Models Training starting...")
            print("📊 Training ARIMA models...")
            
            arima_metrics = {}
            arima_models = {}
            
            for city, products in timeseries_data.items():
                arima_metrics[city] = {}
                arima_models[city] = {}
                
                for product, prices in products.items():
                    try:
                        # Train ARIMA
                        arima = ARIMAForecast(order=(1, 1, 1), seasonal_order=(1, 1, 1, 12))
                        train_mae = arima.fit(prices)
                        
                        # Split data for testing
                        split_idx = int(len(prices) * 0.8)
                        test_prices = prices[split_idx:]
                        
                        # Evaluate
                        metrics = arima.evaluate(test_prices)
                        arima_metrics[city][product] = TimeSeriesForecastMetric(
                            mae=metrics['mae'],
                            rmse=metrics['rmse'],
                            mape=metrics['mape']
                        )
                        
                        # Save model
                        model_path = os.path.join(self.arima_dir, f"{city}_{product}_arima.pkl")
                        save_object(model_path, arima)
                        arima_models[city][product] = model_path
                        
                        print(f"   ✅ {city:12} - {product:18} | MAE: {metrics['mae']:8.2f} RMSE: {metrics['rmse']:8.2f}")
                        
                    except Exception as e:
                        logger.warning(f"ARIMA training failed for {city} {product}: {e}")
                        print(f"   ❌ {city:12} - {product:18} | {str(e)[:40]}")
            
            return arima_metrics
            
        except Exception as e:
            raise PakistanFoodException(e, sys)
    
    def train_lstm_models(self, timeseries_data: Dict) -> Dict:
        """
        Train LSTM models for all cities and products
        """
        try:
            logger.info("\nStep 2: LSTM Models Training starting...")
            print("\n📊 Training LSTM models...")
            
            lstm_metrics = {}
            lstm_models = {}
            
            for city, products in timeseries_data.items():
                lstm_metrics[city] = {}
                lstm_models[city] = {}
                
                for product, prices in products.items():
                    try:
                        # Train LSTM
                        lstm = LSTMForecast(lookback_window=12, epochs=30, batch_size=8)
                        train_mae = lstm.fit(prices)
                        
                        # Split data for testing
                        split_idx = int(len(prices) * 0.8)
                        test_prices = prices[split_idx:]
                        
                        # Evaluate
                        metrics = lstm.evaluate(test_prices, prices[:split_idx])
                        lstm_metrics[city][product] = TimeSeriesForecastMetric(
                            mae=metrics['mae'],
                            rmse=metrics['rmse'],
                            mape=metrics['mape']
                        )
                        
                        # Save model
                        model_path = os.path.join(self.lstm_dir, f"{city}_{product}_lstm.pkl")
                        save_object(model_path, lstm)
                        lstm_models[city][product] = model_path
                        
                        print(f"   ✅ {city:12} - {product:18} | MAE: {metrics['mae']:8.2f} RMSE: {metrics['rmse']:8.2f}")
                        
                    except Exception as e:
                        logger.warning(f"LSTM training failed for {city} {product}: {e}")
                        print(f"   ❌ {city:12} - {product:18} | {str(e)[:40]}")
            
            return lstm_metrics
            
        except Exception as e:
            raise PakistanFoodException(e, sys)
    
    def train_ensemble_models(self, timeseries_data: Dict) -> Dict:
        """
        Train Ensemble models (ARIMA + LSTM)
        """
        try:
            logger.info("\nStep 3: Ensemble Models Training starting...")
            print("\n📊 Training Ensemble models...")
            
            ensemble_metrics = {}
            ensemble_models = {}
            
            for city, products in timeseries_data.items():
                ensemble_metrics[city] = {}
                ensemble_models[city] = {}
                
                for product, prices in products.items():
                    try:
                        # Train Ensemble
                        ensemble = TimeSeriesEnsemble(arima_weight=0.4, lstm_weight=0.6)
                        ensemble.fit(prices)
                        
                        # Split data for testing
                        split_idx = int(len(prices) * 0.8)
                        test_prices = prices[split_idx:]
                        
                        # Forecast test period
                        forecast, lower, upper = ensemble.forecast(prices[:split_idx], len(test_prices))
                        
                        # Calculate metrics
                        from sklearn.metrics import mean_absolute_error, mean_squared_error
                        mae = mean_absolute_error(test_prices, forecast)
                        rmse = np.sqrt(mean_squared_error(test_prices, forecast))
                        mape = np.mean(np.abs((test_prices - forecast) / (test_prices + 1e-8))) * 100
                        
                        ensemble_metrics[city][product] = TimeSeriesForecastMetric(
                            mae=mae,
                            rmse=rmse,
                            mape=mape
                        )
                        
                        # Save model
                        model_path = os.path.join(self.ensemble_dir, f"{city}_{product}_ensemble.pkl")
                        save_object(model_path, ensemble)
                        ensemble_models[city][product] = model_path
                        
                        print(f"   ✅ {city:12} - {product:18} | MAE: {mae:8.2f} RMSE: {rmse:8.2f}")
                        
                    except Exception as e:
                        logger.warning(f"Ensemble training failed for {city} {product}: {e}")
                        print(f"   ❌ {city:12} - {product:18} | {str(e)[:40]}")
            
            return ensemble_metrics
            
        except Exception as e:
            raise PakistanFoodException(e, sys)
    
    def initiate_time_series_trainer(self, csv_file_path: str) -> TimeSeriesTrainerArtifact:
        """
        Complete time-series training pipeline
        """
        try:
            logger.info("=" * 60)
            logger.info("Time-Series Trainer: Training pipeline starting")
            logger.info("=" * 60)
            
            # Step 1: Prepare data
            timeseries_data = self._prepare_timeseries_data(csv_file_path)
            
            # Step 2: Train ARIMA
            arima_metrics = self.train_arima_models(timeseries_data)
            
            # Step 3: Train LSTM
            lstm_metrics = self.train_lstm_models(timeseries_data)
            
            # Step 4: Train Ensemble
            ensemble_metrics = self.train_ensemble_models(timeseries_data)
            
            # Create artifact
            artifact = TimeSeriesTrainerArtifact(
                arima_models_dir=self.arima_dir,
                lstm_models_dir=self.lstm_dir,
                arima_metrics=arima_metrics,
                lstm_metrics=lstm_metrics,
                training_summary={
                    "total_cities": len(timeseries_data),
                    "total_products": sum(len(p) for p in timeseries_data.values()),
                    "ensemble_dir": self.ensemble_dir,
                    "trained_at": datetime.now().isoformat()
                }
            )
            
            logger.info("\n" + "=" * 60)
            logger.info("✅ Time-Series Training Complete!")
            logger.info(f"   ARIMA Models: {self.arima_dir}")
            logger.info(f"   LSTM Models:  {self.lstm_dir}")
            logger.info(f"   Ensemble Models: {self.ensemble_dir}")
            logger.info("=" * 60 + "\n")
            
            print(f"\n{'='*50}")
            print("✅ Time-Series Models Trained!")
            print(f"{'='*50}")
            print(f"   ARIMA dir:    {self.arima_dir}")
            print(f"   LSTM dir:     {self.lstm_dir}")
            print(f"   Ensemble dir: {self.ensemble_dir}")
            print(f"{'='*50}\n")
            
            return artifact
            
        except Exception as e:
            raise PakistanFoodException(e, sys)
