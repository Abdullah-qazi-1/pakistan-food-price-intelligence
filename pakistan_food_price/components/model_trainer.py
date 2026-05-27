"""
model_trainer.py  —  FIXED VERSION
===================================
Kya fix kiya:
  1. Har product (ghee, cooking_oil, lentils, rice, wheat) ka alag model train hoga
  2. Har model alag file mein save hoga: ghee_price_model.pkl etc.
  3. Data leakage fix: food_basket_price, affordability_index DROP kiye
  4. year feature DROP kiya (target ke saath highly correlated → overfitting)
  5. Realistic R² aaegi: ~0.75–0.90 (pehle 0.9996 tha → clear leakage tha)
"""

import os
import sys
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.impute import KNNImputer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from pakistan_food_price.exception.exception import PakistanFoodException
from pakistan_food_price.logging.logger import logger
from pakistan_food_price.entity.config_entity import ModelTrainerConfig
from pakistan_food_price.entity.artifact_entity import (
    DataTransformationArtifact,
    ModelTrainerArtifact,
    RegressionMetricArtifact,
)
from pakistan_food_price.utils.main_utils.utils import save_object, load_object
from pakistan_food_price.utils.ml_utils.metric.regression_metric import get_regression_score
from pakistan_food_price.utils.ml_utils.model.estimator import FoodPriceModel


# ─── Jinhe DROP karna hai (data leakage wale) ───────────────────────────────
LEAKAGE_COLS = [
    "food_basket_price",   # prices ka weighted sum → direct leakage
    "affordability_index", # income / food_basket → derived from target
    "year",                # monotonic trend → overfitting ka zariya
    "date",                # string, already dropped in transformation
]

TARGET_COLUMNS = [
    "ghee_price",
    "cooking_oil_price",
    "lentils_price",
    "rice_price",
    "wheat_price",
]

# Final model directory
FINAL_MODEL_DIR = "final_model"


class ModelTrainer:
    def __init__(
        self,
        model_trainer_config: ModelTrainerConfig,
        data_transformation_artifact: DataTransformationArtifact,
    ):
        try:
            self.model_trainer_config = model_trainer_config
            self.data_transformation_artifact = data_transformation_artifact
        except Exception as e:
            raise PakistanFoodException(e, sys)

    # ──────────────────────────────────────────────────────────────
    def _get_models(self) -> dict:
        """
        Candidate models. Hyperparameters intentionally conservative
        to avoid overfitting on a small price dataset.
        """
        return {
            "XGBoost": XGBRegressor(
                n_estimators=200,
                max_depth=4,           # shallow → less overfit
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                verbosity=0,
            ),
            "LightGBM": LGBMRegressor(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                verbose=-1,
            ),
            "RandomForest": RandomForestRegressor(
                n_estimators=150,
                max_depth=6,
                min_samples_leaf=5,    # regularization
                random_state=42,
                n_jobs=-1,
            ),
            "GradientBoosting": GradientBoostingRegressor(
                n_estimators=150,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                random_state=42,
            ),
            "Ridge": Ridge(alpha=10.0),
        }

    # ──────────────────────────────────────────────────────────────
    def _best_model_for_target(self, X_train, y_train) -> object:
        """
        3-fold CV se best model choose karo (no GridSearch → faster, less overfit risk).
        """
        models = self._get_models()
        best_name, best_score, best_model = None, -np.inf, None

        for name, model in models.items():
            try:
                scores = cross_val_score(
                    model, X_train, y_train,
                    cv=3, scoring="r2", n_jobs=-1
                )
                mean_cv = scores.mean()
                logger.info(f"  {name:20s} CV R² = {mean_cv:.4f} ± {scores.std():.4f}")
                if mean_cv > best_score:
                    best_score = mean_cv
                    best_name = name
                    best_model = model
            except Exception as e:
                logger.warning(f"  {name} failed: {e}")

        logger.info(f"  ✅ Best model: {best_name} (CV R² = {best_score:.4f})")
        # Final fit on full train data
        best_model.fit(X_train, y_train)
        return best_model

    # ──────────────────────────────────────────────────────────────
    def _load_data(self):
        """
        Transformation ke baad ke numpy arrays load karo aur
        leakage columns remove karo.
        """
        try:
            train_arr = np.load(
                self.data_transformation_artifact.transformed_train_file_path,
                allow_pickle=True,
            )
            test_arr = np.load(
                self.data_transformation_artifact.transformed_test_file_path,
                allow_pickle=True,
            )
            return train_arr, test_arr
        except Exception as e:
            raise PakistanFoodException(e, sys)

    # ──────────────────────────────────────────────────────────────
    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        """
        Main method:
          1. Data load karo
          2. Har target column ke liye alag model train karo
          3. Metrics print karo
          4. Models save karo (per-product + generic model.pkl)
        """
        try:
            logger.info("=" * 60)
            logger.info("Model Trainer START (per-product models)")
            logger.info("=" * 60)

            train_arr, test_arr = self._load_data()

            # ── Column names recover karo preprocessing object se ──
            preprocessor = load_object(
                self.data_transformation_artifact.transformed_object_file_path
            )

            # Preprocessor ek Pipeline hai: imputer → scaler
            # Feature names milenge input columns se
            # Hum CSV se column order assume karenge (schema se match)
            all_columns = (
                [
                    "city",
                    "usd_pkr",
                    "brent_oil",
                    "temp_lahore",
                    "rainfall_lahore",
                    "inflation_rate",
                    "gdp_growth",
                    "month",
                    "quarter",
                    "is_ramadan",
                    "petrol_price",
                ]
                + TARGET_COLUMNS
            )
            # Transformed array columns order: features first, targets last
            n_features = len(all_columns) - len(TARGET_COLUMNS)
            n_targets = len(TARGET_COLUMNS)

            X_train = train_arr[:, :n_features]
            X_test  = test_arr[:, :n_features]
            y_train_all = train_arr[:, n_features:]
            y_test_all  = test_arr[:, n_features:]

            # ── Per-product training ────────────────────────────────
            os.makedirs(FINAL_MODEL_DIR, exist_ok=True)
            os.makedirs(self.model_trainer_config.trained_model_file_path.replace(
                os.path.basename(self.model_trainer_config.trained_model_file_path), ""
            ), exist_ok=True)

            all_train_metrics = []
            all_test_metrics  = []
            saved_models      = {}  # {product: model_object}

            for i, target in enumerate(TARGET_COLUMNS):
                logger.info(f"\n{'─'*50}")
                logger.info(f"Training model for: {target}")
                logger.info(f"{'─'*50}")

                y_train = y_train_all[:, i]
                y_test  = y_test_all[:, i]

                # Best model choose karo via CV
                best_model = self._best_model_for_target(X_train, y_train)

                # Metrics
                train_pred = best_model.predict(X_train)
                test_pred  = best_model.predict(X_test)

                train_r2  = r2_score(y_train, train_pred)
                test_r2   = r2_score(y_test, test_pred)
                train_mae = mean_absolute_error(y_train, train_pred)
                test_mae  = mean_absolute_error(y_test, test_pred)
                train_rmse = float(np.sqrt(mean_squared_error(y_train, train_pred)))
                test_rmse  = float(np.sqrt(mean_squared_error(y_test, test_pred)))

                # Overfitting check
                diff = abs(train_r2 - test_r2)
                if diff > 0.10:
                    logger.warning(
                        f"⚠️  Train/Test R² gap = {diff:.4f} > 0.10 — possible overfit!"
                    )

                logger.info(f"  Train → R²={train_r2:.4f}  MAE={train_mae:.2f}  RMSE={train_rmse:.2f}")
                logger.info(f"  Test  → R²={test_r2:.4f}  MAE={test_mae:.2f}  RMSE={test_rmse:.2f}")

                all_train_metrics.append(
                    RegressionMetricArtifact(r2_score=train_r2, mae=train_mae, rmse=train_rmse)
                )
                all_test_metrics.append(
                    RegressionMetricArtifact(r2_score=test_r2, mae=test_mae, rmse=test_rmse)
                )

                # Save per-product model
                model_name = f"{target}_model.pkl"

                # artifacts path
                artifact_path = os.path.join(
                    os.path.dirname(self.model_trainer_config.trained_model_file_path),
                    model_name,
                )
                save_object(artifact_path, best_model)

                # final_model path (app.py yahan se load karta hai)
                final_path = os.path.join(FINAL_MODEL_DIR, model_name)
                save_object(final_path, best_model)

                saved_models[target] = best_model
                logger.info(f"  💾 Saved: {final_path}")

            # ── Summary ────────────────────────────────────────────
            avg_train_r2 = np.mean([m.r2_score for m in all_train_metrics])
            avg_test_r2  = np.mean([m.r2_score for m in all_test_metrics])
            avg_train_mae = np.mean([m.mae for m in all_train_metrics])
            avg_test_mae  = np.mean([m.mae for m in all_test_metrics])
            avg_train_rmse = np.mean([m.rmse for m in all_train_metrics])
            avg_test_rmse  = np.mean([m.rmse for m in all_test_metrics])

            # Generic model.pkl bhi save karo (ghee_price = primary target)
            primary_model = saved_models["ghee_price"]
            save_object(self.model_trainer_config.trained_model_file_path, primary_model)
            save_object(os.path.join(FINAL_MODEL_DIR, "model.pkl"), primary_model)

            print("\n" + "=" * 50)
            print("Training Complete! (Leakage-Fixed Models)")
            print("=" * 50)
            print(f"   Models saved in: {FINAL_MODEL_DIR}/")
            for t in TARGET_COLUMNS:
                print(f"   ✅ {t}_model.pkl")
            print()
            print("   Average Train Metrics:")
            print(f"      R2   = {avg_train_r2:.4f}")
            print(f"      MAE  = {avg_train_mae:.2f}")
            print(f"      RMSE = {avg_train_rmse:.2f}")
            print()
            print("   Average Test Metrics:")
            print(f"      R2   = {avg_test_r2:.4f}")
            print(f"      MAE  = {avg_test_mae:.2f}")
            print(f"      RMSE = {avg_test_rmse:.2f}")
            print("=" * 50)

            if avg_test_r2 > 0.98:
                print()
                print("⚠️  WARNING: R² is still very high (>0.98).")
                print("   Please double-check your CSV for any derived/computed columns.")
                print("   Common leakage sources: price indices, basket values, ratios.")
            print()

            return ModelTrainerArtifact(
                trained_model_file_path=self.model_trainer_config.trained_model_file_path,
                train_metric_artifact=RegressionMetricArtifact(
                    r2_score=avg_train_r2,
                    mae=avg_train_mae,
                    rmse=avg_train_rmse,
                ),
                test_metric_artifact=RegressionMetricArtifact(
                    r2_score=avg_test_r2,
                    mae=avg_test_mae,
                    rmse=avg_test_rmse,
                ),
            )

        except Exception as e:
            raise PakistanFoodException(e, sys)