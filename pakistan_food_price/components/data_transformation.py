"""
data_transformation.py  —  FIXED VERSION
==========================================
Kya fix kiya:
  1. food_basket_price  →  DROP  (target prices ka weighted sum = direct leakage)
  2. affordability_index → DROP  (income / food_basket → derived from targets)
  3. year               →  DROP  (monotonic trend = time leakage)
  4. date               →  DROP  (already string, no info after month/quarter extracted)

Baqi features theek hain:
  city, usd_pkr, brent_oil, temp_lahore, rainfall_lahore,
  inflation_rate, gdp_growth, month, quarter, is_ramadan, petrol_price
"""

import os
import sys
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import KNNImputer
from sklearn.preprocessing import RobustScaler, LabelEncoder

from pakistan_food_price.exception.exception import PakistanFoodException
from pakistan_food_price.logging.logger import logger
from pakistan_food_price.entity.config_entity import DataTransformationConfig
from pakistan_food_price.entity.artifact_entity import (
    DataValidationArtifact,
    DataTransformationArtifact,
)
from pakistan_food_price.utils.main_utils.utils import save_object, save_numpy_array_data
from pakistan_food_price.constant.training_pipeline import (
    TARGET_COLUMNS,
    DATA_TRANSFORMATION_IMPUTER_PARAMS,
)


# ─── Columns jinhein bilkul drop karna hai ────────────────────────────────────
DROP_COLUMNS = [
    "date",               # string, useless after month/quarter extraction
    "food_basket_price",  # = sum of target prices → LEAKAGE
    "affordability_index",# = income/food_basket → LEAKAGE
    "year",               # monotonic time trend → overfitting
]


class DataTransformation:
    def __init__(
        self,
        data_validation_artifact: DataValidationArtifact,
        data_transformation_config: DataTransformationConfig,
    ):
        try:
            self.data_validation_artifact    = data_validation_artifact
            self.data_transformation_config  = data_transformation_config
        except Exception as e:
            raise PakistanFoodException(e, sys)

    # ──────────────────────────────────────────────────────────────────────────
    @staticmethod
    def get_data_transformer() -> Pipeline:
        """
        Preprocessing pipeline:
          Step 1: KNNImputer  → missing values fill karo
          Step 2: RobustScaler → outliers ke against robust scaling
        """
        try:
            imputer = KNNImputer(**DATA_TRANSFORMATION_IMPUTER_PARAMS)
            scaler  = RobustScaler()

            pipeline = Pipeline(steps=[
                ("imputer", imputer),
                ("scaler",  scaler),
            ])

            logger.info("Preprocessing pipeline bana liya (KNNImputer + RobustScaler)")
            return pipeline
        except Exception as e:
            raise PakistanFoodException(e, sys)

    # ──────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _encode_city(df: pd.DataFrame) -> pd.DataFrame:
        """
        city column ko LabelEncoder se numeric banao.
        """
        if "city" in df.columns:
            le = LabelEncoder()
            df["city"] = le.fit_transform(df["city"].astype(str))
            logger.info(f"city encoded: {list(le.classes_)}")
        return df

    # ──────────────────────────────────────────────────────────────────────────
    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Drop leakage columns and encode categoricals.
        """
        # Drop columns that exist in the dataframe
        cols_to_drop = [c for c in DROP_COLUMNS if c in df.columns]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)
            logger.info(f"Dropped leakage/useless columns: {cols_to_drop}")

        # Encode city
        df = self._encode_city(df)

        return df

    # ──────────────────────────────────────────────────────────────────────────
    def initiate_data_transformation(self) -> DataTransformationArtifact:
        try:
            logger.info("Data Transformation shuru")

            # ── Load data ────────────────────────────────────────────
            train_df = pd.read_csv(self.data_validation_artifact.valid_train_file_path)
            test_df  = pd.read_csv(self.data_validation_artifact.valid_test_file_path)

            logger.info(f"Train shape before cleaning: {train_df.shape}")
            logger.info(f"Test  shape before cleaning: {test_df.shape}")

            # ── Clean (drop leakage + encode) ─────────────────────────
            train_df = self._clean(train_df)
            test_df  = self._clean(test_df)

            logger.info(f"Train shape after cleaning:  {train_df.shape}")
            logger.info(f"Test  shape after cleaning:  {test_df.shape}")

            # Verify targets still present
            missing_targets = [t for t in TARGET_COLUMNS if t not in train_df.columns]
            if missing_targets:
                raise ValueError(f"Target columns missing after cleaning: {missing_targets}")

            # ── Split features / targets ──────────────────────────────
            # Features = sab columns except targets
            feature_cols = [c for c in train_df.columns if c not in TARGET_COLUMNS]

            X_train = train_df[feature_cols].values
            X_test  = test_df[feature_cols].values
            y_train = train_df[TARGET_COLUMNS].values
            y_test  = test_df[TARGET_COLUMNS].values

            logger.info(f"Feature columns ({len(feature_cols)}): {feature_cols}")
            logger.info(f"Target columns  ({len(TARGET_COLUMNS)}): {TARGET_COLUMNS}")

            # ── Fit preprocessor on train, transform both ─────────────
            preprocessor = self.get_data_transformer()
            X_train_scaled = preprocessor.fit_transform(X_train)
            X_test_scaled  = preprocessor.transform(X_test)

            # ── Concatenate features + targets ────────────────────────
            train_arr = np.c_[X_train_scaled, y_train]
            test_arr  = np.c_[X_test_scaled,  y_test]

            logger.info(f"Final train array shape: {train_arr.shape}")
            logger.info(f"Final test  array shape: {test_arr.shape}")

            # ── Save ─────────────────────────────────────────────────
            save_numpy_array_data(
                self.data_transformation_config.transformed_train_file_path,
                train_arr,
            )
            save_numpy_array_data(
                self.data_transformation_config.transformed_test_file_path,
                test_arr,
            )
            save_object(
                self.data_transformation_config.transformed_object_file_path,
                preprocessor,
            )

            logger.info("Data Transformation complete ✅")

            return DataTransformationArtifact(
                transformed_object_file_path=self.data_transformation_config.transformed_object_file_path,
                transformed_train_file_path=self.data_transformation_config.transformed_train_file_path,
                transformed_test_file_path=self.data_transformation_config.transformed_test_file_path,
            )

        except Exception as e:
            raise PakistanFoodException(e, sys)