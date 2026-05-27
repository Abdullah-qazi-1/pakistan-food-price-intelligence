import os
import sys
import pandas as pd
import yaml
from scipy.stats import ks_2samp

from pakistan_food_price.logging.logger import logger
from pakistan_food_price.exception.exception import PakistanFoodException
from pakistan_food_price.entity.config_entity import DataValidationConfig
from pakistan_food_price.entity.artifact_entity import (
    DataIngestionArtifact,
    DataValidationArtifact
)
from pakistan_food_price.constant.training_pipeline import SCHEMA_FILE_PATH


class DataValidation:
    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_validation_config: DataValidationConfig
    ):
        try:
            logger.info("DataValidation initialize ho rahi hai")
            self.data_ingestion_artifact = data_ingestion_artifact
            self.data_validation_config  = data_validation_config

            with open(SCHEMA_FILE_PATH, "r", encoding="utf-8") as f:
                self.schema = yaml.safe_load(f)

            logger.info("DataValidation initialize ho gayi")
        except Exception as e:
            raise PakistanFoodException(e, sys)

    def validate_columns(self, df: pd.DataFrame, df_name: str) -> bool:
        try:
            required_columns = list(self.schema["columns"].keys())
            missing = [col for col in required_columns if col not in df.columns]

            if missing:
                logger.error(f"{df_name} mein columns missing hain: {missing}")
                return False

            logger.info(f"{df_name} — sare columns present hain")
            return True
        except Exception as e:
            raise PakistanFoodException(e, sys)

    def detect_data_drift(
        self,
        base_df: pd.DataFrame,
        current_df: pd.DataFrame
    ) -> dict:
        try:
            logger.info("Drift check ho raha hai")
            numerical_cols = self.schema.get("numerical_columns", [])
            report = {}

            for col in numerical_cols:
                if col in base_df.columns and col in current_df.columns:
                    stat, p_value = ks_2samp(
                        base_df[col].dropna(),
                        current_df[col].dropna()
                    )
                    drift_found = bool(p_value < 0.05)
                    report[col] = {
                        "p_value": round(float(p_value), 4),
                        "drift_status": drift_found
                    }
                    status = "DRIFT MILI" if drift_found else "OK"
                    logger.info(f"{col}: p={p_value:.4f} — {status}")

            return report
        except Exception as e:
            raise PakistanFoodException(e, sys)

    def initiate_data_validation(self) -> DataValidationArtifact:
        try:
            logger.info("=" * 50)
            logger.info("Data Validation shuru ho rahi hai")
            logger.info("=" * 50)

            # STEP 1 — Train Test padho
            logger.info("STEP 1: Train aur Test CSV padh raha hoon")
            train_df = pd.read_csv(
                self.data_ingestion_artifact.trained_file_path
            )
            test_df = pd.read_csv(
                self.data_ingestion_artifact.test_file_path
            )
            logger.info(f"Train: {train_df.shape} | Test: {test_df.shape}")

            # STEP 2 — Columns validate karo
            logger.info("STEP 2: Columns validate ho rahe hain")
            train_valid     = self.validate_columns(train_df, "Train")
            test_valid      = self.validate_columns(test_df,  "Test")
            validation_status = train_valid and test_valid

            # STEP 3 — Valid CSV save karo
            logger.info("STEP 3: Valid CSV save ho rahi hai")
            os.makedirs(
                os.path.dirname(
                    self.data_validation_config.valid_train_file_path
                ),
                exist_ok=True
            )
            train_df.to_csv(
                self.data_validation_config.valid_train_file_path,
                index=False
            )
            test_df.to_csv(
                self.data_validation_config.valid_test_file_path,
                index=False
            )
            logger.info("Valid train aur test CSV save ho gayi")

            # STEP 4 — Drift report banao
            logger.info("STEP 4: Drift report ban rahi hai")
            drift_report = self.detect_data_drift(train_df, test_df)
            os.makedirs(
                os.path.dirname(
                    self.data_validation_config.drift_report_file_path
                ),
                exist_ok=True
            )
            with open(
                self.data_validation_config.drift_report_file_path, "w"
            ) as f:
                yaml.dump(drift_report, f, default_flow_style=False)
            logger.info("Drift report save ho gayi")

            # STEP 5 — Artifact banao
            artifact = DataValidationArtifact(
                validation_status      = validation_status,
                valid_train_file_path  = self.data_validation_config.valid_train_file_path,
                valid_test_file_path   = self.data_validation_config.valid_test_file_path,
                invalid_train_file_path= self.data_validation_config.invalid_train_file_path,
                invalid_test_file_path = self.data_validation_config.invalid_test_file_path,
                drift_report_file_path = self.data_validation_config.drift_report_file_path
            )

            logger.info(f"Data Validation complete! Status: {validation_status}")
            return artifact

        except Exception as e:
            raise PakistanFoodException(e, sys)