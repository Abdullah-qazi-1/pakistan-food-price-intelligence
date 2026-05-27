import sys

from pakistan_food_price.logging.logger import logger
from pakistan_food_price.exception.exception import PakistanFoodException

from pakistan_food_price.components.data_ingestion      import DataIngestion
from pakistan_food_price.components.data_validation     import DataValidation
from pakistan_food_price.components.data_transformation import DataTransformation
from pakistan_food_price.components.model_trainer       import ModelTrainer
from pakistan_food_price.components.time_series_trainer import TimeSeriesTrainer

from pakistan_food_price.entity.config_entity import (
    TrainingPipelineConfig,
    DataIngestionConfig,
    DataValidationConfig,
    DataTransformationConfig,
    ModelTrainerConfig,
)


if __name__ == "__main__":
    try:
        logger.info("=" * 60)
        logger.info("Pakistan Food Price — Training Pipeline starting")
        logger.info("=" * 60)

        # ── Common config ──────────────────────────────────────────────
        training_pipeline_config = TrainingPipelineConfig()

        # ── 1. Data Ingestion ──────────────────────────────────────────
        print("\n[Step 1] Data Ingestion...")
        data_ingestion_config   = DataIngestionConfig(training_pipeline_config)
        data_ingestion          = DataIngestion(data_ingestion_config)
        data_ingestion_artifact = data_ingestion.initiate_data_ingestion()
        print(f"   [OK] Train: {data_ingestion_artifact.trained_file_path}")
        print(f"   [OK] Test : {data_ingestion_artifact.test_file_path}")

        # ── 2. Data Validation ─────────────────────────────────────────
        print("\n[Step 2] Data Validation...")
        data_validation_config   = DataValidationConfig(training_pipeline_config)
        data_validation          = DataValidation(data_ingestion_artifact, data_validation_config)
        data_validation_artifact = data_validation.initiate_data_validation()
        print(f"   [OK] Validation Status: {data_validation_artifact.validation_status}")
        print(f"   [OK] Drift Report: {data_validation_artifact.drift_report_file_path}")

        # ── 3. Data Transformation ─────────────────────────────────────
        print("\n[Step 3] Data Transformation...")
        data_transformation_config   = DataTransformationConfig(training_pipeline_config)
        data_transformation          = DataTransformation(data_validation_artifact, data_transformation_config)
        data_transformation_artifact = data_transformation.initiate_data_transformation()
        print(f"   [OK] Train Array : {data_transformation_artifact.transformed_train_file_path}")
        print(f"   [OK] Test Array  : {data_transformation_artifact.transformed_test_file_path}")
        print(f"   [OK] Preprocessor: {data_transformation_artifact.transformed_object_file_path}")

        # ── 4. Model Trainer ───────────────────────────────────────────
        print("\n[Step 4] Model Trainer...")
        model_trainer_config   = ModelTrainerConfig(training_pipeline_config)
        model_trainer          = ModelTrainer(model_trainer_config, data_transformation_artifact)
        model_trainer_artifact = model_trainer.initiate_model_trainer()

        print(f"\n{'='*50}")
        print("Training Complete!")
        print(f"{'='*50}")
        print(f"   Best Model saved : {model_trainer_artifact.trained_model_file_path}")
        print(f"   Final Model      : final_model/model.pkl")
        print(f"\n   Train Metrics:")
        print(f"      R2   = {model_trainer_artifact.train_metric_artifact.r2_score:.4f}")
        print(f"      MAE  = {model_trainer_artifact.train_metric_artifact.mae:.2f}")
        print(f"      RMSE = {model_trainer_artifact.train_metric_artifact.rmse:.2f}")
        print(f"\n   Test Metrics:")
        print(f"      R2   = {model_trainer_artifact.test_metric_artifact.r2_score:.4f}")
        print(f"      MAE  = {model_trainer_artifact.test_metric_artifact.mae:.2f}")
        print(f"      RMSE = {model_trainer_artifact.test_metric_artifact.rmse:.2f}")
        print(f"{'='*50}\n")

        # ── 5. Time-Series Training (Decommissioned) ───────────────────
        # print("\n⏰ Step 5: Time-Series Models Training (ARIMA + LSTM)...")
        # time_series_trainer = TimeSeriesTrainer(training_pipeline_config)
        # time_series_artifact = time_series_trainer.initiate_time_series_trainer(
        #     data_ingestion_artifact.trained_file_path
        # )
        # print(f"   ✅ ARIMA Models : {time_series_artifact.arima_models_dir}")
        # print(f"   ✅ LSTM Models  : {time_series_artifact.lstm_models_dir}")
        # print(f"   ✅ Ensemble Dir : {time_series_artifact.training_summary['ensemble_dir']}")
        pass

    except Exception as e:
        raise PakistanFoodException(e, sys)
