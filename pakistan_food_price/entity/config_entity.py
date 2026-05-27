from datetime import datetime
import os
from pakistan_food_price.constant import training_pipeline


class TrainingPipelineConfig:
    def __init__(self, timestamp=datetime.now()):
        # Timestamp — har run ka alag folder
        timestamp = timestamp.strftime("%m_%d_%Y_%H_%M_%S")

        self.pipeline_name = training_pipeline.PIPELINE_NAME
        # = "pakistan_food_price"

        self.artifact_name = training_pipeline.ARTIFACT_DIR
        # = "artifacts"

        self.artifact_dir = os.path.join(
            self.artifact_name,
            timestamp
        )
        # = "artifacts/01_15_2024_10_30_00"

        self.timestamp = timestamp


class DataIngestionConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):

        # Main folder
        # = "artifacts/timestamp/data_ingestion"
        self.data_ingestion_dir = os.path.join(
            training_pipeline_config.artifact_dir,
            training_pipeline.DATA_INGESTION_DIR_NAME
        )

        # Raw CSV kahan save hoga
        # = "artifacts/timestamp/data_ingestion/feature_store/food_price_data.csv"
        self.feature_store_file_path = os.path.join(
            self.data_ingestion_dir,
            training_pipeline.DATA_INGESTION_FEATURE_STORE_DIR,
            training_pipeline.FILE_NAME
        )

        # Train CSV kahan save hoga
        # = "artifacts/timestamp/data_ingestion/ingested/train.csv"
        self.training_file_path = os.path.join(
            self.data_ingestion_dir,
            training_pipeline.DATA_INGESTION_INGESTED_DIR,
            training_pipeline.TRAIN_FILE_NAME
        )

        # Test CSV kahan save hoga
        # = "artifacts/timestamp/data_ingestion/ingested/test.csv"
        self.testing_file_path = os.path.join(
            self.data_ingestion_dir,
            training_pipeline.DATA_INGESTION_INGESTED_DIR,
            training_pipeline.TEST_FILE_NAME
        )

        # 80% train 20% test
        self.train_test_split_ratio = (
            training_pipeline.DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO
        )

        # MongoDB info
        self.collection_name = training_pipeline.DATA_INGESTION_COLLECTION_NAME
        self.database_name   = training_pipeline.DATA_INGESTION_DATABASE_NAME


class DataValidationConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):

        # Main folder
        # = "artifacts/timestamp/data_validation"
        self.data_validation_dir = os.path.join(
            training_pipeline_config.artifact_dir,
            training_pipeline.DATA_VALIDATION_DIR_NAME
        )

        # Valid data kahan jayega
        # = "artifacts/timestamp/data_validation/valid/train.csv"
        self.valid_train_file_path = os.path.join(
            self.data_validation_dir,
            training_pipeline.DATA_VALIDATION_VALID_DIR,
            training_pipeline.TRAIN_FILE_NAME
        )

        # = "artifacts/timestamp/data_validation/valid/test.csv"
        self.valid_test_file_path = os.path.join(
            self.data_validation_dir,
            training_pipeline.DATA_VALIDATION_VALID_DIR,
            training_pipeline.TEST_FILE_NAME
        )

        # Invalid data kahan jayega
        # = "artifacts/timestamp/data_validation/invalid/train.csv"
        self.invalid_train_file_path = os.path.join(
            self.data_validation_dir,
            training_pipeline.DATA_VALIDATION_INVALID_DIR,
            training_pipeline.TRAIN_FILE_NAME
        )

        # = "artifacts/timestamp/data_validation/invalid/test.csv"
        self.invalid_test_file_path = os.path.join(
            self.data_validation_dir,
            training_pipeline.DATA_VALIDATION_INVALID_DIR,
            training_pipeline.TEST_FILE_NAME
        )

        # Drift report kahan jayegi
        # = "artifacts/timestamp/data_validation/drift_report/report.yaml"
        self.drift_report_file_path = os.path.join(
            self.data_validation_dir,
            training_pipeline.DATA_VALIDATION_DRIFT_REPORT_DIR,
            training_pipeline.DATA_VALIDATION_DRIFT_REPORT_FILE_NAME
        )

class DataTransformationConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        self.data_transformation_dir = os.path.join(
            training_pipeline_config.artifact_dir,
            training_pipeline.DATA_TRANSFORMATION_DIR_NAME
        )
        self.transformed_train_file_path = os.path.join(
            self.data_transformation_dir,
            training_pipeline.DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR,
            "train.npy"
        )
        self.transformed_test_file_path = os.path.join(
            self.data_transformation_dir,
            training_pipeline.DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR,
            "test.npy"
        )
        self.transformed_object_file_path = os.path.join(
            self.data_transformation_dir,
            training_pipeline.DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR,
            training_pipeline.PREPROCESSING_OBJECT_FILE_NAME
        )

class ModelTrainerConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        self.model_trainer_dir = os.path.join(
            training_pipeline_config.artifact_dir,
            training_pipeline.MODEL_TRAINER_DIR_NAME
        )
        self.trained_model_file_path = os.path.join(
            self.model_trainer_dir,
            training_pipeline.MODEL_TRAINER_TRAINED_MODEL_DIR,
            training_pipeline.MODEL_TRAINER_TRAINED_MODEL_NAME
        )
        self.expected_accuracy = training_pipeline.MODEL_TRAINER_EXPECTED_SCORE
        self.overfitting_underfitting_threshold = (
            training_pipeline.MODEL_TRAINER_OVER_FITTING_UNDER_FITTING_THRESHOLD
        )