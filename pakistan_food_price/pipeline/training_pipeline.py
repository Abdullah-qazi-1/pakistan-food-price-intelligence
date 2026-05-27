import sys

from pakistan_food_price.logging.logger import logger
from pakistan_food_price.exception.exception import PakistanFoodException

from pakistan_food_price.components.data_ingestion     import DataIngestion
from pakistan_food_price.components.data_validation    import DataValidation
from pakistan_food_price.components.data_transformation import DataTransformation
from pakistan_food_price.components.model_trainer      import ModelTrainer

from pakistan_food_price.entity.config_entity import (
    TrainingPipelineConfig,
    DataIngestionConfig,
    DataValidationConfig,
    DataTransformationConfig,
    ModelTrainerConfig,
)
from pakistan_food_price.entity.artifact_entity import (
    DataIngestionArtifact,
    DataValidationArtifact,
    DataTransformationArtifact,
    ModelTrainerArtifact,
)


class TrainingPipeline:
    def __init__(self):
        self.training_pipeline_config = TrainingPipelineConfig()

    def start_data_ingestion(self) -> DataIngestionArtifact:
        try:
            logger.info("Data Ingestion shuru")
            config    = DataIngestionConfig(self.training_pipeline_config)
            ingestion = DataIngestion(config)
            artifact  = ingestion.initiate_data_ingestion()
            logger.info("Data Ingestion complete ✅")
            return artifact
        except Exception as e:
            raise PakistanFoodException(e, sys)

    def start_data_validation(self, data_ingestion_artifact: DataIngestionArtifact) -> DataValidationArtifact:
        try:
            logger.info("Data Validation shuru")
            config     = DataValidationConfig(self.training_pipeline_config)
            validation = DataValidation(data_ingestion_artifact, config)
            artifact   = validation.initiate_data_validation()
            logger.info("Data Validation complete ✅")
            return artifact
        except Exception as e:
            raise PakistanFoodException(e, sys)

    def start_data_transformation(self, data_validation_artifact: DataValidationArtifact) -> DataTransformationArtifact:
        try:
            logger.info("Data Transformation shuru")
            config         = DataTransformationConfig(self.training_pipeline_config)
            transformation = DataTransformation(data_validation_artifact, config)
            artifact       = transformation.initiate_data_transformation()
            logger.info("Data Transformation complete ✅")
            return artifact
        except Exception as e:
            raise PakistanFoodException(e, sys)

    def start_model_trainer(self, data_transformation_artifact: DataTransformationArtifact) -> ModelTrainerArtifact:
        try:
            logger.info("Model Trainer shuru")
            config   = ModelTrainerConfig(self.training_pipeline_config)
            trainer  = ModelTrainer(config, data_transformation_artifact)
            artifact = trainer.initiate_model_trainer()
            logger.info("Model Training complete ✅")
            return artifact
        except Exception as e:
            raise PakistanFoodException(e, sys)

    def run_pipeline(self) -> ModelTrainerArtifact:
        try:
            logger.info("=" * 50)
            logger.info("Training Pipeline START")
            logger.info("=" * 50)

            ingestion_artifact      = self.start_data_ingestion()
            validation_artifact     = self.start_data_validation(ingestion_artifact)
            transformation_artifact = self.start_data_transformation(validation_artifact)
            model_artifact          = self.start_model_trainer(transformation_artifact)

            logger.info("=" * 50)
            logger.info("Training Pipeline COMPLETE ✅")
            logger.info(f"Test R²  : {model_artifact.test_metric_artifact.r2_score:.4f}")
            logger.info(f"Test MAE : {model_artifact.test_metric_artifact.mae:.2f}")
            logger.info(f"Test RMSE: {model_artifact.test_metric_artifact.rmse:.2f}")
            logger.info("=" * 50)

            return model_artifact

        except Exception as e:
            raise PakistanFoodException(e, sys)