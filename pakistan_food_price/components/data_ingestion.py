import os
import sys
import numpy as np
import pandas as pd
import pymongo
from sklearn.model_selection import train_test_split
from dotenv import load_dotenv

from pakistan_food_price.logging.logger import logger
from pakistan_food_price.exception.exception import PakistanFoodException
from pakistan_food_price.entity.config_entity import DataIngestionConfig
from pakistan_food_price.entity.artifact_entity import DataIngestionArtifact

# .env se MongoDB URL lo
load_dotenv()
MONGO_DB_URL = os.getenv("MONGO_DB_URL")


class DataIngestion:
    def __init__(self, data_ingestion_config: DataIngestionConfig):
        """
        DataIngestion class initialize karo
        Input: DataIngestionConfig — saare paths aur settings
        """
        try:
            logger.info("DataIngestion class initialize ho rahi hai")
            self.data_ingestion_config = data_ingestion_config
            logger.info("DataIngestion class initialize ho gayi")
        except Exception as e:
            raise PakistanFoodException(e, sys)

    def export_collection_as_dataframe(self) -> pd.DataFrame:
        """
        STEP 1 — MongoDB se data padho
        PakistanFood database se food_prices collection
        DataFrame mein convert karo
        """
        try:
            logger.info("MongoDB se data padhna shuru")

            # MongoDB info lo config se
            database_name   = self.data_ingestion_config.database_name
            collection_name = self.data_ingestion_config.collection_name
            logger.info(f"Database: {database_name}")
            logger.info(f"Collection: {collection_name}")

            # MongoDB se connect karo
            self.mongo_client = pymongo.MongoClient(MONGO_DB_URL)
            logger.info("MongoDB se connect ho gaye")

            # Collection select karo
            collection = self.mongo_client[database_name][collection_name]

            # Saara data DataFrame mein lao
            df = pd.DataFrame(list(collection.find()))
            logger.info(f"MongoDB se data aa gaya — {df.shape[0]} rows, {df.shape[1]} columns")

            # MongoDB ka _id column hatao
            if "_id" in df.columns.to_list():
                df = df.drop(columns=["_id"])  # ✅ Sahi
                logger.info("_id column hata diya")

            # "na" strings ko NaN mein badlo
            df.replace({"na": np.nan}, inplace=True)
            logger.info("na values NaN mein badal di")

            return df

        except Exception as e:
            raise PakistanFoodException(e, sys)

    def export_data_into_feature_store(
        self, dataframe: pd.DataFrame
    ) -> pd.DataFrame:
        """
        STEP 2 — Raw data ko feature store mein save karo
        Yeh backup hai MongoDB ka
        Taaki baar baar MongoDB read na karna pade
        """
        try:
            logger.info("Feature store mein data save karna shuru")

            # Path lo config se
            feature_store_file_path = (
                self.data_ingestion_config.feature_store_file_path
            )

            # Folder banao
            dir_path = os.path.dirname(feature_store_file_path)
            os.makedirs(dir_path, exist_ok=True)
            logger.info(f"Feature store folder ban gaya: {dir_path}")

            # CSV save karo
            dataframe.to_csv(
                feature_store_file_path,
                index=False,
                header=True
            )
            logger.info(
                f"Feature store mein data save ho gaya: {feature_store_file_path}"
            )

            return dataframe

        except Exception as e:
            raise PakistanFoodException(e, sys)

    def split_data_as_train_test(
        self, dataframe: pd.DataFrame
    ):
        """
        STEP 3 — Data ko train aur test mein split karo
        80% train — 20% test
        Dono ko ingested folder mein save karo
        """
        try:
            logger.info("Train test split shuru ho raha hai")

            # 80/20 split karo
            train_set, test_set = train_test_split(
                dataframe,
                test_size=self.data_ingestion_config.train_test_split_ratio,
                random_state=42
            )
            logger.info(
                f"Split ho gaya — Train: {len(train_set)} rows, Test: {len(test_set)} rows"
            )

            # Ingested folder banao
            dir_path = os.path.dirname(
                self.data_ingestion_config.training_file_path
            )
            os.makedirs(dir_path, exist_ok=True)
            logger.info(f"Ingested folder ban gaya: {dir_path}")

            # Train CSV save karo
            train_set.to_csv(
                self.data_ingestion_config.training_file_path,
                index=False,
                header=True
            )
            logger.info(
                f"Train file save ho gayi: {self.data_ingestion_config.training_file_path}"
            )

            # Test CSV save karo
            test_set.to_csv(
                self.data_ingestion_config.testing_file_path,
                index=False,
                header=True
            )
            logger.info(
                f"Test file save ho gayi: {self.data_ingestion_config.testing_file_path}"
            )

        except Exception as e:
            raise PakistanFoodException(e, sys)

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        """
        MAIN FUNCTION — Teeno steps chalao:
        1. MongoDB se data padho
        2. Feature store mein save karo
        3. Train test split karo
        4. Receipt (artifact) banao aur wapas do
        """
        try:
            logger.info("=" * 50)
            logger.info("Data Ingestion shuru ho rahi hai")
            logger.info("=" * 50)

            # Step 1 — MongoDB se data padho
            logger.info("STEP 1: MongoDB se data padh raha hoon")
            dataframe = self.export_collection_as_dataframe()

            # Step 2 — Feature store mein save karo
            logger.info("STEP 2: Feature store mein save ho raha hai")
            dataframe = self.export_data_into_feature_store(dataframe)

            # Step 3 — Train test split karo
            logger.info("STEP 3: Train test split ho raha hai")
            self.split_data_as_train_test(dataframe)

            # Step 4 — Receipt banao
            logger.info("STEP 4: Artifact (receipt) ban rahi hai")
            data_ingestion_artifact = DataIngestionArtifact(
                trained_file_path=self.data_ingestion_config.training_file_path,
                test_file_path=self.data_ingestion_config.testing_file_path
            )

            logger.info("=" * 50)
            logger.info(f"Data Ingestion complete!")
            logger.info(f"Train file: {data_ingestion_artifact.trained_file_path}")
            logger.info(f"Test file:  {data_ingestion_artifact.test_file_path}")
            logger.info("=" * 50)

            return data_ingestion_artifact

        except Exception as e:
            raise PakistanFoodException(e, sys)