import os
import numpy as np
import pandas as pd

# ─── Common ───────────────────────────────────────
TARGET_COLUMN = "ghee_price"

TARGET_COLUMNS = [
    "ghee_price",
    "cooking_oil_price",
    "lentils_price",
    "rice_price",
    "wheat_price",
]

FEATURE_COLUMNS = [
    "city",
    "usd_pkr",
    "brent_oil",
    "temp_lahore",
    "rainfall_lahore",
    "inflation_rate",
    "gdp_growth",
    "month",
    "year",
    "quarter",
    "is_ramadan",
    "petrol_price"
]

PIPELINE_NAME    = "pakistan_food_price"
ARTIFACT_DIR     = "artifacts"
FILE_NAME        = "food_price_data.csv"
TRAIN_FILE_NAME  = "train.csv"
TEST_FILE_NAME   = "test.csv"

# ─── MongoDB ──────────────────────────────────────
DATA_INGESTION_DATABASE_NAME   = "PakistanFood"
DATA_INGESTION_COLLECTION_NAME = "food_prices"

# ─── Data Ingestion ───────────────────────────────
DATA_INGESTION_DIR_NAME               = "data_ingestion"
DATA_INGESTION_FEATURE_STORE_DIR      = "feature_store"
DATA_INGESTION_INGESTED_DIR           = "ingested"
DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO = 0.2

# ─── Data Validation ──────────────────────────────
DATA_VALIDATION_DIR_NAME               = "data_validation"
DATA_VALIDATION_VALID_DIR              = "valid"
DATA_VALIDATION_INVALID_DIR            = "invalid"
DATA_VALIDATION_DRIFT_REPORT_DIR       = "drift_report"
DATA_VALIDATION_DRIFT_REPORT_FILE_NAME = "report.yaml"
SCHEMA_FILE_PATH = os.path.join("data_schema", "schema.yaml")

# ─── Data Transformation ──────────────────────────
DATA_TRANSFORMATION_DIR_NAME               = "data_transformation"
DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR   = "transformed"
DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR = "transformed_object"
PREPROCESSING_OBJECT_FILE_NAME             = "preprocessing.pkl"
DATA_TRANSFORMATION_IMPUTER_PARAMS = {
    "missing_values": np.nan,
    "n_neighbors": 3,
    "weights": "uniform"
}

# ─── Model Trainer ────────────────────────────────
# ─── Model Trainer ────────────────────────────────
MODEL_TRAINER_DIR_NAME                             = "model_trainer"
MODEL_TRAINER_TRAINED_MODEL_DIR                    = "trained_model"
MODEL_TRAINER_TRAINED_MODEL_NAME                   = "model.pkl"
MODEL_TRAINER_EXPECTED_SCORE                       = 0.6
MODEL_TRAINER_OVER_FITTING_UNDER_FITTING_THRESHOLD = 0.05

# Saved Model
SAVED_MODEL_DIR = "saved_models"
MODEL_FILE_NAME = "model.pkl"