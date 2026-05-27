from dataclasses import dataclass


# ─── Data Ingestion Ki Receipt ────────────────────
@dataclass
class DataIngestionArtifact:
    # Train CSV kahan save hua
    trained_file_path: str
    # Test CSV kahan save hua
    test_file_path: str


# ─── Data Validation Ki Receipt ──────────────────
@dataclass
class DataValidationArtifact:
    # Sab theek tha? True ya False
    validation_status: bool
    # Valid train CSV kahan hai
    valid_train_file_path: str
    # Valid test CSV kahan hai
    valid_test_file_path: str
    # Invalid train CSV kahan hai
    invalid_train_file_path: str
    # Invalid test CSV kahan hai
    invalid_test_file_path: str
    # Drift report kahan hai
    drift_report_file_path: str


# ─── Data Transformation Ki Receipt ──────────────
@dataclass
class DataTransformationArtifact:
    # Preprocessing object (scaler etc) kahan hai
    transformed_object_file_path: str
    # Transformed train data kahan hai
    transformed_train_file_path: str
    # Transformed test data kahan hai
    transformed_test_file_path: str


# ─── Model Metrics Ki Receipt ────────────────────
@dataclass
class ClassificationMetricArtifact:
    f1_score: float
    precision_score: float
    recall_score: float


# ─── Model Trainer Ki Receipt ────────────────────


@dataclass
class RegressionMetricArtifact:
    r2_score: float
    mae: float
    rmse: float


@dataclass
class ModelTrainerArtifact:
    trained_model_file_path: str
    train_metric_artifact: RegressionMetricArtifact
    test_metric_artifact: RegressionMetricArtifact


# ─── Time-Series Models Ki Receipt ───────────────
@dataclass
class TimeSeriesForecastMetric:
    mae: float
    rmse: float
    mape: float


@dataclass
class TimeSeriesTrainerArtifact:
    arima_models_dir: str
    lstm_models_dir: str
    arima_metrics: dict  # {city: {product: TimeSeriesForecastMetric}}
    lstm_metrics: dict   # {city: {product: TimeSeriesForecastMetric}}
    training_summary: dict