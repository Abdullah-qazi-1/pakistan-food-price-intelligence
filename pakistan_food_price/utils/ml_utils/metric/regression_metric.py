import sys
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from pakistan_food_price.logging.logger import logger
from pakistan_food_price.exception.exception import PakistanFoodException
from pakistan_food_price.entity.artifact_entity import RegressionMetricArtifact


def get_regression_score(y_true, y_pred) -> RegressionMetricArtifact:
    """
    Regression model ke 3 scores calculate karo:
    ─ R²   → Model kitna variation explain karta hai (1.0 = perfect)
    ─ MAE  → Average absolute error (rupees mein)
    ─ RMSE → Bade errors ko zyada penalty deta hai
    """
    try:
        logger.info("Regression metrics calculate ho rahi hain")

        r2   = r2_score(y_true, y_pred)
        mae  = mean_absolute_error(y_true, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

        logger.info(f"R²   = {r2:.4f}")
        logger.info(f"MAE  = {mae:.4f}")
        logger.info(f"RMSE = {rmse:.4f}")

        return RegressionMetricArtifact(
            r2_score=r2,
            mae=mae,
            rmse=rmse
        )

    except Exception as e:
        raise PakistanFoodException(e, sys)
