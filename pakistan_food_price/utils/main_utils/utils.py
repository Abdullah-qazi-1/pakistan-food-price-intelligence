import os
import sys
import pickle
import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV

from pakistan_food_price.logging.logger import logger
from pakistan_food_price.exception.exception import PakistanFoodException


# ─── Numpy Array Save / Load ──────────────────────────────────────────────────

def save_numpy_array_data(file_path: str, array: np.ndarray):
    """Numpy array ko .npy file mein save karo"""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as f:
            np.save(f, array)
        logger.info(f"Numpy array save ho gaya: {file_path}")
    except Exception as e:
        raise PakistanFoodException(e, sys)


def load_numpy_array_data(file_path: str) -> np.ndarray:
    """Numpy array .npy file se load karo"""
    try:
        with open(file_path, "rb") as f:
            return np.load(f)
    except Exception as e:
        raise PakistanFoodException(e, sys)


# ─── Object Save / Load (Pickle) ─────────────────────────────────────────────

def save_object(file_path: str, obj: object):
    """Koi bhi Python object pickle file mein save karo"""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as f:
            pickle.dump(obj, f)
        logger.info(f"Object save ho gaya: {file_path}")
    except Exception as e:
        raise PakistanFoodException(e, sys)


def load_object(file_path: str) -> object:
    """Pickle file se object load karo"""
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File nahi mili: {file_path}")
        with open(file_path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        raise PakistanFoodException(e, sys)



# ─── Model Evaluation ─────────────────────────────────────────────────────────

def evaluate_models(
    X_train, y_train,
    X_test,  y_test,
    models: dict,
    params: dict
) -> dict:
    """
    Saare models ko GridSearchCV se tune karo aur R² score report karo.

    Parameters:
        models  → dict of {model_name: model_object}
        params  → dict of {model_name: param_grid}

    Returns:
        report  → dict of {model_name: test_r2_score}
    """
    try:
        report = {}

        for model_name, model in models.items():
            param_grid = params.get(model_name, {})

            logger.info(f"{'='*40}")
            logger.info(f"Model: {model_name}")
            logger.info(f"Params: {param_grid}")

            # GridSearchCV se best hyperparameters dhundo
            if param_grid:
                gs = GridSearchCV(
                    estimator  = model,
                    param_grid = param_grid,
                    cv         = 3,
                    scoring    = "r2",
                    n_jobs     = -1,
                    verbose    = 0
                )
                gs.fit(X_train, y_train)
                model.set_params(**gs.best_params_)
                logger.info(f"Best params: {gs.best_params_}")

            # Final training best params se
            model.fit(X_train, y_train)

            # Scores calculate karo
            y_train_pred = model.predict(X_train)
            y_test_pred  = model.predict(X_test)

            train_r2 = r2_score(y_train, y_train_pred)
            test_r2  = r2_score(y_test,  y_test_pred)

            logger.info(f"Train R²: {train_r2:.4f}")
            logger.info(f"Test  R²: {test_r2:.4f}")

            report[model_name] = test_r2

        return report

    except Exception as e:
        raise PakistanFoodException(e, sys)
