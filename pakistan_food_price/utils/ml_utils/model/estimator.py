import sys
from pakistan_food_price.exception.exception import PakistanFoodException
from pakistan_food_price.logging.logger import logger


class FoodPriceModel:
    """
    Yeh wrapper class hai jo preprocessor + trained model ko
    ek saath rakhti hai.

    Predict karte waqt:
      1. Pehle preprocessor se data transform hoga
      2. Phir model se prediction aayegi

    Isse hum model.pkl mein dono cheezein ek saath save karte hain.
    """

    def __init__(self, preprocessor, model):
        try:
            self.preprocessor = preprocessor   # KNNImputer + RobustScaler pipeline
            self.model        = model           # Trained regression model
        except Exception as e:
            raise PakistanFoodException(e, sys)

    def predict(self, x):
        """
        Raw input diya → preprocessor se transform karo → model se predict karo
        """
        try:
            logger.info("FoodPriceModel: preprocessing shuru")
            x_transformed = self.preprocessor.transform(x)
            logger.info("FoodPriceModel: prediction shuru")
            y_pred = self.model.predict(x_transformed)
            return y_pred
        except Exception as e:
            raise PakistanFoodException(e, sys)
