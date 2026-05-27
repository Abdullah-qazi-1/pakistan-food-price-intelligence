import sys
from pakistan_food_price.logging.logger import logger

class PakistanFoodException(Exception):
    def __init__(self, error_message, error_details: sys):
        super().__init__(error_message)
        self.error_message = error_message
        _, _, exc_tb = error_details.exc_info()
        self.lineno = exc_tb.tb_lineno
        self.file_name = exc_tb.tb_frame.f_code.co_filename

    def __str__(self):
        return "Error occurred in script [{0}] at line [{1}] with message [{2}]".format(
            self.file_name,
            self.lineno,
            str(self.error_message)
        )