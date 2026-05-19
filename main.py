from services.data_prep import parse_driving_data
from config import PROCESSED_TEST_DATA_SAVE_NAME, PROCESSED_DATA_SAVE_NAME, TEST_DATA_FOLDER, DATA_FOLDER

class DataProcessing:
    def __init__(self):
        self.processed_test_data_save_name = PROCESSED_TEST_DATA_SAVE_NAME
        self.processed_data_save_name = PROCESSED_DATA_SAVE_NAME
        self.test_data_folder = TEST_DATA_FOLDER
        self.data_folder = DATA_FOLDER

    def processing_test_data(self):
        result = parse_driving_data(self.test_data_folder, self.processed_test_data_save_name)
        return result
    
    def processing_data(self):
        result = parse_driving_data(self.data_folder, self.processed_data_save_name)
        return result
    
