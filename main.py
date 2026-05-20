from services.data_prep import parse_driving_data
from config import PROCESSED_TEST_DATA_SAVE_NAME, PROCESSED_DATA_SAVE_NAME, TEST_DATA_FOLDER, DATA_FOLDER, WINDOW_SIZE_SEC, STRIDE_SEC

class DataProcessing:

    def __init__(self):
        self.processed_test_data_save_name = PROCESSED_TEST_DATA_SAVE_NAME
        self.processed_data_save_name = PROCESSED_DATA_SAVE_NAME
        self.test_data_folder = TEST_DATA_FOLDER
        self.data_folder = DATA_FOLDER
        self.window_size_sec = WINDOW_SIZE_SEC
        self.stride_sec = STRIDE_SEC

    def _process(self, folder, save_name, window_size_sec, stride_sec):
        return parse_driving_data(folder, save_name, window_size_sec, stride_sec)

    def processing_test_data(self):
        return self._process(
            self.test_data_folder,
            self.processed_test_data_save_name,
            self.window_size_sec,
            self.stride_sec
        )

    def processing_data(self):
        return self._process(
            self.data_folder,
            self.processed_data_save_name,
            self.window_size_sec,
            self.stride_sec
        )
    
preprocessed_data = DataProcessing()
processing_test_data = preprocessed_data.processing_test_data()
processing_data = preprocessed_data.processing_data()
print(processing_data)
print(processing_test_data)