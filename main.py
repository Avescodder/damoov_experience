from services.data_prep import parse_driving_data
from services.preprocessing import enrich_jsons_with_labels
from config import PROCESSED_TEST_DATA_SAVE_NAME, PROCESSED_DATA_SAVE_NAME, TEST_DATA_FOLDER, DATA_FOLDER

class DataProcessing:

    def __init__(self):
        self.processed_test_data_save_name = PROCESSED_TEST_DATA_SAVE_NAME
        self.processed_data_save_name = PROCESSED_DATA_SAVE_NAME
        self.test_data_folder = TEST_DATA_FOLDER
        self.data_folder = DATA_FOLDER
        self._is_preprocessed = False

        self._preprocess_data()

    def _preprocess_data(self):
        enrich_jsons_with_labels(self.test_data_folder)
        enrich_jsons_with_labels(self.data_folder)

        self._is_preprocessed = True

    def _ensure_preprocessed(self):
        if not self._is_preprocessed:
            raise RuntimeError("Data must be preprocessed first.")

    def _process(self, folder, save_name):
        self._ensure_preprocessed()
        return parse_driving_data(folder, save_name)

    def processing_test_data(self):
        return self._process(
            self.test_data_folder,
            self.processed_test_data_save_name
        )

    def processing_data(self):
        return self._process(
            self.data_folder,
            self.processed_data_save_name
        )
    
preprocessed_data = DataProcessing()
processing_test_data = preprocessed_data.processing_test_data()
processing_data = preprocessed_data.processing_data()