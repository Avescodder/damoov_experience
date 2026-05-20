import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_CSV = os.path.join(BASE_DIR, "data", "csv", "processed_driving_data.csv")
TEST_CSV = os.path.join(BASE_DIR, "data", "csv", "processed_driving_test_data.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")


from services.model_trainer import DrivingModelTrainer
from utils.metrics import full_evaluation
from services.data_prep import parse_driving_data
from config import *

def main():
    parse_driving_data(DATA_FOLDER, PROCESSED_DATA_SAVE_NAME, WINDOW_SIZE_SEC, STRIDE_SEC)
    parse_driving_data(TEST_DATA_FOLDER, PROCESSED_TEST_DATA_SAVE_NAME, WINDOW_SIZE_SEC, STRIDE_SEC)


    trainer = DrivingModelTrainer(
        n_estimators=200,
        max_depth=18,
        random_state=42,
        use_smote=True,       
    )

    trainer.train(TRAIN_CSV)


    trainer.save_model()

    evaluator = DrivingModelTrainer()
    evaluator.load_model()

    test_df = DrivingModelTrainer.load_data(TEST_CSV)
    X_test, y_test = DrivingModelTrainer.split_xy(test_df)

    y_pred = evaluator.predict(X_test)
    y_proba = evaluator.predict_proba(X_test)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    full_evaluation(
        y_true=y_test,
        y_pred=y_pred,
        y_proba=y_proba,
        output_dir=OUTPUT_DIR,
    )


if __name__ == "__main__":
    main()