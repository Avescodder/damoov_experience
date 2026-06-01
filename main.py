"""End-to-end driving-event detection pipeline.

    raw trip JSON  ->  windowed feature CSVs  ->  RandomForest  ->  evaluation

Run with:  python main.py   (or:  uv run main.py)
"""

import os

from config import (
    DATA_FOLDER,
    TEST_DATA_FOLDER,
    PROCESSED_DATA_SAVE_NAME,
    PROCESSED_TEST_DATA_SAVE_NAME,
    WINDOW_SIZE_SEC,
    STRIDE_SEC,
    GRAVITY_SEC,
    MIN_EVENT_COVERAGE,
    MIN_EVENT_SEC,
    MAX_EVENT_SEC,
)
from services.data_prep import parse_driving_data
from services.model_trainer import DrivingModelTrainer
from utils.metrics import full_evaluation

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(BASE_DIR, "data", "csv")
TRAIN_CSV = os.path.join(CSV_DIR, PROCESSED_DATA_SAVE_NAME)
TEST_CSV = os.path.join(CSV_DIR, PROCESSED_TEST_DATA_SAVE_NAME)
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")


def build_features():
    print("=== 1. Feature extraction ===")
    for folder, save_name in (
        (DATA_FOLDER, PROCESSED_DATA_SAVE_NAME),
        (TEST_DATA_FOLDER, PROCESSED_TEST_DATA_SAVE_NAME),
    ):
        parse_driving_data(
            folder, save_name, WINDOW_SIZE_SEC, STRIDE_SEC,
            gravity_sec=GRAVITY_SEC, min_coverage=MIN_EVENT_COVERAGE,
            min_event_sec=MIN_EVENT_SEC, max_event_sec=MAX_EVENT_SEC,
        )


def train_and_evaluate():
    print("\n=== 2. Training ===")
    trainer = DrivingModelTrainer(
        n_estimators=200,
        max_depth=18,
        random_state=42,
        use_smote=True,
    )
    trainer.train(TRAIN_CSV)
    trainer.save_model()

    print("\n=== 3. Evaluation on held-out trips ===")
    evaluator = DrivingModelTrainer().load_model()
    test_df = DrivingModelTrainer.load_data(TEST_CSV)
    X_test, y_test = DrivingModelTrainer.split_xy(test_df)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    full_evaluation(
        y_true=y_test,
        y_pred=evaluator.predict(X_test),
        y_proba=evaluator.predict_proba(X_test),
        output_dir=OUTPUT_DIR,
    )


def main():
    build_features()
    train_and_evaluate()


if __name__ == "__main__":
    main()
