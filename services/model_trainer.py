import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from services.data_prep import FEATURE_COLUMNS, TARGET_COLUMN

DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
DEFAULT_MODEL_NAME = "driving_event_rf_model.joblib"


class DrivingModelTrainer:
    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 18,
        random_state: int = 42,
        use_smote: bool = False,
        model_dir: str | None = None,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.use_smote = use_smote
        self.model_dir = model_dir or os.path.abspath(DEFAULT_MODEL_DIR)

        self.pipeline: Pipeline | None = None
        self._is_trained = False

    @staticmethod
    def load_data(csv_path: str) -> pd.DataFrame:
        df = pd.read_csv(csv_path)

        if "trip_id" in df.columns:
            df = df.drop(columns=["trip_id"])

        nan_count = df.isna().sum().sum()
        if nan_count > 0:
            print(f"Found {nan_count} NaN value(s) — filling with 0.")
            df = df.fillna(0)

        df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

        return df

    @staticmethod
    def split_xy(df: pd.DataFrame):
        X = df[FEATURE_COLUMNS].values
        y = df[TARGET_COLUMN].values
        return X, y

    def train(self, train_csv: str) -> "DrivingModelTrainer":

        df = self.load_data(train_csv)
        X, y = self.split_xy(df)

        print(f"Samples : {X.shape[0]}")
        print(f"Features: {X.shape[1]}")
        print(f"Label distribution:")
        unique, counts = np.unique(y, return_counts=True)
        for label, count in zip(unique, counts):
            print(f"Class {label}: {count:>6}  ({count / len(y) * 100:.1f}%)")

        if self.use_smote:
            try:
                from imblearn.over_sampling import SMOTE

                smote = SMOTE(random_state=self.random_state)
                X, y = smote.fit_resample(X, y)
                print(f"Resampled to {len(y)} samples.")
                unique, counts = np.unique(y, return_counts=True)
                for label, count in zip(unique, counts):
                    print(f"      Class {label}: {count:>6}")
            except ImportError:
                print(
                    "imblearn not installed — falling back to class_weight='balanced'."
                )
                self.use_smote = False

        class_weight = None if self.use_smote else "balanced"
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=self.n_estimators,
                        max_depth=self.max_depth,
                        class_weight=class_weight,
                        random_state=self.random_state,
                        n_jobs=-1,
                        min_samples_split=5,
                        min_samples_leaf=2,
                    ),
                ),
            ]
        )

        strategy = "SMOTE" if self.use_smote else "class_weight='balanced'"
        print(f"\nTraining RandomForest ({self.n_estimators} trees, "
              f"max_depth={self.max_depth}, strategy={strategy}) …")
        self.pipeline.fit(X, y)
        self._is_trained = True

        train_acc = self.pipeline.score(X, y)
        print(f"Training accuracy (sanity check): {train_acc:.4f}")

        self.print_feature_importances()
        print("\nTraining complete.")
        return self

    def print_feature_importances(self, top_n: int = 10):
        self._check_trained()
        importances = self.pipeline.named_steps["clf"].feature_importances_
        order = np.argsort(importances)[::-1][:top_n]
        print("\nTop feature importances:")
        for rank, i in enumerate(order, 1):
            print(f"  {rank:>2}. {FEATURE_COLUMNS[i]:<16} {importances[i]:.3f}")

    def predict(self, X):
        self._check_trained()
        return self.pipeline.predict(X)

    def predict_proba(self, X):
        self._check_trained()
        return self.pipeline.predict_proba(X)

    def save_model(self, filename: str | None = None) -> str:
        self._check_trained()
        os.makedirs(self.model_dir, exist_ok=True)
        filepath = os.path.join(self.model_dir, filename or DEFAULT_MODEL_NAME)
        joblib.dump(self.pipeline, filepath)
        return filepath

    def load_model(self, filename: str | None = None) -> "DrivingModelTrainer":
        filepath = os.path.join(self.model_dir, filename or DEFAULT_MODEL_NAME)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"No saved model found at {filepath}")
        self.pipeline = joblib.load(filepath)
        self._is_trained = True
        return self

    def _check_trained(self):
        if not self._is_trained or self.pipeline is None:
            raise RuntimeError(
                "Model has not been trained yet. Call train() or load_model() first."
            )
