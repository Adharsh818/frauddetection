import logging
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd

import config
from database import db_manager
from model import version_manager
from utils.preprocessing import FEATURE_NAMES

logger = logging.getLogger(__name__)


def train_model(df: pd.DataFrame) -> tuple[RandomForestClassifier, StandardScaler, float, str]:
    X = df[FEATURE_NAMES].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=config.RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    clf = RandomForestClassifier(
        n_estimators=config.N_ESTIMATORS,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    accuracy = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds)

    version_name = db_manager.next_version_name()
    model_path = config.MODELS_DIR / f"model_{version_name}.joblib"
    scaler_path = config.MODELS_DIR / f"scaler_{version_name}.joblib"

    joblib.dump(clf, model_path)
    joblib.dump(scaler, scaler_path)

    db_manager.insert_model_version(version_name, accuracy, str(model_path), str(scaler_path))

    logger.info("Model %s trained. Accuracy: %.4f", version_name, accuracy)
    return clf, scaler, accuracy, report


def initial_train() -> tuple[RandomForestClassifier, StandardScaler, float]:
    from utils.preprocessing import generate_synthetic_dataset

    logger.info("Running initial model training...")
    df = generate_synthetic_dataset(n=2000)
    clf, scaler, accuracy, report = train_model(df)
    logger.info("Initial training complete.\n%s", report)
    return clf, scaler, accuracy
