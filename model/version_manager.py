import logging
from database import db_manager

logger = logging.getLogger(__name__)


def register_version(model_path: str, scaler_path: str, accuracy: float) -> int:
    version_name = db_manager.next_version_name()
    vid = db_manager.insert_model_version(version_name, accuracy, model_path, scaler_path)
    logger.info("Registered model version %s (id=%d) with accuracy=%.4f", version_name, vid, accuracy)
    return vid


def get_active_version() -> dict | None:
    return db_manager.get_active_model()


def rollback_to_version(version_id: int) -> bool:
    success = db_manager.rollback_model(version_id)
    if success:
        logger.info("Rolled back to model version id=%d", version_id)
    else:
        logger.warning("Rollback failed: version id=%d not found", version_id)
    return success


def list_versions() -> list[dict]:
    return db_manager.get_all_model_versions()
