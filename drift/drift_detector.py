import logging
from collections import deque
from river.drift import ADWIN

import config

logger = logging.getLogger(__name__)


class DriftDetector:
    def __init__(self):
        self._adwin = ADWIN(delta=config.ADWIN_DELTA)
        self._window: deque[int] = deque(maxlen=config.ROLLING_WINDOW_SIZE)
        self._drift_detected = False
        self._last_reason = ""

    def update(self, prediction: int, actual: int) -> bool:
        correct = int(prediction == actual)
        self._window.append(correct)
        in_drift = self._adwin.update(correct)
        if in_drift:
            self._drift_detected = True
            self._last_reason = "ADWIN detected distribution shift"
            logger.warning("ADWIN drift detected.")
        return in_drift

    def rolling_accuracy(self) -> float:
        if not self._window:
            return 1.0
        return sum(self._window) / len(self._window)

    def check_drift(self) -> dict:
        accuracy = self.rolling_accuracy()
        accuracy_trigger = accuracy < config.DRIFT_ACCURACY_THRESHOLD

        if self._drift_detected:
            reason = self._last_reason
        elif accuracy_trigger:
            reason = f"Rolling accuracy {accuracy:.3f} below threshold {config.DRIFT_ACCURACY_THRESHOLD}"
        else:
            reason = ""

        drift = self._drift_detected or accuracy_trigger

        return {
            "drift_detected": drift,
            "reason": reason,
            "accuracy": round(accuracy, 4),
            "adwin_triggered": self._drift_detected,
            "accuracy_triggered": accuracy_trigger,
        }

    def reset(self) -> None:
        self._adwin = ADWIN(delta=config.ADWIN_DELTA)
        self._window.clear()
        self._drift_detected = False
        self._last_reason = ""
        logger.info("Drift detector reset.")
