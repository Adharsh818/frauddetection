import logging
import time
import random
import queue
import multiprocessing as mp
from typing import Optional

import config
from utils.preprocessing import generate_synthetic_transaction

logger = logging.getLogger(__name__)


def _node_worker(node_id: str, out_queue: mp.Queue, stop_event: mp.Event) -> None:
    while not stop_event.is_set():
        try:
            transaction = generate_synthetic_transaction()
            transaction["node_id"] = node_id
            out_queue.put(transaction)
            time.sleep(config.SIMULATION_INTERVAL + random.uniform(-0.1, 0.1))
        except Exception as exc:
            logger.error("[%s] Error generating transaction: %s", node_id, exc)


class NodeSimulator:
    def __init__(self):
        self._processes: list[mp.Process] = []
        self._stop_event: Optional[mp.Event] = None
        self.queue: mp.Queue = mp.Queue(maxsize=500)

    def start(self) -> None:
        if self._processes:
            logger.warning("Simulation already running.")
            return

        self._stop_event = mp.Event()
        for node_id in config.NODE_IDS:
            p = mp.Process(
                target=_node_worker,
                args=(node_id, self.queue, self._stop_event),
                daemon=True,
                name=f"sim-{node_id}",
            )
            p.start()
            self._processes.append(p)
        logger.info("Simulation started. Nodes: %s", config.NODE_IDS)

    def stop(self) -> None:
        if self._stop_event:
            self._stop_event.set()
        for p in self._processes:
            p.join(timeout=3)
            if p.is_alive():
                p.terminate()
        self._processes.clear()
        logger.info("Simulation stopped.")

    def is_running(self) -> bool:
        return bool(self._processes) and any(p.is_alive() for p in self._processes)

    def drain(self, max_items: int = 50) -> list[dict]:
        items = []
        for _ in range(max_items):
            try:
                items.append(self.queue.get_nowait())
            except Exception:
                break
        return items
