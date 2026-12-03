import queue
import threading
import time
from typing import Callable, Optional

import numpy as np
import torch


class InferenceServer(threading.Thread):
    """
    Shared GPU/CPU batch inference server (E1 Step 2).
    Dequeues (cam_id, tensor) items from shared_queue, assembles mini-batches,
    runs a single forward pass on the shared R(2+1)D-18 model, and dispatches
    probabilities back to the originating CameraWorker.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        shared_queue: queue.Queue,
        result_callback: Callable[[str, np.ndarray], None],
        model_lock: Optional[threading.Lock] = None,
        max_batch: int = 8,
        batch_timeout: float = 0.05,
    ):
        super().__init__(daemon=True, name="InferenceServer")
        self.model = model
        self.device = device
        self.shared_queue = shared_queue
        self.result_callback = result_callback
        self.model_lock = model_lock or threading.Lock()
        self.max_batch = max_batch
        self.batch_timeout = batch_timeout

        self._stop_event = threading.Event()
        self._stats_lock = threading.Lock()
        self._last_batch_size = 0
        self._avg_batch_size = 0.0
        self._last_latency_ms = 0.0
        self._avg_latency_ms = 0.0
        self._total_batches = 0
        self._total_inferences = 0

    def stop(self) -> None:
        self._stop_event.set()

    def get_stats(self) -> dict:
        with self._stats_lock:
            return {
                "last_batch_size": self._last_batch_size,
                "avg_batch_size": round(self._avg_batch_size, 2),
                "last_latency_ms": round(self._last_latency_ms, 1),
                "avg_latency_ms": round(self._avg_latency_ms, 1),
                "total_batches": self._total_batches,
                "total_inferences": self._total_inferences,
                "queue_depth": self.shared_queue.qsize(),
                "max_batch": self.max_batch,
                "device": str(self.device),
            }

    def _collect_batch(self) -> list[tuple[str, torch.Tensor]]:
        batch: list[tuple[str, torch.Tensor]] = []
        try:
            first = self.shared_queue.get(timeout=0.1)
            batch.append(first)
        except queue.Empty:
            return batch

        deadline = time.time() + self.batch_timeout
        while len(batch) < self.max_batch:
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            try:
                item = self.shared_queue.get(timeout=remaining)
                batch.append(item)
            except queue.Empty:
                break
        return batch

    def run(self) -> None:
        while not self._stop_event.is_set():
            batch = self._collect_batch()
            if not batch:
                continue

            cam_ids, tensors = zip(*batch)
            t0 = time.time()
            stacked = torch.stack(tensors, dim=0).to(self.device)  # (B, C, T, H, W)

            with self.model_lock:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                        probs_batch = self.model.predict_proba(stacked).cpu().numpy()

            latency_ms = (time.time() - t0) * 1000.0
            bsz = len(batch)

            with self._stats_lock:
                self._last_batch_size = bsz
                self._last_latency_ms = latency_ms
                self._total_batches += 1
                self._total_inferences += bsz
                alpha = 0.2
                if self._total_batches == 1:
                    self._avg_batch_size = float(bsz)
                    self._avg_latency_ms = latency_ms
                else:
                    self._avg_batch_size = (1 - alpha) * self._avg_batch_size + alpha * bsz
                    self._avg_latency_ms = (1 - alpha) * self._avg_latency_ms + alpha * latency_ms

            for cam_id, probs in zip(cam_ids, probs_batch):
                self.result_callback(cam_id, probs)
