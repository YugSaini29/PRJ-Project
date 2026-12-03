import base64
import queue
import threading
from collections import deque
from typing import Optional, Union

import numpy as np
import torch

from src.stream.camera_worker import CameraWorker, StreamConfig
from src.stream.inference_server import InferenceServer


class StreamManager:
    """
    Coordinates N concurrent CameraWorkers and a single shared InferenceServer.
    Supports dynamic add/remove of Demo (looping DB) and Live RTSP feeds.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        transform,
        model_lock: Optional[threading.Lock] = None,
        max_batch: int = 8,
        batch_timeout: float = 0.05,
        config: Optional[StreamConfig] = None,
    ):
        self.model = model
        self.device = device
        self.transform = transform
        self.model_lock = model_lock or threading.Lock()
        self.config = config or StreamConfig()

        self.shared_queue: queue.Queue = queue.Queue(maxsize=128)
        self._workers: dict[str, CameraWorker] = {}
        self._workers_lock = threading.Lock()
        self._alerts: deque[dict] = deque(maxlen=60)
        self._alerts_lock = threading.Lock()
        self._next_id = 1

        self.inference_server = InferenceServer(
            model=self.model,
            device=self.device,
            shared_queue=self.shared_queue,
            result_callback=self._dispatch_result,
            model_lock=self.model_lock,
            max_batch=max_batch,
            batch_timeout=batch_timeout,
        )
        self._started = False

    def start(self) -> None:
        if not self._started:
            self.inference_server.start()
            self._started = True

    def stop(self) -> None:
        self.clear_cameras()
        if self._started:
            self.inference_server.stop()
            self.inference_server.join(timeout=2.0)
            self._started = False

    def _dispatch_result(self, cam_id: str, probs: np.ndarray) -> None:
        with self._workers_lock:
            worker = self._workers.get(cam_id)
        if worker is not None:
            worker.on_inference_result(probs)

    def _handle_alert(self, alert: dict) -> None:
        with self._alerts_lock:
            self._alerts.appendleft(alert)

    def generate_cam_id(self, prefix: str = "CAM") -> str:
        with self._workers_lock:
            while True:
                cid = f"{prefix}-{self._next_id:02d}"
                self._next_id += 1
                if cid not in self._workers:
                    return cid

    def add_camera(
        self,
        source: Union[str, int],
        cam_id: Optional[str] = None,
        name: Optional[str] = None,
        location: str = "",
        mode: str = "demo",
        loop: bool = True,
        category: Optional[str] = None,
    ) -> dict:
        self.start()
        cid = cam_id or self.generate_cam_id("CAM" if mode == "demo" else "RTSP")

        with self._workers_lock:
            if cid in self._workers:
                old = self._workers.pop(cid)
                old.stop()

            worker = CameraWorker(
                cam_id=cid,
                source=source,
                shared_queue=self.shared_queue,
                transform=self.transform,
                name=name or cid,
                location=location,
                mode=mode,
                loop=loop,
                category=category,
                config=self.config,
                on_alert=self._handle_alert,
            )
            self._workers[cid] = worker
            worker.start()
            return worker.get_state()

    def remove_camera(self, cam_id: str) -> bool:
        with self._workers_lock:
            worker = self._workers.pop(cam_id, None)
        if worker is None:
            return False
        worker.stop()
        worker.join(timeout=1.0)
        return True

    def clear_cameras(self, mode: Optional[str] = None) -> int:
        with self._workers_lock:
            if mode is None:
                targets = list(self._workers.values())
                self._workers.clear()
            else:
                targets = [w for w in self._workers.values() if w.mode == mode]
                for w in targets:
                    self._workers.pop(w.cam_id, None)

        for w in targets:
            w.stop()
        for w in targets:
            w.join(timeout=1.0)
        return len(targets)

    def get_camera_jpeg(self, cam_id: str) -> Optional[bytes]:
        with self._workers_lock:
            worker = self._workers.get(cam_id)
        if worker is None:
            return None
        return worker.get_latest_jpeg()

    def get_snapshot(self, include_frames: bool = True, mode: Optional[str] = None) -> dict:
        with self._workers_lock:
            workers = list(self._workers.values())

        if mode is not None:
            workers = [w for w in workers if w.mode == mode]

        cameras = []
        alert_count = 0
        total_fps = 0.0
        for w in workers:
            state = w.get_state()
            if state["is_alert"]:
                alert_count += 1
            total_fps += state["fps"]
            if include_frames:
                jpeg = w.get_latest_jpeg()
                state["frame_b64"] = (
                    base64.b64encode(jpeg).decode("ascii") if jpeg is not None else None
                )
            cameras.append(state)

        with self._alerts_lock:
            alerts = list(self._alerts)[:20]

        stats = self.inference_server.get_stats()
        stats["active_cameras"] = len(cameras)
        stats["alert_cameras"] = alert_count
        stats["total_fps"] = round(total_fps, 1)

        return {
            "cameras": cameras,
            "stats": stats,
            "alerts": alerts,
        }
