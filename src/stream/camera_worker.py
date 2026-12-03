import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional, Union

import cv2
import numpy as np
import torch


CLASSES = ["Normal", "Violence", "Weaponized"]


@dataclass
class StreamConfig:
    window_size: int = 24
    num_frames: int = 16
    smooth_windows: int = 3
    normal_stride: int = 10
    alert_stride: int = 4
    target_fps: float = 15.0
    preview_fps: float = 8.0
    preview_width: int = 320
    preview_height: int = 180
    jpeg_quality: int = 68
    alert_threshold: float = 0.50
    alert_debounce_sec: float = 5.0


class CameraWorker(threading.Thread):
    """
    Per-camera ingestion thread (E1 Step 1).
    Reads frames from RTSP / webcam / looping video file, maintains a sliding
    frame buffer, encodes preview JPEGs, and pushes preprocessed clip tensors
    to the shared InferenceServer queue.
    """

    def __init__(
        self,
        cam_id: str,
        source: Union[str, int],
        shared_queue: queue.Queue,
        transform,
        name: Optional[str] = None,
        location: str = "",
        mode: str = "demo",
        loop: bool = True,
        category: Optional[str] = None,
        config: Optional[StreamConfig] = None,
        on_alert: Optional[Callable[[dict], None]] = None,
    ):
        super().__init__(daemon=True, name=f"CamWorker-{cam_id}")
        self.cam_id = cam_id
        self.source = source
        self.shared_queue = shared_queue
        self.transform = transform
        self.cam_name = name or cam_id
        self.location = location or ("Demo Database Feed" if mode == "demo" else "Live RTSP Stream")
        self.mode = mode
        self.loop = loop
        self.category = category
        self.config = config or StreamConfig()
        self.on_alert = on_alert

        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._pending_inference = False

        self._window_buffer: deque[np.ndarray] = deque(maxlen=self.config.window_size)
        self._pred_history: deque[np.ndarray] = deque(maxlen=self.config.smooth_windows)

        # Live telemetry state
        self._status = "connecting"
        self._error_msg = ""
        self._prediction = "Normal"
        self._confidence = 1.0
        self._probabilities = {"Normal": 1.0, "Violence": 0.0, "Weaponized": 0.0}
        self._is_alert = False
        self._fps = 0.0
        self._inferences_count = 0
        self._last_inference_at = 0.0
        self._last_alert_at = 0.0
        self._latest_jpeg: Optional[bytes] = None
        self._frame_seq = 0

    def stop(self) -> None:
        self._stop_event.set()

    def on_inference_result(self, probs: np.ndarray) -> None:
        """Called by InferenceServer when a batch result arrives for this camera."""
        now = time.time()
        alert_payload = None

        with self._lock:
            self._pending_inference = False
            self._pred_history.append(probs)
            avg_probs = np.mean(list(self._pred_history), axis=0)
            top_idx = int(np.argmax(avg_probs))
            pred_label = CLASSES[top_idx]
            conf = float(avg_probs[top_idx])

            is_alert = pred_label in ("Violence", "Weaponized") and conf >= self.config.alert_threshold
            should_emit_alert = (
                is_alert and (now - self._last_alert_at) >= self.config.alert_debounce_sec
            )
            if should_emit_alert:
                self._last_alert_at = now
                alert_payload = {
                    "cam_id": self.cam_id,
                    "name": self.cam_name,
                    "location": self.location,
                    "mode": self.mode,
                    "prediction": pred_label,
                    "confidence": round(conf, 4),
                    "timestamp": now,
                }

            self._prediction = pred_label
            self._confidence = conf
            self._probabilities = {
                "Normal": float(avg_probs[0]),
                "Violence": float(avg_probs[1]),
                "Weaponized": float(avg_probs[2]),
            }
            self._is_alert = is_alert
            self._inferences_count += 1
            self._last_inference_at = now

        if alert_payload and self.on_alert:
            self.on_alert(alert_payload)

    def get_state(self) -> dict:
        with self._lock:
            return {
                "cam_id": self.cam_id,
                "name": self.cam_name,
                "location": self.location,
                "source": str(self.source),
                "mode": self.mode,
                "category": self.category,
                "status": self._status,
                "error_msg": self._error_msg,
                "prediction": self._prediction,
                "confidence": round(self._confidence, 4),
                "probabilities": {k: round(v, 4) for k, v in self._probabilities.items()},
                "is_alert": self._is_alert,
                "fps": round(self._fps, 1),
                "inferences_count": self._inferences_count,
                "last_inference_at": self._last_inference_at,
                "frame_seq": self._frame_seq,
            }

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def _open_capture(self) -> cv2.VideoCapture:
        src = int(self.source) if isinstance(self.source, str) and self.source.isdigit() else self.source
        cap = cv2.VideoCapture(src)
        if isinstance(src, str) and src.lower().startswith("rtsp://"):
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        return cap

    def _encode_preview(self, frame_bgr: np.ndarray) -> Optional[bytes]:
        h, w = frame_bgr.shape[:2]
        pw, ph = self.config.preview_width, self.config.preview_height
        if w != pw or h != ph:
            resized = cv2.resize(frame_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
        else:
            resized = frame_bgr
        ok, buf = cv2.imencode(
            ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), self.config.jpeg_quality]
        )
        return buf.tobytes() if ok else None

    def _build_clip_tensor(self) -> torch.Tensor:
        buf_len = len(self._window_buffer)
        indices = np.linspace(0, buf_len - 1, self.config.num_frames, dtype=int)
        sampled = [self._window_buffer[i] for i in indices]
        stacked = np.stack(sampled, axis=0)  # (T, H, W, C) uint8
        tensor_uint8 = torch.from_numpy(stacked).permute(0, 3, 1, 2)  # (T, C, H, W)
        tensor_norm = self.transform(tensor_uint8)  # (T, C, 112, 112)
        return tensor_norm.permute(1, 0, 2, 3)  # (C, T, 112, 112)

    def run(self) -> None:
        cap = self._open_capture()
        if not cap.isOpened():
            with self._lock:
                self._status = "error" if self.loop else "reconnecting"
                self._error_msg = f"Failed to open source: {self.source}"
            if self.loop:
                return

        frame_idx = 0
        last_preview_time = 0.0
        fps_window_start = time.time()
        fps_frames = 0
        frame_interval = 1.0 / max(1.0, self.config.target_fps)
        preview_interval = 1.0 / max(1.0, self.config.preview_fps)

        while not self._stop_event.is_set():
            loop_start = time.time()
            ret, frame = cap.read()

            if not ret or frame is None:
                if self.loop:
                    # Seamless loop for database demo videos
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        cap.release()
                        time.sleep(0.2)
                        cap = self._open_capture()
                        continue
                else:
                    # Reconnect loop for live RTSP / webcam streams
                    with self._lock:
                        self._status = "reconnecting"
                        self._error_msg = "Stream interrupted, reconnecting..."
                    cap.release()
                    time.sleep(1.5)
                    if self._stop_event.is_set():
                        break
                    cap = self._open_capture()
                    continue

            frame_idx += 1
            fps_frames += 1

            now = time.time()
            if now - fps_window_start >= 1.0:
                measured_fps = fps_frames / (now - fps_window_start)
                fps_window_start = now
                fps_frames = 0
                with self._lock:
                    self._fps = measured_fps
                    self._status = "live"
                    self._error_msg = ""
            elif self._status != "live":
                with self._lock:
                    self._status = "live"
                    self._error_msg = ""

            # Encode preview JPEG at preview_fps to keep CPU & WS bandwidth low
            if now - last_preview_time >= preview_interval:
                jpeg_bytes = self._encode_preview(frame)
                if jpeg_bytes is not None:
                    with self._lock:
                        self._latest_jpeg = jpeg_bytes
                        self._frame_seq += 1
                last_preview_time = now

            # Resize to 112x112 RGB immediately to minimize RAM across 20+ streams
            rgb_small = cv2.cvtColor(
                cv2.resize(frame, (112, 112), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
            self._window_buffer.append(rgb_small)

            # Adaptive FPS throttling (E1 Step 4)
            with self._lock:
                is_alert = self._is_alert
                pending = self._pending_inference

            stride = self.config.alert_stride if is_alert else self.config.normal_stride
            if (
                len(self._window_buffer) >= self.config.num_frames
                and (frame_idx % stride == 0)
                and not pending
            ):
                tensor = self._build_clip_tensor()
                try:
                    self.shared_queue.put_nowait((self.cam_id, tensor))
                    with self._lock:
                        self._pending_inference = True
                except queue.Full:
                    pass

            # Pace file playback to target_fps; live RTSP reads as fast as stream delivers
            if self.loop:
                elapsed = time.time() - loop_start
                sleep_time = frame_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

        cap.release()
        with self._lock:
            self._status = "stopped"
