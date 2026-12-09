"""FastAPI WebLive Hub Server untuk Tugas Besar Sistem Teknologi Multimedia."""

from __future__ import annotations

import argparse
import asyncio
import sys
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import anyio
import cv2
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Pastikan root repositori ada di sys.path saat dijalankan sebagai skrip langsung
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from weblive.camera import SharedWebcam
from weblive.runners.base import BaseFeatureRunner
from weblive.runners.blink_runner import BlinkRunner
from weblive.runners.glasses_runner import GlassesRunner
from weblive.runners.mood_runner import MoodRunner, OUTPUTS_DIR
from weblive.runners.winkbeat_runner import WinkBeatRunner

STATIC_DIR = Path(__file__).resolve().parent / "static"

FEATURE_CATALOG = [
    {
        "id": "winkbeat",
        "title": "WinkBeat (All-in-One 3 Fitur)",
        "badge": "3 Filter dalam 1 Kamera",
        "subtitle": "Gabungan Virtual Glasses + Expression Mood + Blink Count secara bersamaan",
        "description": (
            "Menjalankan seluruh fitur WinkBeat dalam satu stream kamera: kacamata virtual "
            "berubah warna saat tepuk tangan, deteksi 4 ekspresi mood dengan overlay emoticon, "
            "serta penghitung kedipan mata EAR secara real-time."
        ),
        "requirements": ["mediapipe", "opencv-python", "numpy", "sounddevice", "pillow"],
        "controls": [
            "Klik 3 titik wajah untuk aktifkan kacamata",
            "Tepuk tangan / C : Ganti warna kacamata",
            "R : Reset kedipan | E : Mode emoticon",
        ],
    },
    {
        "id": "blink",
        "title": "Blink Count (WinkBeat)",
        "badge": "MediaPipe + EAR",
        "subtitle": "Penghitung kedipan mata real-time berbasis landmark wajah",
        "description": (
            "Mendeteksi 6 titik landmark masing-masing mata dengan MediaPipe Face Landmarker "
            "mode VIDEO dan menghitung Eye Aspect Ratio (EAR) beserta jarak kelopak mata."
        ),
        "requirements": ["mediapipe >= 0.10.14", "opencv-python >= 4.10.0", "numpy >= 1.26.0"],
        "controls": ["R : Reset hitungan kedipan", "Toggle landmark kontur mata", "Atur EAR threshold"],
    },
    {
        "id": "mood",
        "title": "Expression Emoticon",
        "badge": "100% Non-Deep Learning",
        "subtitle": "Deteksi wajah & klasifikasi 4 mood klasik dengan overlay emoticon",
        "description": (
            "Menggunakan Gray World WB, segmentasi kulit YCrCb+HSV, proyeksi integral, "
            "regresi parabola mulut, Sobel alis/glabella, aturan fuzzy, dan alpha blending RGBA."
        ),
        "requirements": ["opencv-python >= 4.8.0", "numpy >= 1.24.0", "pillow >= 10.0.0"],
        "controls": [
            "C : Kalibrasi wajah netral",
            "E : Mode emoticon (floating/mask/corner)",
            "S : Simpan screenshot",
        ],
    },
    {
        "id": "glasses",
        "title": "Virtual Glasses",
        "badge": "Optical Flow + Audio FFT",
        "subtitle": "Kacamata virtual 3-klik tanpa ML & ganti warna lewat tepukan",
        "description": (
            "Kalibrasi 3 titik (sudut mata kiri, mata kanan, ujung hidung), pelacakan "
            "Lucas-Kanade optical flow maju-mundur, dan deteksi tepukan mikrofon berbasis FFT."
        ),
        "requirements": ["opencv-python", "numpy", "sounddevice"],
        "controls": [
            "Klik 3 titik langsung di video",
            "Tepuk tangan / tombol C : Ganti warna",
            "R : Kalibrasi ulang",
        ],
    },
]


class ActionRequest(BaseModel):
    action: str
    payload: Dict[str, Any] = {}


class ModeRequest(BaseModel):
    camera_index: Optional[int] = None


class WebLiveManager:
    """Mengelola siklus hidup fitur aktif, shared webcam, worker processing, dan MJPEG buffer."""

    def __init__(self, camera_index: int = 0) -> None:
        self._op_lock = threading.Lock()
        self._webcam = SharedWebcam(camera_index=camera_index, width=640, height=480, target_fps=30)
        self._runners: Dict[str, BaseFeatureRunner] = {
            "winkbeat": WinkBeatRunner(),
            "blink": BlinkRunner(),
            "mood": MoodRunner(),
            "glasses": GlassesRunner(),
        }
        self._active_mode: str = "idle"
        self._worker_thread: Optional[threading.Thread] = None
        self._worker_stop = threading.Event()

        self._jpeg_lock = threading.Lock()
        self._jpeg_cond = threading.Condition(self._jpeg_lock)
        self._latest_jpeg: Optional[bytes] = None
        self._jpeg_seq: int = 0
        self._last_error: Optional[str] = None

    @property
    def active_mode(self) -> str:
        with self._op_lock:
            return self._active_mode

    def set_mode(self, mode: str, camera_index: Optional[int] = None) -> Dict[str, Any]:
        if mode != "idle" and mode not in self._runners:
            raise ValueError(f"Mode tidak dikenal: {mode}")

        with self._op_lock:
            self._stop_worker_locked()
            if self._active_mode in self._runners:
                self._runners[self._active_mode].stop()

            self._active_mode = mode
            self._last_error = None

            if mode == "idle":
                self._webcam.stop()
                with self._jpeg_cond:
                    self._latest_jpeg = None
                    self._jpeg_seq += 1
                    self._jpeg_cond.notify_all()
                return self.get_state_unlocked()

            runner = self._runners[mode]
            runner.start()

            if runner.uses_webcam:
                ok = self._webcam.start(camera_index=camera_index)
                if not ok:
                    self._last_error = self._webcam.error
            else:
                self._webcam.stop()

            self._worker_stop.clear()
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                args=(mode, runner),
                daemon=True,
                name=f"WebLiveWorker-{mode}",
            )
            self._worker_thread.start()
            return self.get_state_unlocked()

    def _stop_worker_locked(self) -> None:
        self._worker_stop.set()
        thread = self._worker_thread
        self._worker_thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def _publish_frame(self, frame_bgr: Any) -> None:
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            return
        jpg_bytes = buf.tobytes()
        with self._jpeg_cond:
            self._latest_jpeg = jpg_bytes
            self._jpeg_seq += 1
            self._jpeg_cond.notify_all()

    def _worker_loop(self, mode: str, runner: BaseFeatureRunner) -> None:
        last_cam_seq = -1
        frame_times: deque[float] = deque(maxlen=30)
        encode_params_fps = 1.0 / 30.0

        while not self._worker_stop.is_set():
            loop_start = time.perf_counter()

            if runner.uses_webcam:
                if not self._webcam.is_running:
                    ok = self._webcam.start()
                    if not ok:
                        err = self._webcam.error or "Webcam tidak tersedia."
                        self._last_error = err
                        banner = BaseFeatureRunner.build_status_banner(
                            "Webcam Tidak Terbuka",
                            err[:72],
                        )
                        self._publish_frame(banner)
                        if self._worker_stop.wait(0.25):
                            break
                        continue

                seq, cam_frame, cam_err = self._webcam.wait_next_frame(last_cam_seq, timeout=0.25)
                if cam_err:
                    self._last_error = cam_err
                if seq <= last_cam_seq or cam_frame is None:
                    if cam_err:
                        banner = BaseFeatureRunner.build_status_banner("Menunggu Kamera...", cam_err[:72])
                        self._publish_frame(banner)
                    continue
                last_cam_seq = seq
                self._last_error = None
                in_frame = cam_frame
            else:
                in_frame = None

            now = time.perf_counter()
            frame_times.append(now)
            fps = (
                (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
                if len(frame_times) >= 2 and (frame_times[-1] - frame_times[0]) > 1e-6
                else 0.0
            )

            out_frame = runner.process(in_frame, fps)
            if out_frame is not None:
                self._publish_frame(out_frame)

            if not runner.uses_webcam:
                elapsed = time.perf_counter() - loop_start
                sleep_for = encode_params_fps - elapsed
                if sleep_for > 0.001:
                    self._worker_stop.wait(sleep_for)

    def handle_action(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._op_lock:
            if self._active_mode not in self._runners:
                return {"ok": False, "message": "Tidak ada fitur aktif."}
            runner = self._runners[self._active_mode]
            res = runner.handle_action(action, payload)

            # Sinkronkan status webcam bila mode demo pada Expression Emoticon diubah
            if self._active_mode == "mood" and action == "toggle_demo":
                if runner.uses_webcam:
                    if not self._webcam.start():
                        self._last_error = self._webcam.error
                else:
                    self._webcam.stop()
                    self._last_error = None
            return res

    def get_state_unlocked(self) -> Dict[str, Any]:
        mode = self._active_mode
        base: Dict[str, Any] = {
            "mode": mode,
            "camera_index": self._webcam.camera_index,
            "webcam_running": self._webcam.is_running,
            "error": self._last_error,
        }
        if mode in self._runners:
            base.update(self._runners[mode].get_state())
        return base

    def get_state(self) -> Dict[str, Any]:
        with self._op_lock:
            return self.get_state_unlocked()

    def wait_next_jpeg(self, last_seq: int, timeout: float = 0.30) -> tuple[int, Optional[bytes]]:
        with self._jpeg_cond:
            if self._jpeg_seq <= last_seq and self._active_mode != "idle":
                self._jpeg_cond.wait(timeout=timeout)
            return self._jpeg_seq, self._latest_jpeg

    def shutdown(self) -> None:
        self.set_mode("idle")


manager = WebLiveManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    manager.shutdown()


app = FastAPI(title="WebLive Hub - Sistem Teknologi Multimedia", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/features")
async def list_features() -> Dict[str, Any]:
    return {"features": FEATURE_CATALOG, "state": manager.get_state()}


@app.get("/api/state")
async def get_state() -> Dict[str, Any]:
    return manager.get_state()


@app.post("/api/mode/{mode}")
async def switch_mode(mode: str, body: Optional[ModeRequest] = None) -> Dict[str, Any]:
    cam_idx = body.camera_index if body is not None else None
    try:
        state = await anyio.to_thread.run_sync(manager.set_mode, mode, cam_idx)
        return {"ok": True, "state": state}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/action")
async def trigger_action(req: ActionRequest) -> Dict[str, Any]:
    res = await anyio.to_thread.run_sync(manager.handle_action, req.action, req.payload)
    return {"result": res, "state": manager.get_state()}


@app.get("/api/mood/screenshots/{filename}")
async def get_screenshot(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = OUTPUTS_DIR / safe_name
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Screenshot tidak ditemukan.")
    return FileResponse(target, media_type="image/png", filename=safe_name)


@app.get("/stream/video")
async def video_stream() -> StreamingResponse:
    async def frame_generator():
        last_seq = -1
        while manager.active_mode != "idle":
            seq, jpg = await anyio.to_thread.run_sync(manager.wait_next_jpeg, last_seq, 0.30)
            if jpg is not None and seq != last_seq:
                last_seq = seq
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                )
                yield header + jpg + b"\r\n"
            else:
                await asyncio.sleep(0.01)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.websocket("/ws/telemetry")
async def telemetry_ws(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            await ws.send_json(manager.get_state())
            await asyncio.sleep(0.10)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="WebLive Hub - Tugas Besar Sistem Teknologi Multimedia")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--kamera", type=int, default=0)
    args = parser.parse_args()

    manager._webcam.camera_index = args.kamera
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()