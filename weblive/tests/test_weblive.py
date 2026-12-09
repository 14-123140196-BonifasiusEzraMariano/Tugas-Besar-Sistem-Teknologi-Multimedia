"""Verifikasi end-to-end WebLive Hub: isolasi runner, kontrol API, WebSocket, dan stream JPEG."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from weblive.app import app, manager
from weblive.runners.blink_runner import BlinkRunner
from weblive.runners.glasses_runner import GlassesRunner
from weblive.runners.mood_runner import MoodRunner, generate_synthetic_face


def test_blink_runner_lifecycle_and_actions():
    runner = BlinkRunner()
    runner.start()
    try:
        frame = generate_synthetic_face("neutral", width=640, height=480)
        out = runner.process(frame, fps=30.0)
        assert out is not None and out.shape == (480, 640, 3)

        res_lm = runner.handle_action("toggle_landmarks", {})
        assert res_lm["ok"] is True and res_lm["show_landmarks"] is True

        res_th = runner.handle_action("set_threshold", {"value": 0.24})
        assert res_th["ok"] is True and abs(res_th["ear_threshold"] - 0.24) < 1e-6

        res_rst = runner.handle_action("reset", {})
        assert res_rst["ok"] is True
        st = runner.get_state()
        assert st["active"] is True and st["blink_count"] == 0
    finally:
        runner.stop()


def test_mood_runner_lifecycle_and_demo():
    runner = MoodRunner()
    runner.start()
    try:
        # Uji mode webcam dengan frame sintetis
        frame = generate_synthetic_face("happy", width=640, height=480)
        out = runner.process(frame, fps=30.0)
        assert out is not None and out.shape[0] == 480 and out.shape[1] > 640

        # Uji mode demo sintetis (tanpa frame input)
        assert runner.handle_action("toggle_demo", {})["demo_mode"] is True
        assert runner.uses_webcam is False
        out_demo = runner.process(None, fps=30.0)
        assert out_demo is not None

        assert runner.handle_action("cycle_emoticon", {})["emoticon_mode"] == "mask"
        assert runner.handle_action("toggle_pipeline", {})["show_pipeline"] is False
        out_no_pipe = runner.process(None, fps=30.0)
        assert out_no_pipe is not None and out_no_pipe.shape == (480, 640, 3)

        st = runner.get_state()
        assert st["active"] is True and st["demo_mode"] is True
    finally:
        runner.stop()


def test_glasses_runner_calibration_and_tracking():
    runner = GlassesRunner()
    runner.start()
    try:
        # Gunakan wajah sintetis berfitur kontras jelas di mata & ujung hidung
        frame = generate_synthetic_face("neutral", width=640, height=480)
        out0 = runner.process(frame, fps=30.0)
        assert out0 is not None and out0.shape == (480, 640, 3)
        assert runner.get_state()["tracking_status"] == "kalibrasi"

        # Titik mata & hidung pada frame mirror dari generate_synthetic_face (simetris di tengah)
        # Mata kiri layar ~ (278, 198), Mata kanan layar ~ (362, 198), Ujung hidung ~ (320, 250)
        r1 = runner.handle_action("click", {"x": 278, "y": 198})
        assert r1["ok"] is True and r1["clicks_count"] == 1
        r2 = runner.handle_action("click", {"x": 362, "y": 198})
        assert r2["ok"] is True and r2["clicks_count"] == 2
        r3 = runner.handle_action("click", {"x": 320, "y": 250})
        assert r3["ok"] is True and runner.get_state()["tracking_status"] == "aktif"

        out1 = runner.process(frame, fps=30.0)
        assert out1 is not None and out1.shape == (480, 640, 3)

        rc = runner.handle_action("cycle_color", {})
        assert rc["ok"] is True and rc["color_name"] == "Biru"
        rr = runner.handle_action("reset", {})
        assert rr["ok"] is True and runner.get_state()["tracking_status"] == "kalibrasi"
    finally:
        runner.stop()


def test_fastapi_endpoints_and_demo_stream():
    with TestClient(app) as client:
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "STM WebLive Hub" in r_home.text

        r_feat = client.get("/api/features")
        assert r_feat.status_code == 200
        ids = [f["id"] for f in r_feat.json()["features"]]
        assert ids == ["blink", "mood", "glasses"]

        # Aktifkan mode mood lalu langsung alihkan ke demo sintetis agar tidak bergantung webcam fisik saat test
        r_mode = client.post("/api/mode/mood", json={"camera_index": 0})
        assert r_mode.status_code == 200
        r_demo = client.post("/api/action", json={"action": "toggle_demo", "payload": {}})
        assert r_demo.status_code == 200 and r_demo.json()["state"]["demo_mode"] is True

        # Tunggu minimal 1 JPEG dihasilkan oleh worker thread
        deadline = time.time() + 3.0
        jpg = None
        while time.time() < deadline:
            _, jpg = manager.wait_next_jpeg(-1, timeout=0.2)
            if jpg is not None:
                break
        assert jpg is not None and jpg[:2] == b"\xff\xd8"

        decoded = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None and decoded.shape[0] == 480

        # Uji WebSocket telemetry
        with client.websocket_connect("/ws/telemetry") as ws:
            msg = ws.receive_json()
            assert msg["mode"] == "mood" and msg["demo_mode"] is True

        # Kembali ke Beranda (idle)
        r_idle = client.post("/api/mode/idle")
        assert r_idle.status_code == 200 and r_idle.json()["state"]["mode"] == "idle"

