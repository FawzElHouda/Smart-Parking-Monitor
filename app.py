from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel
from demo_video import DEMO_LENGTH, DEMO_SLOTS, FPS as DEMO_FPS, PHASES, build_video, phase_at, render_frame

ROOT = Path(__file__).parent
CONFIG_PATH = ROOT / "config.json"
DEMO_PATH = ROOT / "assets" / "parking_dashboard_demo.mp4"
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def load_config() -> dict[str, Any]:
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text())
    return {
        "model": os.getenv("PARKING_MODEL", "yolo11n.pt"),
        "confidence": 0.35,
        "slots": [],
        "line": {"x1": 0.5, "y1": 0.1, "x2": 0.5, "y2": 0.9},
        "occupied_threshold": 0.20,
    }


class ParkingSystem:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.config = load_config()
        self.frame: np.ndarray | None = None
        self.jpeg: bytes | None = None
        self.source_label = "Aucune source"
        self.running = False
        self.stop_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.model = None
        self.in_count = 0
        self.out_count = 0
        self.total_frames = 0
        self.fps = 0.0
        self.latency_ms = 0.0
        self.current_vehicles = 0
        self.events: deque[dict[str, str]] = deque(maxlen=100)
        self.track_positions: dict[int, tuple[float, float]] = {}
        self.slot_votes: dict[str, deque[bool]] = {}
        self.slot_states: dict[str, bool] = {}
        self.last_event: dict[str, float] = {}
        self.error: str | None = None
        self.demo_zones = False

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            slots = self.config["slots"]
            occupied = sum(self.slot_states.get(str(s["id"]), False) for s in slots)
            return {
                "running": self.running,
                "source": self.source_label,
                "vehicles": self.current_vehicles,
                "entered": self.in_count,
                "exited": self.out_count,
                "total": len(slots),
                "occupied": occupied,
                "free": max(0, len(slots) - occupied),
                "occupancy": round(occupied / len(slots) * 100) if slots else 0,
                "fps": round(self.fps, 1),
                "latency_ms": round(self.latency_ms),
                "frames": self.total_frames,
                "slots": [{**s, "occupied": self.slot_states.get(str(s["id"]), False)} for s in slots],
                "events": list(self.events),
                "error": self.error,
            }

    def log(self, kind: str, detail: str) -> None:
        self.events.appendleft({"time": datetime.now().strftime("%H:%M:%S"), "kind": kind, "detail": detail})

    def start(self, source: int | str, label: str) -> None:
        self.stop()
        with self.lock:
            if self.demo_zones:
                self.config["slots"] = []
                self.demo_zones = False
            self.stop_event = threading.Event()
            self.running = True
            self.source_label = label
            self.error = None
            self.track_positions.clear()
            self.slot_votes.clear()
            self.slot_states.clear()
            self.last_event.clear()
            self.in_count = self.out_count = self.total_frames = 0
            self.events.clear()
            self.log("Système", f"Source démarrée : {label}")
            self.worker = threading.Thread(target=self._run, args=(source, self.stop_event), daemon=True)
            self.worker.start()

    def stop(self) -> None:
        with self.lock:
            if self.running:
                self.stop_event.set()
                worker = self.worker
            else:
                worker = None
        if worker and worker is not threading.current_thread():
            worker.join(timeout=3)
        with self.lock:
            self.running = False
            self.worker = None

    def start_demo(self) -> None:
        self.stop()
        with self.lock:
            self.stop_event = threading.Event()
            self.running = True
            self.source_label = "Scénario parking (simulation)"
            self.error = None
            self.config["slots"] = json.loads(json.dumps(DEMO_SLOTS))
            self.demo_zones = True
            self.config["line"] = {"x1": .5, "y1": .1, "x2": .5, "y2": .9}
            self.track_positions.clear()
            self.slot_votes.clear()
            self.slot_states = {str(s["id"]): False for s in DEMO_SLOTS}
            self.last_event.clear()
            self.in_count = self.out_count = self.total_frames = 0
            self.events.clear()
            self.worker = threading.Thread(target=self._run_demo, args=(self.stop_event,), daemon=True)
            self.worker.start()

    def start_browser_camera(self) -> None:
        self.stop()
        with self.lock:
            if self.demo_zones:
                # Demo zones are only meaningful on the generated demo frame.
                self.config["slots"] = []
                self.demo_zones = False
            self.stop_event = threading.Event()
            self.running = True
            self.source_label = "Caméra navigateur · YOLO + ByteTrack"
            self.error = None
            self.model = None  # Reinitialize ByteTrack IDs for a fresh camera session.
            self.track_positions.clear()
            self.slot_votes.clear()
            self.slot_states.clear()
            self.last_event.clear()
            self.in_count = self.out_count = self.total_frames = 0
            self.current_vehicles = 0
            self.events.clear()
            self.log("Système", "Flux caméra du navigateur démarré")

    def process_browser_frame(self, frame: np.ndarray) -> bytes:
        started = time.perf_counter()
        model = self._get_model()
        result = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=list(VEHICLE_CLASSES),
            conf=float(self.config.get("confidence", 0.35)),
            verbose=False,
        )[0]
        detections = []
        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            coords = boxes.xyxy.cpu().numpy().astype(int)
            ids = boxes.id.cpu().numpy().astype(int)
            classes = boxes.cls.cpu().numpy().astype(int)
            h, w = frame.shape[:2]
            for (x1, y1, x2, y2), tid, cls in zip(coords, ids, classes):
                if int(cls) not in VEHICLE_CLASSES:
                    continue
                cx, cy = (x1 + x2) / (2 * w), (y1 + y2) / (2 * h)
                detections.append((int(tid), int(cls), int(x1), int(y1), int(x2), int(y2), cx, cy))
        self._update_counts(detections, frame.shape[1], frame.shape[0])
        annotated = self._annotate(frame, detections)
        encoded, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
        elapsed = time.perf_counter() - started
        with self.lock:
            self.frame = annotated
            self.jpeg = buf.tobytes() if encoded else None
            self.current_vehicles = len(detections)
            self.total_frames += 1
            self.latency_ms = elapsed * 1000
            self.fps = 1 / elapsed if elapsed else 0
        return buf.tobytes() if encoded else b""

    def _run_demo(self, stop_event: threading.Event) -> None:
        if not DEMO_PATH.exists():
            build_video(DEMO_PATH)
        started = time.perf_counter()
        last_phase = -1
        previous_occupied: set[str] = set()
        normal_end = True
        while not stop_event.is_set():
            elapsed = time.perf_counter() - started
            if elapsed >= DEMO_LENGTH:
                break
            phase_index = phase_at(elapsed)
            phase = PHASES[phase_index]
            occupied = set(phase["occupied"])
            if phase_index != last_phase:
                with self.lock:
                    for sid in sorted(occupied - previous_occupied):
                        self.log("Entrée", f"Voiture démo → place {sid}")
                    for sid in sorted(previous_occupied - occupied):
                        self.log("Sortie", f"Voiture démo ← place {sid}")
                    for slot in DEMO_SLOTS:
                        sid = str(slot["id"])
                        self.slot_states[sid] = sid in occupied
                    self.in_count = phase["entered"]
                    self.out_count = phase["exited"]
                    self.current_vehicles = len(occupied)
                previous_occupied = occupied
                last_phase = phase_index
            frame_number = min(int(elapsed * DEMO_FPS), DEMO_LENGTH * DEMO_FPS - 1)
            started_frame = time.perf_counter()
            frame = render_frame(frame_number)
            encoded, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            frame_latency = (time.perf_counter() - started_frame) * 1000
            with self.lock:
                self.frame = frame
                self.jpeg = buf.tobytes() if encoded else None
                self.total_frames += 1
                self.fps = DEMO_FPS
                self.latency_ms = frame_latency
            time.sleep(max(0, 1 / DEMO_FPS - frame_latency / 1000))
        else:
            normal_end = False
        with self.lock:
            self.running = False
            if normal_end:
                self.log("Démo terminée", "Toutes les places sont libres")

    def _get_model(self):
        if self.model is None:
            from ultralytics import YOLO
            self.model = YOLO(self.config.get("model", "yolo11n.pt"))
        return self.model

    def _run(self, source: int | str, stop_event: threading.Event) -> None:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            with self.lock:
                self.error = "Impossible d’ouvrir la source vidéo. Vérifiez la caméra ou le fichier."
                self.running = False
            cap.release()
            return
        source_fps = cap.get(cv2.CAP_PROP_FPS) or 25
        is_camera = isinstance(source, int)
        try:
            model = self._get_model()
            while not stop_event.is_set():
                started = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    if is_camera:
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                result = model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=list(VEHICLE_CLASSES),
                    conf=float(self.config.get("confidence", 0.35)),
                    verbose=False,
                )[0]
                boxes = result.boxes
                detections: list[tuple[int, int, int, int, int, int, float, float]] = []
                if boxes is not None and boxes.id is not None:
                    coords = boxes.xyxy.cpu().numpy().astype(int)
                    ids = boxes.id.cpu().numpy().astype(int)
                    classes = boxes.cls.cpu().numpy().astype(int)
                    h, w = frame.shape[:2]
                    for (x1, y1, x2, y2), tid, cls in zip(coords, ids, classes):
                        if int(cls) not in VEHICLE_CLASSES:
                            continue
                        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
                        detections.append((int(tid), int(cls), x1, y1, x2, y2, cx, cy))
                self._update_counts(detections, frame.shape[1], frame.shape[0])
                annotated = self._annotate(frame, detections)
                encoded, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
                elapsed = time.perf_counter() - started
                with self.lock:
                    self.frame = annotated
                    self.jpeg = buf.tobytes() if encoded else None
                    self.current_vehicles = len(detections)
                    self.total_frames += 1
                    self.latency_ms = elapsed * 1000
                    self.fps = 1 / elapsed if elapsed else 0
                # Keep uploaded clips close to their recorded playback speed.
                if not is_camera:
                    time.sleep(max(0, min(1 / source_fps - elapsed, 0.08)))
        except Exception as exc:
            with self.lock:
                self.error = f"Erreur de traitement : {exc}"
                self.log("Erreur", str(exc)[:120])
        finally:
            cap.release()
            with self.lock:
                self.running = False

    def _update_counts(self, detections, width: int, height: int) -> None:
        with self.lock:
            line = self.config["line"]
            lx = (line["x1"] + line["x2"]) / 2
            current: dict[int, tuple[float, float]] = {}
            for det in detections:
                tid, cls, *_coords, cx, cy = det
                current[tid] = (cx, cy)
                if tid in self.track_positions:
                    old_x, _ = self.track_positions[tid]
                    # Default gate is vertical: left-to-right = entry, right-to-left = exit.
                    if old_x < lx <= cx:
                        self.in_count += 1
                        self.log("Entrée", f"{VEHICLE_CLASSES[cls]} #{tid}")
                    elif old_x >= lx > cx:
                        self.out_count += 1
                        self.log("Sortie", f"{VEHICLE_CLASSES[cls]} #{tid}")
            self.track_positions.update(current)
            # Drop stale tracks so ByteTrack ID reuse does not create false crossings.
            active_ids = {d[0] for d in detections}
            self.track_positions = {k: v for k, v in self.track_positions.items() if k in active_ids}
            h, w = height, width
            for slot in self.config["slots"]:
                sid = str(slot["id"])
                sx1, sy1, sx2, sy2 = slot["x1"] * w, slot["y1"] * h, slot["x2"] * w, slot["y2"] * h
                area = max(1, (sx2 - sx1) * (sy2 - sy1))
                overlaps = []
                for d in detections:
                    _tid, _cls, x1, y1, x2, y2, _cx, _cy = d
                    inter = max(0, min(sx2, x2) - max(sx1, x1)) * max(0, min(sy2, y2) - max(sy1, y1))
                    overlaps.append(inter / area)
                vote = max(overlaps, default=0) >= float(self.config.get("occupied_threshold", 0.2))
                votes = self.slot_votes.setdefault(sid, deque(maxlen=5))
                votes.append(vote)
                # Hysteresis: require 3 of the last 5 frames before changing state.
                if len(votes) >= 3 and sum(votes) >= 3 and not self.slot_states.get(sid, False):
                    self.slot_states[sid] = True
                    self.log("Place occupée", f"Place {sid}")
                elif len(votes) >= 3 and sum(votes) <= 2 and self.slot_states.get(sid, False):
                    self.slot_states[sid] = False
                    self.log("Place libérée", f"Place {sid}")

    def _annotate(self, frame: np.ndarray, detections) -> np.ndarray:
        out = frame.copy()
        h, w = out.shape[:2]
        with self.lock:
            config = json.loads(json.dumps(self.config))
            states = self.slot_states.copy()
        line = config["line"]
        cv2.line(out, (int(line["x1"] * w), int(line["y1"] * h)), (int(line["x2"] * w), int(line["y2"] * h)), (255, 190, 40), 2)
        for slot in config["slots"]:
            sid = str(slot["id"])
            x1, y1, x2, y2 = [int(slot[k] * (w if "x" in k else h)) for k in ("x1", "y1", "x2", "y2")]
            occupied = states.get(sid, False)
            color = (60, 70, 235) if occupied else (65, 210, 110)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            cv2.putText(out, f"{sid}: {'OCCUPEE' if occupied else 'LIBRE'}", (x1 + 4, max(20, y1 + 20)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 2)
        for d in detections:
            tid, cls, x1, y1, x2, y2, *_ = d
            cv2.rectangle(out, (x1, y1), (x2, y2), (60, 210, 245), 2)
            cv2.putText(out, f"{VEHICLE_CLASSES[cls]} #{tid}", (x1, max(20, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, .55, (60, 210, 245), 2)
        return out


system = ParkingSystem()
app = FastAPI(title="Smart Parking Monitor", version="1.0.0")


class ConfigUpdate(BaseModel):
    slots: list[dict[str, Any]] | None = None
    line: dict[str, float] | None = None


@app.get("/", response_class=HTMLResponse)
def home():
    return HTML


@app.get("/api/status")
def status():
    return system.snapshot()


@app.get("/video_feed")
def video_feed():
    def generate():
        while True:
            with system.lock:
                frame = system.jpeg
            if frame:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            else:
                time.sleep(0.1)
    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/demo-video")
def demo_video():
    if not DEMO_PATH.exists():
        build_video(DEMO_PATH)
    return FileResponse(DEMO_PATH, media_type="video/mp4", filename="parking_dashboard_demo.mp4")


@app.get("/project-demo")
def project_demo():
    path = ROOT / "assets" / "project_demonstration.mp4"
    if not path.exists():
        raise HTTPException(404, "Project demonstration video is missing.")
    return FileResponse(path, media_type="video/mp4", filename="project_demonstration.mp4")


@app.post("/api/start-camera")
def start_camera():
    system.start(0, "Caméra locale")
    return {"ok": True}


@app.post("/api/start-browser-camera")
def start_browser_camera():
    system.start_browser_camera()
    return {"ok": True}


@app.post("/api/process-frame")
async def process_frame(file: UploadFile = File(...)):
    if not system.running or system.source_label != "Caméra navigateur · YOLO + ByteTrack":
        raise HTTPException(409, "Démarrez d’abord le flux caméra du navigateur.")
    contents = await file.read()
    frame = cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "Image caméra invalide.")
    try:
        jpeg = system.process_browser_frame(frame)
    except Exception as exc:
        with system.lock:
            system.error = f"Erreur YOLO : {exc}"
            system.running = False
        raise HTTPException(500, system.error)
    return Response(content=jpeg, media_type="image/jpeg")


@app.post("/api/start-demo")
def start_demo():
    system.start_demo()
    return {"ok": True, "message": "Simulated dashboard scenario started"}


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        path = tmp.name
    system.start(path, Path(file.filename or "Vidéo").name)
    return {"ok": True}


@app.post("/api/stop")
def stop():
    system.stop()
    return {"ok": True}


@app.post("/api/config")
def update_config(payload: ConfigUpdate):
    with system.lock:
        if payload.slots is not None:
            cleaned = []
            for i, s in enumerate(payload.slots):
                try:
                    x1, x2 = sorted((float(s["x1"]), float(s["x2"])))
                    y1, y2 = sorted((float(s["y1"]), float(s["y2"])))
                    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                        raise ValueError
                    cleaned.append({"id": str(s.get("id", i + 1)), "x1": x1, "y1": y1, "x2": x2, "y2": y2})
                except (KeyError, TypeError, ValueError):
                    raise HTTPException(400, "Zones invalides : chaque rectangle doit rester dans l’image.")
            system.config["slots"] = cleaned
            system.demo_zones = False
            system.slot_states.clear()
            system.slot_votes.clear()
        if payload.line is not None:
            if not all(0 <= float(payload.line[k]) <= 1 for k in ("x1", "x2", "y1", "y2")):
                raise HTTPException(400, "La ligne doit rester dans l’image.")
            system.config["line"] = payload.line
        CONFIG_PATH.write_text(json.dumps(system.config, indent=2))
    return {"ok": True}


@app.exception_handler(Exception)
async def unexpected_error(_request, exc):
    return JSONResponse(status_code=500, content={"detail": str(exc)})


HTML = r'''<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Smart Parking Monitor</title><style>
:root{--bg:#0b1220;--panel:#121d2e;--line:#25364c;--text:#edf4ff;--muted:#8ea3bc;--cyan:#42d6d0;--green:#4dd599;--red:#ff6f79;--amber:#ffc66d}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px Inter,system-ui, sans-serif}.wrap{max-width:1440px;margin:auto;padding:28px}.top{display:flex;justify-content:space-between;align-items:center;margin-bottom:22px}.brand{display:flex;gap:12px;align-items:center}.logo{background:#153b48;border:1px solid #2a7580;border-radius:13px;padding:11px;font-size:21px}.brand h1{margin:0;font-size:22px}.brand p{margin:4px 0;color:var(--muted)}.status{color:var(--muted)}.status b{color:var(--green)}.cards{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin-bottom:16px}.card,.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px}.card{padding:16px}.label{color:var(--muted);font-size:12px}.value{font-size:27px;font-weight:700;margin:7px 0 1px}.sub{color:var(--muted);font-size:11px}.main{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(280px,.8fr);gap:16px}.panel{padding:16px}.panelhead{display:flex;justify-content:space-between;align-items:center;margin-bottom:13px}.panel h2{font-size:15px;margin:0}.tag{color:var(--cyan);font-size:11px;border:1px solid #2d6570;background:#10303a;border-radius:20px;padding:5px 9px}#view{display:block;width:100%;min-height:280px;max-height:65vh;object-fit:contain;background:#080d16;border-radius:10px}.controls{display:flex;gap:9px;flex-wrap:wrap;margin-top:12px}button,.upload{border:1px solid #31465d;background:#1b2c41;color:var(--text);padding:9px 12px;border-radius:8px;cursor:pointer;font:inherit}button.primary{background:#145e66;border-color:#27888c}button.stop{background:#4d2632;border-color:#80404a}.upload input{display:none}.hint{color:var(--muted);font-size:12px;margin:10px 0 0}.section{margin-top:16px}.slots{display:grid;grid-template-columns:repeat(auto-fill,minmax(105px,1fr));gap:8px}.slot{padding:12px;border:1px solid var(--line);border-radius:9px;background:#101a29}.slot span{display:block;font-size:11px;color:var(--muted)}.slot b{display:block;margin-top:5px}.slot.free b{color:var(--green)}.slot.busy b{color:var(--red)}.events{max-height:300px;overflow:auto}.event{display:grid;grid-template-columns:58px 1fr;gap:8px;padding:10px 0;border-bottom:1px solid #223146}.event time{font-size:11px;color:var(--muted)}.event b{font-size:12px;color:var(--cyan)}.event small{display:block;color:var(--muted);margin-top:3px}.error{color:var(--red);font-size:12px}.footer{color:var(--muted);font-size:11px;margin-top:17px}.toolbar{display:flex;gap:8px;align-items:center}.toolbar button{padding:6px 9px;font-size:12px}@media(max-width:900px){.cards{grid-template-columns:repeat(2,1fr)}.main{grid-template-columns:1fr}.wrap{padding:16px}}
</style></head><body><div class="wrap"><header class="top"><div class="brand"><div class="logo">▦</div><div><h1>Smart Parking Monitor</h1><p>Suivi des véhicules · Occupation des places · Temps réel</p></div></div><div class="status" id="status">● <b>Prêt</b></div></header>
<section class="cards"><div class="card"><div class="label">PLACES OCCUPÉES</div><div class="value" id="occupied">0</div><div class="sub" id="capacity">sur 0 places configurées</div></div><div class="card"><div class="label">PLACES LIBRES</div><div class="value" id="free">0</div><div class="sub">disponibles maintenant</div></div><div class="card"><div class="label">OCCUPATION</div><div class="value" id="rate">0%</div><div class="sub">taux instantané</div></div><div class="card"><div class="label">ENTRÉES</div><div class="value" id="entered">0</div><div class="sub">depuis le démarrage</div></div><div class="card"><div class="label">SORTIES</div><div class="value" id="exited">0</div><div class="sub">depuis le démarrage</div></div></section>
<div class="main"><div><section class="panel"><div class="panelhead"><h2>Flux vidéo et suivi</h2><span class="tag" id="source">Aucune source</span></div><img id="view" src="/video_feed" alt="Flux annoté en direct"><video id="browserCamera" autoplay playsinline muted style="display:none"></video><div class="controls"><button class="primary" onclick="startCamera()">▶ Start live YOLO camera</button><label class="upload">▣ Ouvrir une vidéo<input id="file" type="file" accept="video/*" onchange="uploadVideo(this.files[0])"></label><button onclick="runDemo()">▣ Run parking demo</button><a class="upload" href="/demo-video" download>↓ Download dashboard scenario</a><a class="upload" href="/project-demo" download>↓ Download full project demo</a><button class="stop" onclick="stopVideo()">■ Arrêter</button></div><p class="hint">The browser will ask for camera access when you press the live button. YOLO processes frames on this computer; frames are not recorded.</p><p class="hint">La première exécution télécharge automatiquement le modèle YOLO. Le scénario de démonstration simule les changements de places ; utilisez caméra/vidéo pour tester la détection réelle.</p><p class="error" id="error"></p></section>
<section class="panel section"><div class="panelhead"><h2>Configuration des places</h2><div class="toolbar"><button onclick="toggleDraw()" id="drawBtn">＋ Dessiner une place</button><button onclick="clearSlots()">Effacer les places</button></div></div><div id="slots" class="slots"><span class="hint">Aucune place configurée. Démarrez la vidéo puis dessinez les rectangles sur l’image.</span></div><p class="hint" id="drawHint">Cliquez « Dessiner une place », puis tracez un rectangle sur l’image pour définir une place.</p></section></div>
<section class="panel"><div class="panelhead"><h2>Événements récents</h2><span class="tag" id="fps">0 FPS</span></div><div class="sub" id="perf">Latence — · véhicules visibles —</div><div class="events section" id="events"><span class="hint">Les événements de suivi apparaîtront ici.</span></div><div class="footer">Le comptage entrée/sortie utilise le franchissement de la ligne affichée. Direction par défaut : gauche → droite = entrée.</div></section></div><p class="footer">Projet semestriel 4 · Sujet 3 — Smart Parking Monitoring</p></div>
<script>
let drawMode=false,drag=null,slots=[],browserCamera=null,cameraTimer=null,cameraBusy=false,lastFrameUrl=null;const img=document.getElementById('view');
function point(e){const r=img.getBoundingClientRect();return {x:Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),y:Math.max(0,Math.min(1,(e.clientY-r.top)/r.height))}}
function toggleDraw(){drawMode=!drawMode;document.getElementById('drawBtn').textContent=drawMode?'✓ Terminer le dessin':'＋ Dessiner une place';document.getElementById('drawHint').textContent=drawMode?'Tracez chaque place sur l’image, une par une.':'Cliquez « Dessiner une place », puis tracez un rectangle sur l’image.'}
img.addEventListener('pointerdown',e=>{if(!drawMode)return;drag=point(e);img.setPointerCapture(e.pointerId)});img.addEventListener('pointerup',async e=>{if(!drag)return;const p=point(e);if(Math.abs(p.x-drag.x)>.01&&Math.abs(p.y-drag.y)>.01){slots.push({id:String(slots.length+1),x1:Math.min(p.x,drag.x),y1:Math.min(p.y,drag.y),x2:Math.max(p.x,drag.x),y2:Math.max(p.y,drag.y)});await saveSlots()}drag=null});
async function saveSlots(){await fetch('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({slots})});refresh()}
async function clearSlots(){slots=[];await saveSlots()}
function releaseBrowserCamera(){if(cameraTimer){clearInterval(cameraTimer);cameraTimer=null}if(browserCamera){browserCamera.getTracks().forEach(t=>t.stop());browserCamera=null}cameraBusy=false;if(lastFrameUrl){URL.revokeObjectURL(lastFrameUrl);lastFrameUrl=null}}
async function startCamera(){
 releaseBrowserCamera();const error=document.getElementById('error');error.textContent='';
 if(!navigator.mediaDevices?.getUserMedia){error.textContent='Camera capture is unavailable in this browser. Use Open video instead.';return}
 try{browserCamera=await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment',width:{ideal:1280},height:{ideal:720}},audio:false});const video=document.getElementById('browserCamera');video.srcObject=browserCamera;await video.play();const started=await fetch('/api/start-browser-camera',{method:'POST'});if(!started.ok)throw new Error('Could not start the local YOLO service');
  const canvas=document.createElement('canvas'),ctx=canvas.getContext('2d');cameraTimer=setInterval(async()=>{if(cameraBusy||!browserCamera||video.readyState<2)return;cameraBusy=true;try{canvas.width=video.videoWidth;canvas.height=video.videoHeight;ctx.drawImage(video,0,0,canvas.width,canvas.height);const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',.78));if(!blob)return;const form=new FormData();form.append('file',blob,'camera-frame.jpg');const response=await fetch('/api/process-frame',{method:'POST',body:form});if(!response.ok){const info=await response.json();throw new Error(info.detail||'Frame processing failed')}const url=URL.createObjectURL(await response.blob());if(lastFrameUrl)URL.revokeObjectURL(lastFrameUrl);lastFrameUrl=url;img.src=url}catch(e){releaseBrowserCamera();error.textContent=`Live detection stopped: ${e.message}`}finally{cameraBusy=false}},100);refresh()
 }catch(e){releaseBrowserCamera();error.textContent=`Camera access was not granted or is unavailable (${e.name||'error'}). Allow camera access for this site, then try again.`}
}
async function runDemo(){releaseBrowserCamera();const r=await fetch('/api/start-demo',{method:'POST'});if(!r.ok)alert('Impossible de démarrer le scénario de démonstration');refresh()}
async function stopVideo(){releaseBrowserCamera();await fetch('/api/stop',{method:'POST'});img.src='/video_feed';refresh()}
async function uploadVideo(f){if(!f)return;releaseBrowserCamera();const d=new FormData();d.append('file',f);const r=await fetch('/api/upload',{method:'POST',body:d});if(!r.ok)alert('Échec du chargement vidéo');else img.src='/video_feed';refresh()}
async function refresh(){try{const d=await(await fetch('/api/status')).json();document.getElementById('occupied').textContent=d.occupied;document.getElementById('free').textContent=d.free;document.getElementById('rate').textContent=d.occupancy+'%';document.getElementById('entered').textContent=d.entered;document.getElementById('exited').textContent=d.exited;document.getElementById('capacity').textContent=`sur ${d.total} places configurées`;document.getElementById('source').textContent=d.source;document.getElementById('status').innerHTML=d.running?'● <b>En direct</b>':'● <b style="color:var(--muted)">Arrêté</b>';document.getElementById('fps').textContent=d.fps+' FPS';document.getElementById('perf').textContent=`Latence ${d.latency_ms} ms · ${d.vehicles} véhicule(s) visible(s) · ${d.frames} images traitées`;document.getElementById('error').textContent=d.error||'';slots=d.slots.map(s=>({id:String(s.id),x1:s.x1,y1:s.y1,x2:s.x2,y2:s.y2}));document.getElementById('slots').innerHTML=d.slots.length?d.slots.map(s=>`<div class="slot ${s.occupied?'busy':'free'}"><span>PLACE ${s.id}</span><b>${s.occupied?'Occupée':'Libre'}</b></div>`).join(''):'<span class="hint">Aucune place configurée. Démarrez la vidéo puis dessinez les rectangles sur l’image.</span>';document.getElementById('events').innerHTML=d.events.length?d.events.map(e=>`<div class="event"><time>${e.time}</time><div><b>${e.kind}</b><small>${e.detail}</small></div></div>`).join(''):'<span class="hint">Les événements de suivi apparaîtront ici.</span>'}catch(e){}}
setInterval(refresh,1000);refresh();
</script></body></html>'''
