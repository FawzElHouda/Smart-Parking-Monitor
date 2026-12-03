"""Small, clearly simulated parking sequence for exercising the dashboard UI."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT, FPS = 960, 540, 10
PHASE_SECONDS = 3
PHASES = [
    {"occupied": [], "entered": 0, "exited": 0},
    {"occupied": ["1"], "entered": 1, "exited": 0},
    {"occupied": ["1", "3"], "entered": 2, "exited": 0},
    {"occupied": ["3"], "entered": 2, "exited": 1},
    {"occupied": ["2", "3", "5"], "entered": 4, "exited": 1},
    {"occupied": ["2", "5"], "entered": 4, "exited": 2},
    {"occupied": ["2", "4", "5", "6"], "entered": 6, "exited": 2},
    {"occupied": ["4", "5", "6"], "entered": 6, "exited": 3},
    {"occupied": [], "entered": 6, "exited": 6},
]
DEMO_SLOTS = [
    {"id": "1", "x1": .10, "y1": .20, "x2": .34, "y2": .47},
    {"id": "2", "x1": .38, "y1": .20, "x2": .62, "y2": .47},
    {"id": "3", "x1": .66, "y1": .20, "x2": .90, "y2": .47},
    {"id": "4", "x1": .10, "y1": .58, "x2": .34, "y2": .85},
    {"id": "5", "x1": .38, "y1": .58, "x2": .62, "y2": .85},
    {"id": "6", "x1": .66, "y1": .58, "x2": .90, "y2": .85},
]
DEMO_LENGTH = len(PHASES) * PHASE_SECONDS


def phase_at(seconds: float) -> int:
    return min(int(seconds // PHASE_SECONDS), len(PHASES) - 1)


def _car(frame: np.ndarray, center: tuple[int, int], color: tuple[int, int, int], car_id: str) -> None:
    x, y = center
    # A stylized top-down vehicle makes the occupied/free changes easy to see.
    cv2.ellipse(frame, (x, y), (54, 31), 0, 0, 360, color, -1, cv2.LINE_AA)
    cv2.rectangle(frame, (x - 50, y - 28), (x + 50, y + 28), color, -1)
    cv2.rectangle(frame, (x - 23, y - 22), (x + 26, y + 22), (81, 118, 145), -1)
    cv2.line(frame, (x + 2, y - 22), (x + 2, y + 22), (195, 214, 225), 2)
    for dy in (-24, 24):
        cv2.rectangle(frame, (x - 39, y + dy - 5), (x - 20, y + dy + 5), (23, 28, 34), -1)
        cv2.rectangle(frame, (x + 20, y + dy - 5), (x + 39, y + dy + 5), (23, 28, 34), -1)
    cv2.circle(frame, (x + 47, y - 14), 4, (220, 238, 250), -1)
    cv2.circle(frame, (x + 47, y + 14), 4, (220, 238, 250), -1)
    cv2.putText(frame, car_id, (x - 20, y + 5), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 255), 1, cv2.LINE_AA)


def render_frame(frame_number: int) -> np.ndarray:
    seconds = frame_number / FPS
    phase_index = phase_at(seconds)
    phase = PHASES[phase_index]
    frame = np.full((HEIGHT, WIDTH, 3), (51, 59, 67), dtype=np.uint8)
    # A center aisle and repeated bay markings communicate a small parking lot.
    cv2.rectangle(frame, (0, 249), (WIDTH, 292), (39, 45, 52), -1)
    cv2.line(frame, (0, 270), (WIDTH, 270), (160, 164, 165), 2, cv2.LINE_AA)
    cv2.putText(frame, "PARKING LOT  /  DEMO SCENARIO", (28, 35), cv2.FONT_HERSHEY_SIMPLEX, .72, (242, 246, 250), 2, cv2.LINE_AA)
    cv2.putText(frame, "SIMULATED DATA - NOT LIVE YOLO DETECTIONS", (28, 64), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 207, 115), 1, cv2.LINE_AA)
    occupied = set(phase["occupied"])
    centers: dict[str, tuple[int, int]] = {}
    for slot in DEMO_SLOTS:
        sid = slot["id"]
        x1, y1 = int(slot["x1"] * WIDTH), int(slot["y1"] * HEIGHT)
        x2, y2 = int(slot["x2"] * WIDTH), int(slot["y2"] * HEIGHT)
        color = (61, 93, 232) if sid in occupied else (75, 188, 112)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
        label = f"SPACE {sid}  {'OCCUPIED' if sid in occupied else 'FREE'}"
        cv2.putText(frame, label, (x1 + 8, y1 + 22), cv2.FONT_HERSHEY_SIMPLEX, .43, (250, 250, 250), 1, cv2.LINE_AA)
        centers[sid] = ((x1 + x2) // 2, (y1 + y2) // 2 + 15)
    colors = [(49, 145, 216), (192, 103, 68), (72, 167, 129), (182, 142, 53), (129, 93, 190), (73, 170, 184)]
    for ix, sid in enumerate(phase["occupied"]):
        _car(frame, centers[sid], colors[int(sid) - 1], f"CAR-{sid}")
    free_count = len(DEMO_SLOTS) - len(occupied)
    y = 325
    cv2.putText(frame, f"OCCUPIED  {len(occupied)}", (45, y), cv2.FONT_HERSHEY_SIMPLEX, .66, (105, 112, 250), 2, cv2.LINE_AA)
    cv2.putText(frame, f"FREE  {free_count}", (360, y), cv2.FONT_HERSHEY_SIMPLEX, .66, (100, 220, 143), 2, cv2.LINE_AA)
    cv2.putText(frame, f"ENTRIES  {phase['entered']}     EXITS  {phase['exited']}", (45, 390), cv2.FONT_HERSHEY_SIMPLEX, .72, (239, 244, 250), 2, cv2.LINE_AA)
    progress = int((seconds % PHASE_SECONDS) / PHASE_SECONDS * 850)
    cv2.rectangle(frame, (40, 484), (900, 496), (76, 87, 101), -1)
    cv2.rectangle(frame, (40, 484), (40 + progress, 496), (73, 202, 206), -1)
    cv2.putText(frame, f"DEMO TIMELINE  {seconds:04.1f}s / {DEMO_LENGTH}s", (40, 525), cv2.FONT_HERSHEY_SIMPLEX, .45, (205, 216, 225), 1, cv2.LINE_AA)
    return frame


def build_video(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError("Could not create demo video with this OpenCV installation")
    for frame_number in range(DEMO_LENGTH * FPS):
        writer.write(render_frame(frame_number))
    writer.release()
