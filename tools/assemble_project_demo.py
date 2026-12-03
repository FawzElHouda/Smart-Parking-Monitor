"""Combine the simulated dashboard tour and real tracker smoke test."""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIZE = (960, 540)
OUTPUT = ROOT / "assets" / "project_demonstration.mp4"


def title_card() -> list[np.ndarray]:
    frames = []
    for frame_no in range(24):
        frame = np.full((SIZE[1], SIZE[0], 3), (14, 22, 34), dtype=np.uint8)
        cv2.putText(frame, "SMART PARKING MONITOR", (78, 215), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (240, 246, 252), 2, cv2.LINE_AA)
        cv2.putText(frame, "Dashboard scenario + real YOLO / ByteTrack smoke test", (78, 265), cv2.FONT_HERSHEY_SIMPLEX, .58, (87, 217, 197), 1, cv2.LINE_AA)
        cv2.putText(frame, "The first segment is simulated; the second runs real tracking.", (78, 315), cv2.FONT_HERSHEY_SIMPLEX, .5, (210, 220, 230), 1, cv2.LINE_AA)
        frames.append(frame)
    return frames


def video_frames(path: Path, chapter: str):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open {path}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, SIZE)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (SIZE[0], 32), (15, 22, 33), -1)
        cv2.addWeighted(overlay, .8, frame, .2, 0, frame)
        cv2.putText(frame, chapter, (16, 22), cv2.FONT_HERSHEY_SIMPLEX, .48, (245, 248, 250), 1, cv2.LINE_AA)
        yield frame
    cap.release()


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(OUTPUT), cv2.VideoWriter_fourcc(*"mp4v"), 12, SIZE)
    if not writer.isOpened():
        raise SystemExit(f"Could not create {OUTPUT}")
    sources = [
        title_card(),
        video_frames(ROOT / "assets" / "parking_dashboard_demo.mp4", "PART 1 / SIMULATED DASHBOARD: spaces, occupancy, entries, exits and event log"),
        video_frames(ROOT / "assets" / "vehicle_tracking_smoke_test.mp4", "PART 2 / REAL VIDEO: YOLO11n + ByteTrack detections and track IDs"),
    ]
    for source in sources:
        for frame in source:
            writer.write(frame)
    writer.release()
    print(f"Created {OUTPUT}")


if __name__ == "__main__":
    main()
