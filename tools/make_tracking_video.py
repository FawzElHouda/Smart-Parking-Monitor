"""Render a short YOLO + ByteTrack smoke-test video from an input clip."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=12)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--model", default="yolo11n.pt")
    args = parser.parse_args()

    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise SystemExit(f"Could not open input video: {args.input}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 24
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(960 / src_w, 540 / src_h)
    out_w, out_h = max(2, int(src_w * scale) // 2 * 2), max(2, int(src_h * scale) // 2 * 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (out_w, out_h))
    if not writer.isOpened():
        raise SystemExit(f"Could not create output video: {args.output}")

    model = YOLO(args.model)
    frame_limit = int(args.seconds * src_fps)
    read_every = max(1, round(src_fps / args.fps))
    previous_x: dict[int, float] = {}
    entered = exited = written = 0
    total_inference_seconds = 0.0
    read_index = 0
    try:
        while read_index < frame_limit:
            ok, frame = cap.read()
            if not ok:
                break
            if read_index % read_every:
                read_index += 1
                continue
            frame = cv2.resize(frame, (out_w, out_h))
            inference_start = time.perf_counter()
            result = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=list(VEHICLES), conf=.35, verbose=False)[0]
            inference_ms = (time.perf_counter() - inference_start) * 1000
            total_inference_seconds += inference_ms / 1000
            boxes = result.boxes
            detections = []
            if boxes is not None and boxes.id is not None:
                xyxy = boxes.xyxy.cpu().numpy().astype(int)
                ids = boxes.id.cpu().numpy().astype(int)
                classes = boxes.cls.cpu().numpy().astype(int)
                for (x1, y1, x2, y2), track_id, cls in zip(xyxy, ids, classes):
                    if int(cls) not in VEHICLES:
                        continue
                    cx = (x1 + x2) / (2 * out_w)
                    old_x = previous_x.get(int(track_id))
                    if old_x is not None:
                        if old_x < .5 <= cx:
                            entered += 1
                        elif old_x >= .5 > cx:
                            exited += 1
                    previous_x[int(track_id)] = cx
                    detections.append((x1, y1, x2, y2, int(track_id), int(cls)))

            cv2.line(frame, (out_w // 2, 75), (out_w // 2, out_h - 20), (255, 190, 40), 2)
            for x1, y1, x2, y2, track_id, cls in detections:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 220, 245), 2)
                cv2.putText(frame, f"{VEHICLES[cls]} #{track_id}", (x1, max(22, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, .55, (40, 220, 245), 2, cv2.LINE_AA)
            cv2.rectangle(frame, (0, 0), (out_w, 68), (17, 25, 37), -1)
            cv2.putText(frame, "REAL VIDEO  |  YOLO11n + ByteTrack", (16, 26), cv2.FONT_HERSHEY_SIMPLEX, .62, (235, 242, 249), 2, cv2.LINE_AA)
            cv2.putText(frame, f"Vehicles {len(detections)}   IN {entered}   OUT {exited}   Inference {inference_ms:.0f} ms", (16, 52), cv2.FONT_HERSHEY_SIMPLEX, .48, (83, 224, 196), 1, cv2.LINE_AA)
            writer.write(frame)
            written += 1
            read_index += 1
    finally:
        cap.release()
        writer.release()

    print(f"Output: {args.output}")
    print(f"Frames: {written} at {args.fps} fps")
    print(f"Entry/exit line crossings: {entered}/{exited}")
    print(f"Mean YOLO inference: {total_inference_seconds / max(1, written) * 1000:.1f} ms/frame")


if __name__ == "__main__":
    main()
