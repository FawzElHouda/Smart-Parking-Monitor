# Evaluation and observed test results

## Scope

These are prototype smoke-test observations, not a validated accuracy study. No ground-truth labels were prepared, and no precision/recall or occupancy accuracy is claimed.

## Real-video inference smoke test

- **Input:** 12-second, 960 × 540, 12 FPS excerpt sampled from the [Pexels parking-area clip](https://www.pexels.com/video/cars-driving-on-a-parking-area-4337977/).
- **Model/tracker:** pretrained YOLO11n with ByteTrack, using the default vehicle classes and confidence threshold.
- **Observed run:** 665 processed frames; dashboard samples showed approximately 20.6 FPS and 49 ms inference latency.
- **Observed dashboard counters:** 0 entries and 5 exits; 2–3 vehicles were visible in sample updates.
- **Parking places:** none were configured, so this run did not test free/occupied classification.
- **Limit:** the source clip is a moving POV shot, not a fixed overhead camera. It was replayed while the run was observed, so repeated line crossings can inflate the exit count. These counters are not a performance score.

The reproducible 12-second annotated excerpt in `assets/vehicle_tracking_smoke_test.mp4` contains 144 output frames at 12 FPS. `tools/make_tracking_video.py` reported a mean YOLO inference time of 51.3 ms/frame and one right-to-left line crossing in this run. This is a single smoke-test sample, not a statistically meaningful benchmark.

## Additional real-video dashboard run (2026-12-04)

- **Input:** 20-second, 1280 × 720, 24 FPS excerpt from the same [Pexels parking-area clip](https://www.pexels.com/video/cars-driving-on-a-parking-area-4337977/), uploaded through **Ouvrir une vidéo**.
- **Model/tracker:** pretrained YOLO11n with persistent ByteTrack IDs.
- **Observed run:** 1,085 processed frames before stopping playback; a dashboard sample showed 1 visible vehicle, 65 ms inference latency and about 15.4 inference FPS. No processing error was reported.
- **Observed line-crossing counters:** 2 entries and 2 exits. The video input loops at end-of-file, so the same moving POV scene was replayed; these counts are illustrative and can include repeat crossings.
- **Parking places:** none were configured; occupancy stayed at 0%. This run validates vehicle detection/tracking and line events, not free/occupied place transitions.
- **Limit:** the clip is a moving viewpoint rather than fixed surveillance footage, and no manually labelled ground truth was used.

## Dashboard scenario test

The **Run parking demo** button plays a generated 27-second, six-space scenario. It exercises occupied/free cards, occupancy percentage, vehicle count, entry/exit totals, slot indicators, the event log, FPS/latency display and the video panel. During one observed update it showed 2 occupied spaces, 4 free spaces, 4 entries, 2 exits and 33% occupancy. At completion, all six spaces were free, with six simulated entries and six simulated exits.

This dashboard scenario uses scripted state and drawn car illustrations. It does **not** run YOLO or ByteTrack. Its MP4 is `assets/parking_dashboard_demo.mp4`.

## Evaluation still needed for the course submission

Record a fixed-camera parking sequence with cars arriving and leaving. Configure each space on the matching camera view, then compare predicted occupancy and line-crossing counts against manually annotated ground truth. The smoke tests above are not a substitute for that accuracy evaluation. Report results separately for unseen video, and measure accuracy under several lighting and occlusion conditions. The course brief also requires a previously unseen video filmed by the students for the final demonstration.
