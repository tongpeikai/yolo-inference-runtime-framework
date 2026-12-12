# Changelog

## 1.1.1 - 2026-12-12

- Renamed the project to **YOLO Inference Runtime Framework** (YOLO 推理运行时框架).
- No algorithm, namespace, or public API behavior was changed.
- Filtered invalid NaN/Inf and non-positive-area candidates before advanced NMS.
- Added Scheduler Executor Request ID matching validation and a regression test.
- Known limitations: Release tests still rely on `assert`; Scheduler checks deadlines after Executor return; CUDA remains static-review-only and ThreadSanitizer cannot run in this WSL2 runtime.

## 0.1.0 - 2026-12-12

- Added defensive CPU decode and class-aware NMS reference implementation.
- Added optional CUDA decode kernel with explicit no-claim status until compiled on a CUDA host.
- Added synthetic warmup/latency/FPS JSON, CSV, and Markdown benchmark CLI.
- Added deterministic boundary tests and CMake/CI scaffolding.
- Added fixed-seed, box-level C++/Python differential validation across batch, class, and candidate-count variations.
- Added a C++ CPU benchmark executable, CMake install rules, and GPU-independent CI coverage.

## 1.1.0 - 2026-12-12

- Added explicit YOLOv5/YOLOv8/end-to-end output adapters.
- Added configurable hard/soft, class-aware/class-agnostic NMS with Top-K and max detections.
- Added bounded asynchronous micro-batch scheduling with deadlines and executor isolation.
- Added stage-4 tests and synthetic scheduler/NMS benchmark.
