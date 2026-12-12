# YOLO Inference Runtime Framework — Test Report

Date: 2026-12-12

## Verified

- Python 3.13.15 available.
- 3/3 deterministic reference tests passed.
- Synthetic benchmark completed for batch sizes 1 and 4, with 100 and 1000 candidate boxes.
- Warmup was executed before measurements.
- JSON, CSV, and Markdown reports were generated under `reports/`.
- C++17/GCC 13.3 build completed with Ninja in external directory `/mnt/d/shixi/yolo/yodi-build`.
- CTest passed: 1/1 test.
- C++ boundary coverage includes multi-batch, xywh-to-xyxy, class-aware NMS, empty input, invalid thresholds, NaN/Inf, oversized coordinates, and boundary values.
- C++ and Python synthetic protocols agree on detection counts: 49 for batch 1/100 boxes and 196 for batch 4/1000 boxes.
- Fixed-seed differential validation passed across 6 cases, comparing final output count, box coordinates, confidence, and class ID with an absolute tolerance of `2e-5`.
- Stage-4 CTest passed: YOLOv8 channel-first adapter, end-to-end xyxy normalization, advanced NMS, scheduler batching, deadline timeout, overload rejection, executor failure isolation, and shutdown behavior.
- Scheduler concurrency stress passed: 8 producers submitted 320 requests; accepted/rejected accounting was exact, every accepted Future became ready within 2 seconds and each accepted request completed exactly once. Shutdown during the run, bounded-queue rejection, and recovery after an executor exception were verified with a deterministic Fake Executor.
- Stage-4 synthetic benchmark: 1000 NMS candidates produced 226 outputs in 5.336413 ms; scheduler processed 64 requests in 8 batches with mean queue time 0.166613 ms. These are algorithm/scheduler measurements, not model inference FPS.
- C++ CPU benchmark (20 iterations, 3 warmup): batch 1/100 boxes mean 0.089000 ms, P50 0.087583 ms, P95/P99 0.096462 ms, 11,235.99 FPS; batch 4/1000 boxes mean 4.327657 ms, P50 4.220021 ms, P95/P99 4.752362 ms, 231.07 FPS.
- Python CPU benchmark (20 iterations, 3 warmup): batch 1/100 boxes mean 1.383529 ms, P50 1.382933 ms, P95/P99 1.450690 ms, 722.79 FPS; batch 4/1000 boxes mean 58.294576 ms, P50 57.447339 ms, P95/P99 63.295898 ms, 17.15 FPS.

## Not verified

- C++ build: not run because CMake, MSVC `cl.exe`, g++, clang++, and Ninja are unavailable on this host.
- CUDA build: not run because WSL2 has GPU passthrough but no `nvcc` or `/usr/local/cuda`; Windows `nvcc` 12.8 cannot be used by the WSL build because no host compiler (`cl.exe`) is available in the WSL toolchain.
- TensorRT: `trtexec` is unavailable.
- DeepStream/GStreamer: `gst-launch-1.0` is unavailable.
- GPU timings and GPU memory: no GPU backend was executed; no GPU performance claim is made.
