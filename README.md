# YOLO Inference Runtime Framework

YOLO 推理运行时框架

An independent, testable C++17 and Python foundation for YOLO inference runtime engineering: one detection-output contract, defensive decode/NMS, CPU reference behavior, an optional CUDA kernel, and reproducible benchmark reports.

## Scope

- No training, fine-tuning, model downloads, or bundled NVIDIA SDKs.
- CPU reference implementation is the correctness oracle.
- CUDA/TensorRT/DeepStream integrations are optional and are only reported as verified when the local toolchain exists.

## Layout

`include/yolo_runtime/` and `src/` contain the C++17 API and CPU implementation. `cuda/` contains an optional CUDA decode kernel. `python/yolo_bench.py` generates synthetic tensors, runs the reference pipeline, and writes JSON/CSV/Markdown reports. `tests/` contains deterministic edge-case tests.

## Architecture

```text
YOLO output [B,N,5+C] -> validation -> xywh/score/class decode
                                      |                  |
                                      v                  v
                             C++ CPU reference      optional CUDA decode
                                      |                  |
                                      +--> class-aware NMS --> detections
                                                           |
                                      benchmark -> JSON/CSV/Markdown reports
```

The three engineering contributions are: (1) a defensive, format-normalized post-processing contract; (2) an optional CUDA decode path with explicit buffer boundaries; and (3) reproducible CPU benchmarking and cross-language differential validation. TensorRT and DeepStream are integration targets, not bundled implementations.

Stage 4 adds three independent deployment components:

- **Multi-format output adapter:** explicit YOLOv5 `[B,N,5+C]`, YOLOv8 `[B,4+C,N]`/`[B,N,4+C]`, and configured end-to-end field mappings, all normalized to the existing contract. Shapes are never guessed.
- **Advanced NMS engine:** pre-NMS Top-K, class-aware or class-agnostic hard NMS, linear/Gaussian Soft-NMS, score thresholding, deterministic ordering, and max detections.
- **Bounded micro-batch scheduler:** FIFO bounded queue, batch size/wait limits, deadlines, overload rejection, executor isolation, graceful shutdown, and scheduling statistics. Its fake executor tests scheduling only; it is not model inference.

## C++ API

```cpp
#include "yolo_runtime/postprocess.hpp"
yolo::DecodeConfig cfg{80, 0.25F, 0.45F};
auto detections = yolo::decode_and_nms(rows, batch, boxes, cfg);
```

Rows use `[cx, cy, width, height, objectness, class_0, ...]`. Invalid values are rejected, NMS is class-aware, and output is deterministic for equal scores.

The stage-4 APIs are `adapt_output(...)`, `advanced_nms(...)`, and `MicroBatchScheduler`. They are independent of TensorRT and DeepStream and can be tested with synthetic tensors or a deterministic fake executor.

## Quick start

```bash
python python/yolo_bench.py --batches 1,4 --boxes 100,1000 --warmup 3 --iterations 20 --out reports/synthetic
python -m unittest discover -s tests -v
```

The C++ differential test requires the built dump executable:

```bash
YOLO_DIFFERENTIAL_BIN=build/yolo_differential_dump python -m unittest tests.test_differential -v
```

On a machine with CMake and a C++ compiler:

```bash
cmake -S . -B build -DYOLO_BUILD_CUDA=OFF
cmake --build build --config Release
ctest --test-dir build --output-on-failure
```

CUDA is opt-in: `-DYOLO_BUILD_CUDA=ON`. TensorRT and DeepStream are intentionally not vendored; future adapters must consume their installed headers/libraries.

## CPU benchmark

```bash
python python/yolo_bench.py --batches 1,4 --boxes 100,1000 --warmup 3 --iterations 20 --out reports/python-cpu
build/yolo_cpu_benchmark 1 100 3 20
build/yolo_cpu_benchmark 4 1000 3 20
```

These are synthetic tensor CPU post-processing measurements only. They are not end-to-end detection, CUDA, TensorRT, or DeepStream results. The current WSL2 reference run produced:

Stage-4 benchmark command:

```bash
build/yolo_stage4_benchmark
```

It reports synthetic NMS latency and scheduler request/batch statistics; scheduler throughput is not model FPS.

| Backend | Batch/boxes | Mean ms | P50 ms | P95/P99 ms | FPS |
|---|---:|---:|---:|---:|---:|
| C++ CPU | 1/100 | 0.088429 | 0.086021 | 0.096705 | 11308.53 |
| C++ CPU | 4/1000 | 4.207151 | 4.070184 | 4.813553 | 237.69 |
| Python CPU | 1/100 | 1.383529 | 1.382933 | 1.450690 | 722.79 |
| Python CPU | 4/1000 | 58.294576 | 57.447339 | 63.295898 | 17.15 |

## Status

CPU synthetic tests, the C++17 build, and fixed-seed C++/Python differential tests are verified milestones. In the current WSL2 run, C++ and Python preserved the same detections (49 for batch 1/100 boxes and 196 for batch 4/1000 boxes). CUDA, TensorRT, and DeepStream results remain environment-dependent and are not claimed until executed on a compatible host.

The external build directory used for validation was `/mnt/d/shixi/yolo/yodi-build`; generated build files are not part of this source tree.

## License

Personal framework code is Apache-2.0; see `LICENSE`. NVIDIA upstream-derived code remains in the original repository and is not copied into this project. See `NOTICE` and `THIRD_PARTY_NOTICES.md` before redistribution.
