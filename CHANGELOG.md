# Changelog

## 0.1.0 - 2026-12-12

- Added defensive CPU decode and class-aware NMS reference implementation.
- Added optional CUDA decode kernel with explicit no-claim status until compiled on a CUDA host.
- Added synthetic warmup/latency/FPS JSON, CSV, and Markdown benchmark CLI.
- Added deterministic boundary tests and CMake/CI scaffolding.
- Added fixed-seed, box-level C++/Python differential validation across batch, class, and candidate-count variations.
- Added a C++ CPU benchmark executable, CMake install rules, and GPU-independent CI coverage.
