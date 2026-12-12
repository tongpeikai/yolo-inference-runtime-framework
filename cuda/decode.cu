// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>

// Optional first-stage kernel: decode xywh/objectness/class scores into xyxy/confidence.
// NMS remains a separate stage so callers can choose class-aware or class-agnostic policy.
__global__ void yolo_decode_xywh(const float* input, float* output, int rows, int classes, float threshold) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows) return;
  const float* r = input + i * (5 + classes);
  float best = r[5]; int cls = 0;
  for (int c = 1; c < classes; ++c) if (r[5+c] > best) { best = r[5+c]; cls = c; }
  const float score = r[4] * best;
  float* o = output + i * 6;
  o[0] = r[0] - r[2] * 0.5F; o[1] = r[1] - r[3] * 0.5F;
  o[2] = r[0] + r[2] * 0.5F; o[3] = r[1] + r[3] * 0.5F;
  o[4] = score; o[5] = score >= threshold ? static_cast<float>(cls) : -1.0F;
}
