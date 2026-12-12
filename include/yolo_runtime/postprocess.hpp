// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace yolo {
struct Box { float x1{}, y1{}, x2{}, y2{}, score{}; int class_id{}; };
struct Detection { Box box; };
struct DecodeConfig { int classes{}; float confidence_threshold{0.25F}; float iou_threshold{0.45F}; float max_coordinate{1.0e6F}; };

// rows are [cx, cy, width, height, objectness, class_0 ... class_(N-1)].
std::vector<Detection> decode_and_nms(const float* rows, std::size_t batch, std::size_t boxes, const DecodeConfig& cfg);
float iou(const Box& a, const Box& b);
}
