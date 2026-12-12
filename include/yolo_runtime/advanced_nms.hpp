// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "yolo_runtime/postprocess.hpp"
#include <cstddef>
#include <vector>
namespace yolo {
enum class NmsMode { HARD, SOFT_LINEAR, SOFT_GAUSSIAN };
struct NmsOptions { NmsMode mode{NmsMode::HARD}; bool class_aware{true}; std::size_t pre_nms_top_k{0}; std::size_t max_detections{0}; float iou_threshold{0.45F}; float soft_sigma{0.5F}; float score_threshold{0.001F}; };
std::vector<Detection> advanced_nms(std::vector<Detection> candidates, const NmsOptions& options);
}
