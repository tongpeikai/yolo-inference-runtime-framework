// SPDX-License-Identifier: Apache-2.0
#include "yolo_runtime/postprocess.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace yolo {
namespace {
bool finite_box(const Box& b, float limit) {
  return std::isfinite(b.x1) && std::isfinite(b.y1) && std::isfinite(b.x2) && std::isfinite(b.y2) &&
         std::isfinite(b.score) && b.score >= 0.0F && b.score <= 1.0F &&
         std::abs(b.x1) <= limit && std::abs(b.y1) <= limit && std::abs(b.x2) <= limit && std::abs(b.y2) <= limit;
}
}

float iou(const Box& a, const Box& b) {
  const double ix = std::max(0.0, static_cast<double>(std::min(a.x2, b.x2)) - std::max(a.x1, b.x1));
  const double iy = std::max(0.0, static_cast<double>(std::min(a.y2, b.y2)) - std::max(a.y1, b.y1));
  const double inter = ix * iy;
  const double aa = std::max(0.0, static_cast<double>(a.x2-a.x1)) * std::max(0.0, static_cast<double>(a.y2-a.y1));
  const double ab = std::max(0.0, static_cast<double>(b.x2-b.x1)) * std::max(0.0, static_cast<double>(b.y2-b.y1));
  const double denom = aa + ab - inter;
  return denom > 0.0 ? static_cast<float>(inter / denom) : 0.0F;
}

std::vector<Detection> decode_and_nms(const float* rows, std::size_t batch, std::size_t boxes, const DecodeConfig& cfg) {
  std::vector<Detection> out;
  if (!rows || batch == 0 || boxes == 0 || cfg.classes <= 0 || !std::isfinite(cfg.confidence_threshold) ||
      !std::isfinite(cfg.iou_threshold) || cfg.confidence_threshold < 0.0F || cfg.iou_threshold < 0.0F) return out;
  const std::size_t stride = static_cast<std::size_t>(5 + cfg.classes);
  for (std::size_t b = 0; b < batch; ++b) {
    std::vector<Detection> candidates;
    for (std::size_t n = 0; n < boxes; ++n) {
      const float* r = rows + (b * boxes + n) * stride;
      const float objectness = r[4];
      if (!std::isfinite(objectness) || objectness <= 0.0F) continue;
      int cls = 0; float best = r[5];
      for (int c = 1; c < cfg.classes; ++c) if (r[5+c] > best) { best = r[5+c]; cls = c; }
      const float score = objectness * best;
      if (!std::isfinite(score) || score < cfg.confidence_threshold) continue;
      Box box{r[0]-r[2]*0.5F, r[1]-r[3]*0.5F, r[0]+r[2]*0.5F, r[1]+r[3]*0.5F, score, cls};
      if (box.x2 <= box.x1 || box.y2 <= box.y1 || !finite_box(box, cfg.max_coordinate)) continue;
      candidates.push_back({box});
    }
    // Stable ordering makes equal-score suppression deterministic and matches the reference protocol.
    std::stable_sort(candidates.begin(), candidates.end(), [](const Detection& a, const Detection& b){ return a.box.score > b.box.score; });
    std::vector<bool> suppressed(candidates.size(), false);
    for (std::size_t i=0; i<candidates.size(); ++i) {
      if (suppressed[i]) continue;
      out.push_back(candidates[i]);
      for (std::size_t j=i+1; j<candidates.size(); ++j)
        if (!suppressed[j] && candidates[i].box.class_id == candidates[j].box.class_id && iou(candidates[i].box, candidates[j].box) > cfg.iou_threshold) suppressed[j] = true;
    }
  }
  return out;
}
}
