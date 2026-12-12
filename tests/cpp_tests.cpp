// SPDX-License-Identifier: Apache-2.0
#include "yolo_runtime/postprocess.hpp"
#include <cassert>
#include <cmath>
#include <limits>
#include <vector>
int main() {
  yolo::DecodeConfig c{2, 0.25F, 0.5F};
  std::vector<float> x = {10,10,4,4,0.9F,0.9F,0.1F, 10.2F,10.1F,4,4,0.8F,0.8F,0.2F, 30,30,2,2,0.9F,0.1F,0.9F, std::numeric_limits<float>::quiet_NaN(),0,1,1,0.9F,1,0};
  auto d = yolo::decode_and_nms(x.data(), 1, 4, c);
  assert(d.size() == 2); assert(d[0].box.class_id == 0); assert(d[1].box.class_id == 1);
  assert(std::abs(d[0].box.x1 - 8.0F) < 1e-6F && std::abs(d[0].box.y2 - 12.0F) < 1e-6F);
  std::vector<float> two_batches = x;
  two_batches.insert(two_batches.end(), x.begin(), x.end());
  auto multi_batch = yolo::decode_and_nms(two_batches.data(), 2, 4, c);
  assert(multi_batch.size() == 4);
  assert(yolo::iou(d[0].box, d[0].box) > 0.99F);
  assert(yolo::decode_and_nms(nullptr, 1, 1, c).empty());
  assert(yolo::decode_and_nms(x.data(), 0, 4, c).empty());
  assert(yolo::decode_and_nms(x.data(), 1, 4, yolo::DecodeConfig{2, -1.0F, 0.5F}).empty());
  assert(yolo::decode_and_nms(x.data(), 1, 4, yolo::DecodeConfig{2, 0.25F, std::numeric_limits<float>::infinity()}).empty());
  std::vector<float> bad = x; bad[0] = std::numeric_limits<float>::infinity();
  assert(yolo::decode_and_nms(bad.data(), 1, 4, c).size() == 2);
  std::vector<float> huge = x; huge[0] = 2.0e6F;
  assert(yolo::decode_and_nms(huge.data(), 1, 4, c).size() == 2);
  return 0;
}
