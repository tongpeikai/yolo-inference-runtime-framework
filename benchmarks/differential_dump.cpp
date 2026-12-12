// SPDX-License-Identifier: Apache-2.0
#include "yolo_runtime/postprocess.hpp"
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

static uint32_t next_u32(uint32_t& state) { state = state * 1664525u + 1013904223u; return state; }
static float next_float(uint32_t& state, float lo, float hi) {
  return lo + (hi-lo) * (static_cast<float>(next_u32(state) & 0xffffu) / 65535.0F);
}

int main() {
  uint32_t seed = 0x5EED1234u;
  std::cout << std::setprecision(9);
  for (int case_id=0; case_id<6; ++case_id) {
    const int batch = 1 + (case_id % 3), boxes = 7 + case_id * 5, classes = 2 + (case_id % 4);
    yolo::DecodeConfig cfg{classes, 0.20F + 0.05F*(case_id%3), 0.35F + 0.05F*(case_id%2)};
    std::vector<float> rows(static_cast<std::size_t>(batch)*boxes*(5+classes));
    for (float& value : rows) value = next_float(seed, -2.0F, 102.0F);
    for (int b=0; b<batch; ++b) for (int n=0; n<boxes; ++n) {
      float* r = rows.data() + (static_cast<std::size_t>(b)*boxes+n)*(5+classes);
      r[0]=next_float(seed, 0.0F, 100.0F); r[1]=next_float(seed, 0.0F, 100.0F);
      r[2]=next_float(seed, 0.1F, 30.0F); r[3]=next_float(seed, 0.1F, 30.0F); r[4]=next_float(seed, 0.0F, 1.0F);
      for (int c=0; c<classes; ++c) r[5+c]=next_float(seed, 0.0F, 1.0F);
    }
    const auto detections=yolo::decode_and_nms(rows.data(),batch,boxes,cfg);
    std::cout << "CASE\t" << case_id << '\t' << batch << '\t' << boxes << '\t' << classes << '\t' << cfg.confidence_threshold << '\t' << cfg.iou_threshold << '\n';
    for (int b=0; b<batch; ++b) for (int n=0; n<boxes; ++n) {
      const float* r=rows.data()+(static_cast<std::size_t>(b)*boxes+n)*(5+classes);
      std::cout << "ROW\t" << case_id; for (int k=0;k<5+classes;++k) std::cout << '\t' << r[k]; std::cout << '\n';
    }
    for (const auto& d : detections) std::cout << "DET\t" << case_id << '\t' << d.box.x1 << '\t' << d.box.y1 << '\t' << d.box.x2 << '\t' << d.box.y2 << '\t' << d.box.score << '\t' << d.box.class_id << '\n';
  }
}
