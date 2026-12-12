// SPDX-License-Identifier: Apache-2.0
#include "yolo_runtime/postprocess.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

static double percentile(std::vector<double> values, double p) {
  std::sort(values.begin(), values.end());
  const auto index = static_cast<std::size_t>(p * static_cast<double>(values.size()-1));
  return values[index];
}

int main(int argc, char** argv) {
  int batch = argc > 1 ? std::atoi(argv[1]) : 1;
  int boxes = argc > 2 ? std::atoi(argv[2]) : 1000;
  int warmup = argc > 3 ? std::atoi(argv[3]) : 3;
  int iterations = argc > 4 ? std::atoi(argv[4]) : 20;
  if (batch <= 0 || boxes <= 0 || warmup < 0 || iterations <= 0) return 2;
  constexpr int classes = 3;
  std::vector<float> rows(static_cast<std::size_t>(batch) * boxes * (5 + classes));
  for (int b=0; b<batch; ++b) for (int n=0; n<boxes; ++n) {
    float* r = rows.data() + (static_cast<std::size_t>(b)*boxes+n)*(5+classes);
    r[0]=static_cast<float>((n*17)%100); r[1]=static_cast<float>((n*11)%100); r[2]=20; r[3]=18; r[4]=.8F; r[5]=.9F; r[6]=.05F; r[7]=.05F;
  }
  yolo::DecodeConfig config{classes,.25F,.45F};
  for (int i=0; i<warmup; ++i) (void)yolo::decode_and_nms(rows.data(),batch,boxes,config);
  std::vector<double> samples; samples.reserve(iterations); std::size_t detections=0;
  for (int i=0; i<iterations; ++i) {
    const auto start=std::chrono::steady_clock::now();
    detections=yolo::decode_and_nms(rows.data(),batch,boxes,config).size();
    const auto end=std::chrono::steady_clock::now();
    samples.push_back(std::chrono::duration<double,std::milli>(end-start).count());
  }
  const double mean=std::accumulate(samples.begin(),samples.end(),0.0)/samples.size();
  std::cout << std::fixed << std::setprecision(6)
            << "backend=cpp-cpu-reference batch=" << batch << " boxes=" << boxes
            << " detections=" << detections << " warmup=" << warmup << " iterations=" << iterations
            << " mean_ms=" << mean << " p50_ms=" << percentile(samples,.50)
            << " p95_ms=" << percentile(samples,.95) << " p99_ms=" << percentile(samples,.99)
            << " fps=" << (1000.0/mean) << " gpu_verified=false\n";
}
