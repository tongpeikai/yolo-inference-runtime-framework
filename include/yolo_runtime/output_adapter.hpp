// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "yolo_runtime/postprocess.hpp"
#include <cstddef>
#include <vector>

namespace yolo {
enum class OutputFormat { V5_BN5C, V8_B4CN, V8_BN4C, END_TO_END };
struct EndToEndFields { std::size_t x1, y1, x2, y2, score, class_id; };
struct OutputSpec { OutputFormat format; int classes; EndToEndFields fields{}; };
struct AdaptedOutput { std::vector<float> rows; std::size_t batch{}, boxes{}; int classes{}; };

// Converts an explicitly declared model output to [B,N,5+C]. No shape guessing is performed.
AdaptedOutput adapt_output(const float* data, std::size_t batch, std::size_t dim1, std::size_t dim2, const OutputSpec& spec);
}
