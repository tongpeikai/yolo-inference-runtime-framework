// SPDX-License-Identifier: Apache-2.0
#include "yolo_runtime/advanced_nms.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace yolo {
std::vector<Detection> advanced_nms(std::vector<Detection> c, const NmsOptions& o) {
  if(o.iou_threshold<0||o.iou_threshold>1||o.soft_sigma<=0||o.score_threshold<0) throw std::invalid_argument("nms: invalid options");
  c.erase(std::remove_if(c.begin(), c.end(), [](const Detection& d) {
    const auto& b = d.box;
    return !std::isfinite(b.x1) || !std::isfinite(b.y1) || !std::isfinite(b.x2) ||
           !std::isfinite(b.y2) || !std::isfinite(b.score) || b.score < 0.0F ||
           b.x2 <= b.x1 || b.y2 <= b.y1 || b.class_id < 0;
  }), c.end());
  std::stable_sort(c.begin(),c.end(),[](const Detection&a,const Detection&b){return a.box.score>b.box.score;});
  if(o.pre_nms_top_k && c.size()>o.pre_nms_top_k)c.resize(o.pre_nms_top_k);
  std::vector<Detection> out;
  while(!c.empty()) {
    std::stable_sort(c.begin(),c.end(),[](const Detection&a,const Detection&b){return a.box.score>b.box.score;});
    Detection best=c.front(); c.erase(c.begin()); if(best.box.score<o.score_threshold) break; out.push_back(best);
    for(auto it=c.begin();it!=c.end();) {
      if(o.class_aware&&it->box.class_id!=best.box.class_id){++it;continue;}
      const float overlap=iou(best.box,it->box);
      if(o.mode==NmsMode::HARD) { if(overlap>o.iou_threshold) it=c.erase(it); else ++it; }
      else { const float decay=o.mode==NmsMode::SOFT_LINEAR?(overlap>o.iou_threshold?1.0F-overlap:1.0F):std::exp(-(overlap*overlap)/o.soft_sigma); it->box.score*=decay; if(it->box.score<o.score_threshold)it=c.erase(it); else ++it; }
    }
    if(o.max_detections && out.size()>=o.max_detections) break;
  }
  return out;
}
}
