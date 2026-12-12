// SPDX-License-Identifier: Apache-2.0
#include "yolo_runtime/output_adapter.hpp"
#include <cmath>
#include <stdexcept>

namespace yolo {
namespace { void check(bool ok, const char* msg) { if (!ok) throw std::invalid_argument(msg); }
void finite(float v, const char* msg) { if (!std::isfinite(v)) throw std::invalid_argument(msg); }
}
AdaptedOutput adapt_output(const float* data, std::size_t batch, std::size_t d1, std::size_t d2, const OutputSpec& s) {
  check(data && batch && d1 && d2 && s.classes > 0, "output adapter: null/empty data or invalid class count");
  const std::size_t c=static_cast<std::size_t>(s.classes), stride=5+c;
  AdaptedOutput out; out.classes=s.classes;
  if (s.format==OutputFormat::V5_BN5C) {
    check(d2==5+c, "YOLOv5 output must be [B,N,5+C]"); out.batch=batch; out.boxes=d1; out.rows.assign(data,data+batch*d1*d2);
    for(float v:out.rows) finite(v,"output adapter: NaN/Inf in YOLOv5 output");
    return out;
  }
  if (s.format==OutputFormat::V8_B4CN || s.format==OutputFormat::V8_BN4C) {
    check((s.format==OutputFormat::V8_B4CN ? d1==4+c : d2==4+c), "YOLOv8 output dimensions do not match declared format");
    out.batch=batch; out.boxes=s.format==OutputFormat::V8_B4CN?d2:d1; out.rows.resize(batch*out.boxes*stride);
    for(std::size_t b=0;b<batch;++b) for(std::size_t n=0;n<out.boxes;++n) {
      float* r=out.rows.data()+(b*out.boxes+n)*stride; const auto at=[&](std::size_t k){return s.format==OutputFormat::V8_B4CN?data[(b*d1+k)*d2+n]:data[(b*d1+n)*d2+k];};
      for(std::size_t k=0;k<4;++k) { r[k]=at(k); finite(r[k],"output adapter: NaN/Inf in YOLOv8 output"); }
      r[4]=1.0F;
      for(std::size_t k=0;k<c;++k) { r[5+k]=at(4+k); finite(r[5+k],"output adapter: NaN/Inf in YOLOv8 output"); }
    }
    return out;
  }
  check(s.format==OutputFormat::END_TO_END, "output adapter: unsupported format");
  const auto f=s.fields; check(f.x1<d2&&f.y1<d2&&f.x2<d2&&f.y2<d2&&f.score<d2&&f.class_id<d2,"end-to-end field index out of range");
  out.batch=batch; out.boxes=d1; out.rows.resize(batch*d1*stride);
  for(std::size_t b=0;b<batch;++b) for(std::size_t n=0;n<d1;++n) {
    const float* in=data+(b*d1+n)*d2; float* r=out.rows.data()+(b*d1+n)*stride;
    const float x1=in[f.x1],y1=in[f.y1],x2=in[f.x2],y2=in[f.y2],score=in[f.score],class_value=in[f.class_id];
    for(float v:{x1,y1,x2,y2,score,class_value}) finite(v,"output adapter: NaN/Inf in end-to-end output");
    const int class_id=static_cast<int>(class_value); check(class_id>=0&&class_id<s.classes&&class_value==static_cast<float>(class_id),"end-to-end class id out of range");
    check(x2>=x1&&y2>=y1,"end-to-end coordinates are not ordered");
    r[0]=(x1+x2)*0.5F; r[1]=(y1+y2)*0.5F; r[2]=x2-x1; r[3]=y2-y1; r[4]=score;
    for(std::size_t k=0;k<c;++k) r[5+k]=(static_cast<int>(k)==class_id)?1.0F:0.0F;
  }
  return out;
}
}
