// SPDX-License-Identifier: Apache-2.0
#include "yolo_runtime/advanced_nms.hpp"
#include "yolo_runtime/output_adapter.hpp"
#include "yolo_runtime/scheduler.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>
struct Exec : yolo::BatchExecutor { std::vector<yolo::ScheduleResult> execute(const std::vector<yolo::ScheduleRequest>& r) override { std::vector<yolo::ScheduleResult> o; for(auto&q:r)o.push_back({q.id,q.payload}); return o; } };
int main(){using clock=std::chrono::steady_clock; std::vector<yolo::Detection> c;for(int i=0;i<1000;++i)c.push_back(yolo::Detection{yolo::Box{float(i%100),float(i%80),float(i%100+20),float(i%80+20),.8F-(i%100)*.001F,i%3}});for(int i=0;i<3;++i)(void)yolo::advanced_nms(c,{});auto t=clock::now();auto out=yolo::advanced_nms(c,{});auto ms=std::chrono::duration<double,std::milli>(clock::now()-t).count();Exec e;yolo::MicroBatchScheduler s(128,8,std::chrono::milliseconds(1),e);auto dl=clock::now()+std::chrono::seconds(1);std::vector<std::future<yolo::ScheduleResult>> futures;for(int i=0;i<64;++i)futures.push_back(s.submit({static_cast<unsigned>(i),i,dl}));for(auto&f:futures)f.get();auto st=s.stats();s.shutdown();std::cout<<std::fixed<<std::setprecision(6)<<"synthetic_stage4 nms_candidates=1000 nms_outputs="<<out.size()<<" nms_ms="<<ms<<" scheduler_requests="<<st.completed<<" scheduler_batches="<<st.batches<<" scheduler_mean_queue_ms="<<st.mean_queue_ms<<" gpu_verified=false\n";}
