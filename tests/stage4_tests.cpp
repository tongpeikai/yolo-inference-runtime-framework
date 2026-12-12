// SPDX-License-Identifier: Apache-2.0
#include "yolo_runtime/advanced_nms.hpp"
#include "yolo_runtime/output_adapter.hpp"
#include "yolo_runtime/scheduler.hpp"
#include <cassert>
#include <atomic>
#include <chrono>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
using namespace std::chrono_literals;
struct FakeExecutor : yolo::BatchExecutor { int calls=0; std::vector<yolo::ScheduleResult> execute(const std::vector<yolo::ScheduleRequest>& r) override { ++calls; std::vector<yolo::ScheduleResult> o; for(auto&x:r)o.push_back({x.id,x.payload*2}); return o; } };
struct SlowExecutor : yolo::BatchExecutor { std::vector<yolo::ScheduleResult> execute(const std::vector<yolo::ScheduleRequest>& r) override { std::this_thread::sleep_for(30ms); std::vector<yolo::ScheduleResult> o; for(auto&x:r)o.push_back({x.id,x.payload}); return o; } };
struct FailingExecutor : yolo::BatchExecutor { std::vector<yolo::ScheduleResult> execute(const std::vector<yolo::ScheduleRequest>&) override { throw std::runtime_error("fake failure"); } };
struct CountingExecutor : yolo::BatchExecutor {
  std::atomic<int> calls{0};
  std::vector<yolo::ScheduleResult> execute(const std::vector<yolo::ScheduleRequest>& r) override {
    ++calls; std::this_thread::sleep_for(1ms); std::vector<yolo::ScheduleResult> out;
    for (const auto& request : r) out.push_back({request.id, request.payload}); return out;
  }
};
struct FailOnceExecutor : yolo::BatchExecutor {
  std::atomic<bool> failed{false};
  std::vector<yolo::ScheduleResult> execute(const std::vector<yolo::ScheduleRequest>& r) override {
    if (!failed.exchange(true)) throw std::runtime_error("one batch failure");
    std::vector<yolo::ScheduleResult> out; for (const auto& request : r) out.push_back({request.id, request.payload}); return out;
  }
};
int main(){
  float v8[]={10,11,20,21,30,31,40,41, 0.8F,0.7F,0.1F,0.8F,0.9F,0.1F};
  auto a=yolo::adapt_output(v8,1,7,2,{yolo::OutputFormat::V8_B4CN,3}); assert(a.boxes==2&&a.rows[0]==10&&a.rows[4]==1&&a.rows[5]==.8F);
  float e2e[]={2,4,12,14,.75F,2}; auto e=yolo::adapt_output(e2e,1,1,6,{yolo::OutputFormat::END_TO_END,3,{0,1,2,3,4,5}}); assert(e.rows[0]==7&&e.rows[1]==9&&e.rows[2]==10&&e.rows[3]==10&&e.rows[4]==.75F&&e.rows[7]==1);
  bool bad=false;try{yolo::adapt_output(v8,1,6,2,{yolo::OutputFormat::V8_B4CN,3});}catch(const std::invalid_argument&){bad=true;}assert(bad);
  yolo::Box x{0,0,10,10,.9F,0}, y{1,1,11,11,.8F,0}, z{1,1,11,11,.8F,1};
  auto hard=yolo::advanced_nms({{x},{y},{z}},{yolo::NmsMode::HARD,true,0,0,.5F});assert(hard.size()==2);
  auto soft=yolo::advanced_nms({{x},{y}},{yolo::NmsMode::SOFT_LINEAR,true,0,0,.5F});assert(soft.size()==2&&soft[1].box.score<.8F);
  auto agnostic=yolo::advanced_nms({{x},{z}},{yolo::NmsMode::HARD,false,0,1,.5F});assert(agnostic.size()==1);
  auto topk=yolo::advanced_nms({{x},{y},{z}},{yolo::NmsMode::HARD,true,1,1,.5F});assert(topk.size()==1);
  FakeExecutor ex; yolo::MicroBatchScheduler s(8,2,10ms,ex); auto dl=std::chrono::steady_clock::now()+1s; auto f1=s.submit({1,3,dl});auto f2=s.submit({2,4,dl});assert(f1.get().value==6&&f2.get().value==8);s.shutdown();assert(s.stats().completed==2&&s.stats().batches>=1);
  FakeExecutor ex2; yolo::MicroBatchScheduler s2(1,1,1ms,ex2); auto old=std::chrono::steady_clock::now()-1ms; auto f=s2.submit({3,1,old});bool timeout=false;try{f.get();}catch(const std::runtime_error&){timeout=true;}assert(timeout);s2.shutdown();assert(s2.stats().timed_out==1);
  SlowExecutor slow; yolo::MicroBatchScheduler full(1,1,100ms,slow); auto far=std::chrono::steady_clock::now()+1s; auto q1=full.submit({4,1,far}); std::this_thread::sleep_for(2ms); bool rejected=false; try{full.submit({5,2,far});full.submit({6,3,far});}catch(const std::runtime_error&){rejected=true;} assert(rejected); q1.get(); full.shutdown(); assert(full.stats().rejected>=1);
  FailingExecutor fail; yolo::MicroBatchScheduler broken(2,2,1ms,fail); auto q=broken.submit({7,1,far}); bool failed=false; try{q.get();}catch(const std::runtime_error&){failed=true;} assert(failed); broken.shutdown(); assert(broken.stats().failed==1);
  auto invalid = yolo::advanced_nms({{{0,0,1,1,std::numeric_limits<float>::quiet_NaN(),0}}, {{0,0,1,1,0.5F,0}}}, {}); assert(invalid.size()==1 && invalid[0].box.score==0.5F);
  CountingExecutor counted; yolo::MicroBatchScheduler concurrent(32,8,2ms,counted); std::mutex futures_mutex; std::vector<std::future<yolo::ScheduleResult>> futures; std::atomic<int> accepted{0}, rejected_count{0}; std::vector<std::thread> producers;
  for(int producer=0;producer<8;++producer) producers.emplace_back([&,producer]{ for(int n=0;n<40;++n){ try { auto future=concurrent.submit({static_cast<std::uint64_t>(producer*1000+n),n,far}); { std::lock_guard<std::mutex> lock(futures_mutex); futures.push_back(std::move(future)); } ++accepted; } catch(const std::runtime_error&) { ++rejected_count; } } });
  for(auto& producer:producers) producer.join(); concurrent.shutdown(); assert(accepted.load()+rejected_count.load()==320); std::unordered_map<std::uint64_t,int> completions; for(auto& future:futures){ assert(future.wait_for(2s)==std::future_status::ready); auto result=future.get(); ++completions[result.id]; } assert(completions.size()==static_cast<std::size_t>(accepted)); for(const auto& entry:completions) assert(entry.second==1); assert(concurrent.stats().rejected==static_cast<std::size_t>(rejected_count));
  FailOnceExecutor fail_once; yolo::MicroBatchScheduler isolated(8,2,1ms,fail_once); auto a1=isolated.submit({100,1,far}); auto a2=isolated.submit({101,2,far}); auto b1=isolated.submit({102,3,far}); auto b2=isolated.submit({103,4,far}); bool first_failed=false; try{a1.get();}catch(const std::runtime_error&){first_failed=true;} try{a2.get();}catch(const std::runtime_error&){first_failed=true;} assert(first_failed); assert(b1.wait_for(2s)==std::future_status::ready&&b2.wait_for(2s)==std::future_status::ready); assert(b1.get().value==3&&b2.get().value==4); isolated.shutdown(); assert(isolated.stats().failed>=1&&isolated.stats().completed>=2);
}
