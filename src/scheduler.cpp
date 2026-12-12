// SPDX-License-Identifier: Apache-2.0
#include "yolo_runtime/scheduler.hpp"
#include <algorithm>
namespace yolo {
MicroBatchScheduler::MicroBatchScheduler(std::size_t q,std::size_t b,std::chrono::milliseconds w,BatchExecutor&e):max_queue_(q),max_batch_(b),max_wait_(w),executor_(e){if(!q||!b||w.count()<0)throw std::invalid_argument("scheduler: invalid limits");worker_=std::thread(&MicroBatchScheduler::run,this);}
MicroBatchScheduler::~MicroBatchScheduler(){shutdown();}
std::future<ScheduleResult> MicroBatchScheduler::submit(ScheduleRequest r){auto item=std::make_unique<Item>();item->request=r;item->enqueued=std::chrono::steady_clock::now();auto f=item->promise.get_future();std::lock_guard<std::mutex> lock(mutex_);if(stopping_||queue_.size()>=max_queue_){++stats_.rejected;throw std::runtime_error("scheduler: queue full or stopped");}queue_.push_back(std::move(item));++stats_.submitted;cv_.notify_one();return f;}
void MicroBatchScheduler::shutdown(){ {std::lock_guard<std::mutex> lock(mutex_);if(stopping_)return;stopping_=true;}cv_.notify_all();if(worker_.joinable())worker_.join(); }
SchedulerStats MicroBatchScheduler::stats()const{std::lock_guard<std::mutex> lock(mutex_);return stats_;}
void MicroBatchScheduler::run(){for(;;){std::vector<std::unique_ptr<Item>> items;{std::unique_lock<std::mutex> lock(mutex_);cv_.wait(lock,[&]{return stopping_||!queue_.empty();});if(stopping_&&queue_.empty())return;const auto until=std::chrono::steady_clock::now()+max_wait_;while(queue_.size()<max_batch_&&!stopping_&&cv_.wait_until(lock,until)!=std::cv_status::timeout){}while(!queue_.empty()&&items.size()<max_batch_){items.push_back(std::move(queue_.front()));queue_.pop_front();}++stats_.batches;}
 std::vector<ScheduleRequest> req;for(auto&i:items)req.push_back(i->request);std::vector<ScheduleResult> results;try{results=executor_.execute(req);if(results.size()!=items.size())throw std::runtime_error("executor returned wrong result count");for(std::size_t i=0;i<items.size();++i)if(results[i].id!=items[i]->request.id)throw std::runtime_error("executor returned mismatched request id");}catch(...){std::lock_guard<std::mutex> lock(mutex_);for(auto&i:items){++stats_.failed;i->promise.set_exception(std::current_exception());}continue;}
 std::lock_guard<std::mutex> lock(mutex_);for(std::size_t i=0;i<items.size();++i){const auto now=std::chrono::steady_clock::now();if(now>items[i]->request.deadline){++stats_.timed_out;items[i]->promise.set_exception(std::make_exception_ptr(std::runtime_error("scheduler: deadline exceeded")));continue;}const double qms=std::chrono::duration<double,std::milli>(now-items[i]->enqueued).count();stats_.mean_queue_ms=(stats_.mean_queue_ms*stats_.completed+qms)/(stats_.completed+1);++stats_.completed;items[i]->promise.set_value(results[i]);}}
}
}
