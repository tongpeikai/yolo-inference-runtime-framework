// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <future>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <vector>
namespace yolo {
struct ScheduleRequest { std::uint64_t id; int payload; std::chrono::steady_clock::time_point deadline; };
struct ScheduleResult { std::uint64_t id; int value; };
class BatchExecutor { public: virtual ~BatchExecutor()=default; virtual std::vector<ScheduleResult> execute(const std::vector<ScheduleRequest>&)=0; };
struct SchedulerStats { std::size_t submitted{}, completed{}, rejected{}, timed_out{}, failed{}, batches{}; double mean_queue_ms{}; };
class MicroBatchScheduler {
 public:
  MicroBatchScheduler(std::size_t max_queue,std::size_t max_batch,std::chrono::milliseconds max_wait,BatchExecutor& executor);
  ~MicroBatchScheduler();
  std::future<ScheduleResult> submit(ScheduleRequest request);
  void shutdown(); SchedulerStats stats() const;
 private:
  struct Item { ScheduleRequest request; std::promise<ScheduleResult> promise; std::chrono::steady_clock::time_point enqueued; };
  void run();
  std::size_t max_queue_,max_batch_; std::chrono::milliseconds max_wait_; BatchExecutor& executor_; mutable std::mutex mutex_; std::condition_variable cv_; std::deque<std::unique_ptr<Item>> queue_; bool stopping_{false}; std::thread worker_; SchedulerStats stats_;
};
}
