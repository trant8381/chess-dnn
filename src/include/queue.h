#pragma once

#include <algorithm>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

// Many game threads submit requests; one predictor claims batches in FIFO
// order. After close(), accepted requests remain available to drain.
template <class T> class Queue {
public:
  using Clock = std::chrono::steady_clock;
  using Duration = Clock::duration;
  struct DepthSample {
    Clock::time_point time;
    size_t depth;
  };

  void push(T item, Clock::time_point *entered = nullptr) {
    {
      std::lock_guard lock(mutex_);
      if (closed_)
        throw std::logic_error("Cannot enqueue on a stopped predictor");
      reserveDepthSample();
      const auto now = Clock::now();
      items_.emplace_back(now, std::move(item));
      if (entered)
        *entered = now;
      if (traceDepth_)
        depth_.push_back({now, items_.size()});
    }
    ready_.notify_one();
  }

  // Do not block indefinitely when GPU work is outstanding: a game may need
  // the current batch's result before it can submit anything else.
  Duration take(std::vector<T> &out, size_t cap, Duration settle,
                bool waitForFirst, bool roundDown = false,
                Clock::time_point *claimed = nullptr) {
    std::unique_lock lock(mutex_);
    if (waitForFirst)
      ready_.wait(lock, [&] { return closed_ || !items_.empty(); });
    const auto start = std::chrono::steady_clock::now();
    // The serial reference batches from the start of each collection;
    // the pipeline bounds the oldest request's coalescing delay.
    const auto deadline =
        (roundDown || items_.empty() ? start : items_.front().first) + settle;
    ready_.wait_until(lock, deadline,
                      [&] { return closed_ || items_.size() >= cap; });
    size_t count = std::min(cap, items_.size());
    if (roundDown && !closed_)
      count = std::bit_floor(count);
    out.reserve(count);
    if (count)
      reserveDepthSample();
    for (size_t i = 0; i < count; ++i) {
      out.push_back(std::move(items_.front().second));
      items_.pop_front();
    }
    const auto now = Clock::now();
    if (count) {
      if (claimed)
        *claimed = now;
      if (traceDepth_)
        depth_.push_back({now, items_.size()});
    }
    return now - start;
  }

  void enableDepthTrace() {
    std::lock_guard lock(mutex_);
    depth_.reserve(65536);
    depth_.push_back({Clock::now(), items_.size()});
    traceDepth_ = true;
  }

  std::vector<DepthSample> depthTrace() const {
    std::lock_guard lock(mutex_);
    return depth_;
  }

  size_t size() const {
    std::lock_guard lock(mutex_);
    return items_.size();
  }

  void close() {
    {
      std::lock_guard lock(mutex_);
      closed_ = true;
    }
    ready_.notify_all();
  }

private:
  void reserveDepthSample() {
    if (traceDepth_ && depth_.size() == depth_.capacity())
      depth_.reserve(depth_.size() * 2);
  }

  mutable std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<std::pair<std::chrono::steady_clock::time_point, T>> items_;
  bool closed_ = false;
  bool traceDepth_ = false;
  std::vector<DepthSample> depth_;
};
