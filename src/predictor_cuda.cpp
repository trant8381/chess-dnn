#include "create_state.h"
#include "expand_state.cuh"
#include "predictor.h"
#include <ATen/cuda/CUDAGraph.h>
#include <array>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string_view>

namespace {
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
using Requests = std::vector<std::shared_ptr<Request>>;
using namespace std::chrono_literals;
constexpr size_t slotsCount = 2;
constexpr int64_t boardsPerPosition = HISTORY_BOARDS * 14;
constexpr int64_t scalarsPerPosition = INPUT_PLANES - boardsPerPosition;
constexpr int64_t maxCompactWidth = 256;
constexpr auto relaxed = std::memory_order_relaxed;

uint64_t us(Clock::duration duration) {
  return std::chrono::duration_cast<std::chrono::microseconds>(duration)
      .count();
}

uint64_t us(double ms) {
  return static_cast<uint64_t>(std::max(0.0, ms) * 1000);
}

int64_t tick(Time time) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             time.time_since_epoch())
      .count();
}

class Event {
public:
  explicit Event(unsigned flags = cudaEventDefault) {
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&event_, flags));
  }
  ~Event() { (void)cudaEventDestroy(event_); }
  Event(const Event &) = delete;
  Event &operator=(const Event &) = delete;

  void record(cudaStream_t stream) {
    C10_CUDA_CHECK(cudaEventRecord(event_, stream));
  }
  void waitOn(cudaStream_t stream) const {
    C10_CUDA_CHECK(cudaStreamWaitEvent(stream, event_, 0));
  }
  void synchronize() const { C10_CUDA_CHECK(cudaEventSynchronize(event_)); }
  double msSince(const Event &start) const {
    float ms = 0;
    C10_CUDA_CHECK(cudaEventElapsedTime(&ms, start.event_, event_));
    return ms;
  }

private:
  cudaEvent_t event_{};
};

struct BatchTiming {
  Time claimed, packed, uploaded, dispatchStart, dispatchEnd, observed;
  size_t count = 0;
};

struct RequestTiming {
  size_t batch;
  Time enqueued, resolved;
};

class Timeline {
public:
  explicit Timeline(const std::string &prefix) : prefix_(prefix) {
    if (enabled()) {
      batches.reserve(4096);
      requests.reserve(65536);
    }
  }
  bool enabled() const { return !prefix_.empty(); }

  void anchor(cudaStream_t stream) {
    const auto before = Clock::now();
    predictorClockAnchor(stream);
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    anchors_.emplace_back(before, Clock::now());
  }

  void write(const Queue<std::shared_ptr<Request>> &queue) const {
    std::ofstream anchors(prefix_ + ".anchors.csv");
    std::ofstream depths(prefix_ + ".queue.csv");
    std::ofstream batchFile(prefix_ + ".batches.csv");
    std::ofstream requestsFile(prefix_ + ".requests.csv");
    anchors << "host_before_ns,host_after_ns\n";
    for (auto [before, after] : anchors_)
      anchors << tick(before) << ',' << tick(after) << '\n';
    depths << "host_ns,depth\n";
    for (const auto &sample : queue.depthTrace())
      depths << tick(sample.time) << ',' << sample.depth << '\n';
    batchFile << "batch,count,claimed_ns,packed_ns,upload_issued_ns,dispatch_"
                 "start_ns,dispatch_end_ns,completion_observed_ns\n";
    for (size_t i = 0; i < batches.size(); ++i) {
      const auto &b = batches[i];
      batchFile << i << ',' << b.count << ',' << tick(b.claimed) << ','
                << tick(b.packed) << ',' << tick(b.uploaded) << ','
                << tick(b.dispatchStart) << ',' << tick(b.dispatchEnd) << ','
                << tick(b.observed) << '\n';
    }
    requestsFile << "batch,enqueued_ns,resolved_ns\n";
    for (const auto &r : requests)
      requestsFile << r.batch << ',' << tick(r.enqueued) << ','
                   << tick(r.resolved) << '\n';
    if (!anchors || !depths || !batchFile || !requestsFile) {
      std::fprintf(stderr, "could not write predictor timeline: %s\n",
                   prefix_.c_str());
    }
  }

  // Written by the completion worker and read only after joining it.
  std::vector<BatchTiming> batches;
  std::vector<RequestTiming> requests;

private:
  std::string prefix_;
  std::vector<std::pair<Time, Time>> anchors_;
};

struct CapturedForward {
  at::cuda::CUDAGraph graph;
  Eval output;
};

struct Slot {
  Slot(int64_t cap, const torch::Device &device,
       const c10::cuda::CUDAStream &upload) {
    const auto pinned =
        torch::TensorOptions().device(torch::kCPU).pinned_memory(true);
    const auto gpu = torch::TensorOptions().device(device);
    hostBoards =
        torch::empty({cap, boardsPerPosition}, pinned.dtype(torch::kUInt64));
    hostScalars =
        torch::empty({cap, scalarsPerPosition}, pinned.dtype(torch::kFloat32));
    hostPolicy = torch::empty({cap * POLICY_SIZE}, pinned.dtype(torch::kFloat32));
    hostIndices = torch::empty({cap * maxCompactWidth}, pinned.dtype(torch::kInt64));
    indices = torch::empty({cap * maxCompactWidth}, gpu.dtype(torch::kInt64));
    hostValue = torch::empty({cap}, pinned.dtype(torch::kFloat32));
    input = torch::empty({cap, INPUT_PLANES, 8, 8}, gpu.dtype(torch::kFloat32));
    const c10::cuda::CUDAStreamGuard guard(upload);
    boards = torch::empty({cap, boardsPerPosition}, gpu.dtype(torch::kUInt64));
    scalars =
        torch::empty({cap, scalarsPerPosition}, gpu.dtype(torch::kFloat32));
    wave.reserve(cap);
  }

  Requests wave;
  torch::Tensor hostBoards, hostScalars, hostPolicy, hostValue;
  torch::Tensor boards, scalars, input, hostIndices, indices;
  int64_t compactWidth = 0; // zero for a mixed or dense batch.
  Event uploadStart, uploadDone, inferenceStart, inferenceDone;
  Event done{cudaEventBlockingSync};
  BatchTiming timing;
  unsigned fullBatches = 0;
  std::unique_ptr<CapturedForward> captured;
  uint64_t settle = 0, encode = 0, dispatch = 0;
};

// Each slot has one owner at a time. The only channel payloads are pointers to
// preallocated slots. Closing a channel wakes the consumer and allows draining.
class SlotChannel {
public:
  bool push(Slot *slot) {
    {
      std::lock_guard lock(mutex_);
      if (closed_)
        return false;
      assert(count_ < slotsCount);
      items_[(head_ + count_++) % slotsCount] = slot;
    }
    ready_.notify_one();
    return true;
  }

  Slot *pop() {
    std::unique_lock lock(mutex_);
    ready_.wait(lock, [&] { return closed_ || count_; });
    if (!count_)
      return nullptr;
    --count_;
    auto *item = items_[head_];
    head_ = (head_ + 1) % slotsCount;
    return item;
  }

  void close() {
    {
      std::lock_guard lock(mutex_);
      closed_ = true;
    }
    ready_.notify_all();
  }

private:
  std::mutex mutex_;
  std::condition_variable ready_;
  std::array<Slot *, slotsCount> items_{};
  size_t head_ = 0, count_ = 0;
  bool closed_ = false;
};

void pack(Slot &slot) {
  slot.compactWidth = 0;
  for (const auto &req : slot.wave) {
    const auto count = req->policyIndices.size();
    if (count == 0 || count > maxCompactWidth) {
      slot.compactWidth = 0;
      break;
    }
    slot.compactWidth = std::max(slot.compactWidth, static_cast<int64_t>(count));
  }
  if (slot.compactWidth) {
    auto *row = slot.hostIndices.data_ptr<int64_t>();
    for (const auto &req : slot.wave) {
      const auto &indices = req->policyIndices;
      auto *end = std::copy(indices.begin(), indices.end(), row);
      std::fill(end, row + slot.compactWidth, int64_t{0});
      row += slot.compactWidth;
    }
  }
  auto *boards = slot.hostBoards.data_ptr<uint64_t>();
  auto *scalars = slot.hostScalars.data_ptr<float>();
  for (const auto &req : slot.wave) {
    const auto features = encodeFeatures(req->node);
    std::copy(features.bitboards.begin(), features.bitboards.end(), boards);
    std::copy(features.scalars.begin(), features.scalars.end(), scalars);
    boards += boardsPerPosition;
    scalars += scalarsPerPosition;
  }
}

// Detach from the reusable DMA slot into ordinary CPU memory. A whole
// batch shares these allocations; the search reads its rows without tensors.
torch::Tensor detach(const torch::Tensor &pinned, int64_t count) {
  auto source = pinned.narrow(0, 0, count);
  auto owned = torch::empty(source.sizes(),
                            torch::TensorOptions().dtype(torch::kFloat32));
  std::memcpy(owned.data_ptr<float>(), source.data_ptr<float>(),
              source.nbytes());
  return owned;
}
} // namespace

void Predictor::runCuda() {
  const auto cap = static_cast<int64_t>(batchSize_);
  const bool verbose = std::getenv("PREDICTOR_VERBOSE") != nullptr;
  const c10::cuda::CUDAGuard deviceGuard(device_);
  const auto upload = c10::cuda::getStreamFromPool(false, device_.index());
  const auto compute = c10::cuda::getStreamFromPool(false, device_.index());
  const c10::cuda::CUDAStreamGuard computeGuard(compute);
  const auto copyStream = upload.stream(), modelStream = compute.stream();
  Slot slots[slotsCount]{{cap, device_, upload}, {cap, device_, upload}};
  SlotChannel available, prepared, submitted;
  for (auto &slot : slots)
    available.push(&slot);
  Timeline timeline(timelinePath_);
  const bool trace = timeline.enabled();
  const char *graphSetting = std::getenv("PREDICTOR_CUDA_GRAPH");
  const bool graphEnabled =
      graphSetting && std::string_view(graphSetting) == "1";
  const char *padSetting = std::getenv("PREDICTOR_GRAPH_PAD");
  const bool padGraph = padSetting && std::string_view(padSetting) == "1";
  // A graph always evaluates cap rows. Once a slot has run a full batch,
  // its unused rows are valid scratch input and its eval-mode rows do not
  // interact. Only the first n results are ever exposed to callers.
  auto forward = [&](Slot &slot, int64_t n) {
    auto eager = [&] {
      expandStateBatch(n, slot.boards.data_ptr<uint64_t>(),
                       slot.scalars.data_ptr<float>(),
                       slot.input.data_ptr<float>(), modelStream);
      return model_->forward(slot.input.narrow(0, 0, n));
    };
    const bool padded = padGraph && slot.captured && n >= (cap + 1) / 2;
    if (!graphEnabled || (n != cap && !padded) || slot.fullBatches < 2) {
      if (n == cap && slot.fullBatches < 2)
        ++slot.fullBatches;
      return eager();
    }
    if (!slot.captured) {
      auto graph = std::make_unique<CapturedForward>();
      graph->graph.capture_begin({0, 0}, cudaStreamCaptureModeThreadLocal);
      try {
        graph->output = eager();
      } catch (...) {
        // Leave capture mode before shutdown synchronizes the streams.
        try {
          graph->graph.capture_end();
        } catch (...) {
        }
        throw;
      }
      graph->graph.capture_end();
      slot.captured = std::move(graph);
    }
    slot.captured->graph.replay();
    graphForwards_.fetch_add(1, relaxed);
    const auto &output = slot.captured->output;
    if (n == cap)
      return output;
    return Eval(output.value.narrow(0, 0, n), output.policy.narrow(0, 0, n));
  };

  Event epoch;
  epoch.record(modelStream);
  epoch.waitOn(copyStream);
  if (trace) {
    // Exclude any lazy module load from clock alignment.
    predictorClockAnchor(modelStream);
    C10_CUDA_CHECK(cudaStreamSynchronize(modelStream));
    timeline.anchor(modelStream);
  }

  std::atomic<bool> cancelled{false};
  std::atomic<size_t> outstanding{0};
  std::mutex errorMutex;
  std::exception_ptr failure;
  auto abort = [&](const std::exception_ptr &error) {
    {
      std::lock_guard lock(errorMutex);
      if (!failure)
        failure = error;
    }
    cancelled.store(true);
    stop();
    available.close();
    prepared.close();
    submitted.close();
  };

  auto stage = [&] {
    try {
      torch::NoGradGuard noGrad;
      const c10::cuda::CUDAStreamGuard guard(upload);
      while (auto *slot = available.pop()) {
        if (cancelled.load())
          break;
        const auto settle = outstanding.load(relaxed) ? 200us : 500us;
        slot->settle =
            us(requests_.take(slot->wave, cap, settle, true, false,
                              trace ? &slot->timing.claimed : nullptr));
        if (slot->wave.empty() || cancelled.load())
          break;
        const auto start = Clock::now();
        pack(*slot);
        const auto packed = Clock::now();
        slot->encode = us(packed - start);
        if (trace)
          slot->timing.packed = packed;
        const int64_t n = slot->wave.size();
        slot->uploadStart.record(copyStream);
        slot->boards.narrow(0, 0, n).copy_(slot->hostBoards.narrow(0, 0, n),
                                           true);
        slot->scalars.narrow(0, 0, n).copy_(slot->hostScalars.narrow(0, 0, n),
                                            true);
        if (slot->compactWidth) {
          const auto count = n * slot->compactWidth;
          slot->indices.narrow(0, 0, count).copy_(slot->hostIndices.narrow(0, 0, count), true);
        }
        slot->uploadDone.record(copyStream);
        if (trace)
          slot->timing.uploaded = Clock::now();
        if (!prepared.push(slot))
          break;
      }
      prepared.close();
    } catch (...) {
      abort(std::current_exception());
    }
  };

  auto complete = [&] {
    Requests delivery;
    try {
      torch::NoGradGuard noGrad;
      const c10::cuda::CUDAGuard guard(device_);
      delivery.reserve(cap);
      double previousStart = 0, previousEnd = 0;
      while (auto *slot = submitted.pop()) {
        if (cancelled.load())
          break;
        // This wait can run while the dispatcher is still in the next forward.
        slot->done.synchronize();
        const auto observed = Clock::now();
        const int64_t n = slot->wave.size();
        BatchTiming timing = slot->timing;
        timing.observed = observed;
        timing.count = n;
        const auto uploadStart = slot->uploadStart.msSince(epoch);
        const auto uploadEnd = slot->uploadDone.msSince(epoch);
        const auto overlap =
            std::max(0.0, std::min(uploadEnd, previousEnd) -
                              std::max(uploadStart, previousStart));
        previousStart = slot->inferenceStart.msSince(epoch);
        previousEnd = slot->inferenceDone.msSince(epoch);
        const auto h2d = slot->uploadDone.msSince(slot->uploadStart);
        const auto computeMs =
            slot->inferenceDone.msSince(slot->inferenceStart);
        const auto d2h = slot->done.msSince(slot->inferenceDone);
        const auto settle = slot->settle, encode = slot->encode,
                   dispatch = slot->dispatch;
        const auto copyStart = Clock::now();
        const bool compact = slot->compactWidth != 0;
        const auto width = compact ? slot->compactWidth : POLICY_SIZE;
        auto batch = std::make_shared<const PredictionBatch>(PredictionBatch{
            detach(slot->hostValue, n),
            detach(slot->hostPolicy, n * width).view({n, width})});
        const auto copied = Clock::now();
        delivery.swap(slot->wave);
        outstanding.fetch_sub(1, relaxed);
        // No reference to slot below here: staging can refill it now, including
        // while we publish the detached batch to search threads.
        available.push(slot);
        if (trace) {
          timeline.batches.push_back(timing);
          if (timeline.requests.capacity() - timeline.requests.size() <
              delivery.size())
            timeline.requests.reserve(timeline.requests.capacity() * 2);
        }
        for (size_t i = 0; i < delivery.size(); ++i) {
          if (trace)
            timeline.requests.push_back({timeline.batches.size() - 1,
                                         delivery[i]->enqueuedAt,
                                         Clock::now()});
          delivery[i]->deliver(batch, i, compact);
        }
        delivery.clear();
        const auto delivered = Clock::now();
        settleUs_.fetch_add(settle, relaxed);
        encodeUs_.fetch_add(encode, relaxed);
        inferUs_.fetch_add(us(computeMs + d2h), relaxed);
        h2dUs_.fetch_add(us(h2d), relaxed);
        computeUs_.fetch_add(us(computeMs), relaxed);
        d2hUs_.fetch_add(us(d2h), relaxed);
        overlapUs_.fetch_add(us(overlap), relaxed);
        dispatchUs_.fetch_add(dispatch, relaxed);
        detachUs_.fetch_add(us(copied - copyStart), relaxed);
        deliverUs_.fetch_add(us(delivered - copied), relaxed);
        if (verbose) {
          std::fprintf(
              stderr,
              "wave n=%ld settle=%.2fms encode=%.2fms infer=%.2fms target=%ld "
              "h2d=%.3fms compute=%.3fms d2h=%.3fms overlap=%.3fms "
              "dispatch=%.3fms detach=%.3fms deliver=%.3fms\n",
              static_cast<long>(n), settle / 1000.0, encode / 1000.0,
              computeMs + d2h, static_cast<long>(cap), h2d, computeMs, d2h,
              overlap, dispatch / 1000.0, us(copied - copyStart) / 1000.0,
              us(delivered - copied) / 1000.0);
        }
      }
    } catch (...) {
      auto error = std::current_exception();
      abort(error);
      failWave(delivery, error);
    }
  };

  std::thread staging, completion;
  try {
    staging = std::thread(stage);
    completion = std::thread(complete);
    while (auto *slot = prepared.pop()) {
      if (cancelled.load())
        break;
      outstanding.fetch_add(1, relaxed);
      const auto start = Clock::now();
      if (trace)
        slot->timing.dispatchStart = start;
      applyWeights();
      const int64_t n = slot->wave.size();
      slot->uploadDone.waitOn(modelStream);
      slot->inferenceStart.record(modelStream);
      auto output = forward(*slot, n);
      if (slot->compactWidth) {
        const auto width = slot->compactWidth;
        auto indices = slot->indices.narrow(0, 0, n * width).view({n, width});
        output.policy = output.policy.gather(1, indices);
      }
      slot->inferenceDone.record(modelStream);
      const auto width = slot->compactWidth ? slot->compactWidth : POLICY_SIZE;
      slot->hostPolicy.narrow(0, 0, n * width).view({n, width}).copy_(output.policy, true);
      slot->hostValue.narrow(0, 0, n).copy_(output.value.reshape({n}), true);
      slot->done.record(modelStream);
      const auto end = Clock::now();
      slot->dispatch = us(end - start);
      if (trace)
        slot->timing.dispatchEnd = end;
      recordBatch(n);
      if (!submitted.push(slot))
        break;
    }
    submitted.close();
  } catch (...) {
    abort(std::current_exception());
  }
  if (staging.joinable())
    staging.join();
  if (completion.joinable())
    completion.join();
  if (failure) {
    (void)cudaStreamSynchronize(copyStream);
    (void)cudaStreamSynchronize(modelStream);
    for (auto &slot : slots)
      failWave(slot.wave, failure);
    std::rethrow_exception(failure);
  }
  if (trace) {
    timeline.anchor(modelStream);
    timeline.write(requests_);
  }
}
