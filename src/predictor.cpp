#include "predictor.h"
#include "create_state.h"
#ifdef HAS_CUDA
#include "create_state_fast.h"
#include "expand_state.cuh"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <fstream>
#include <string_view>
#include <utility>

namespace {
using Clock = std::chrono::steady_clock;
using Wave = std::vector<std::shared_ptr<Request>>;

uint64_t microseconds(Clock::duration elapsed) {
  return std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
}

bool usePipeline(const torch::Device &device) {
#ifdef HAS_CUDA
  const char *mode = std::getenv("PREDICTOR_PIPELINE");
  return device.is_cuda() && (!mode || std::string_view(mode) != "0");
#else
  (void)device;
  return false;
#endif
}

std::string timelinePath(bool pipelined, const torch::Device &device) {
  const char *prefix = std::getenv("PREDICTOR_TIMELINE");
  if (!pipelined || !prefix || !*prefix)
    return {};
  return std::string(prefix) + ".cuda" + std::to_string(device.index());
}

size_t configuredBatchSize(bool pipelined) {
  constexpr size_t defaultBatch = 128;
  const char *setting = std::getenv("PREDICTOR_BATCH_SIZE");
  if (!setting)
    return pipelined ? defaultBatch : 0;
  const std::string_view text(setting);
  size_t cap = 0;
  const auto end = text.data() + text.size();
  const auto parsed = std::from_chars(text.data(), end, cap);
  if (parsed.ec != std::errc{} || parsed.ptr != end || cap == 0 || cap > 1024) {
    throw std::invalid_argument("PREDICTOR_BATCH_SIZE must be in [1, 1024]");
  }
  return cap;
}

void failWave(const Wave &wave, const std::exception_ptr &error) {
  for (const auto &request : wave)
    request->promise.set_exception(error);
}
} // namespace

Predictor::Predictor(const torch::Device &device)
    : device_(device), pipelined_(usePipeline(device)),
      timelinePath_(timelinePath(pipelined_, device)),
      fixedBatch_(configuredBatchSize(pipelined_)) {
  if (!timelinePath_.empty())
    queue_.enableDepthTrace();
  if (fixedBatch_)
    targetBatch_.store(fixedBatch_, std::memory_order_relaxed);
  model_->to(device_);
  model_->eval();
  thread_ = std::thread(&Predictor::run, this);
}

Predictor::~Predictor() {
  stop();
  if (thread_.joinable()) {
    thread_.join();
  }
}

std::shared_ptr<Request> Predictor::enqueue(Node *node) {
  auto request = std::make_shared<Request>(node);
  queue_.push(request, timelinePath_.empty() ? nullptr : &request->enqueuedAt);
  return request;
}

void Predictor::publishWeights(const DNN &src) {
  std::lock_guard<std::mutex> wlock(weightsMutex_);
  copyWeights(src, stagedModel_);
  weightsStaged_ = true;
}

void Predictor::loadCheckpoint(const std::string &path) {
  DNN loaded;
  torch::load(loaded, path, torch::kCPU);
  publishWeights(loaded);
}

DNN &Predictor::model() { return model_; }

size_t Predictor::pendingRequestCount() const { return queue_.size(); }

PredictorStatsSnapshot Predictor::stats() const {
  return {forwards_.load(std::memory_order_relaxed),
          positions_.load(std::memory_order_relaxed),
          minBatch_.load(std::memory_order_relaxed),
          maxBatch_.load(std::memory_order_relaxed),
          targetBatch_.load(std::memory_order_relaxed),
          settleUs_.load(std::memory_order_relaxed),
          encodeUs_.load(std::memory_order_relaxed),
          inferUs_.load(std::memory_order_relaxed),
          queue_.size(),
          h2dUs_.load(std::memory_order_relaxed),
          computeUs_.load(std::memory_order_relaxed),
          d2hUs_.load(std::memory_order_relaxed),
          overlapUs_.load(std::memory_order_relaxed),
          pipelined_};
}

void Predictor::stop() { queue_.close(); }

void Predictor::applyWeights() {
  std::lock_guard lock(weightsMutex_);
  if (weightsStaged_) {
    // The staged model lives on CPU. The default blocking CPU -> GPU copy
    // prevents a publisher reusing the host storage before the transfer ends.
    copyWeights(stagedModel_, model_);
    weightsStaged_ = false;
  }
}

void Predictor::recordBatch(size_t count) {
  forwards_.fetch_add(1, std::memory_order_relaxed);
  positions_.fetch_add(count, std::memory_order_relaxed);
  const auto min = minBatch_.load(std::memory_order_relaxed);
  if (min == 0 || count < min)
    minBatch_.store(count, std::memory_order_relaxed);
  if (count > maxBatch_.load(std::memory_order_relaxed)) {
    maxBatch_.store(count, std::memory_order_relaxed);
  }
}

void Predictor::run() {
  torch::NoGradGuard no_grad;
  try {
#ifdef HAS_CUDA
    if (pipelined_) {
      runPipelined();
      return;
    }
#endif
    runSerial();
  } catch (...) {
    const auto error = std::current_exception();
    stop();
    Wave wave;
    do {
      wave.clear();
      queue_.take(wave, PREDICTOR_INITIAL_BATCH, Clock::duration::zero(), true);
      failWave(wave, error);
    } while (!wave.empty());
  }
}

void Predictor::runSerial() {
  const bool verbose = std::getenv("PREDICTOR_VERBOSE") != nullptr;

  // Adaptive batching: target starts at INITIAL_BATCH and self-corrects.
  size_t target = maxBatchTarget();
  size_t lastGoodTarget = target; // largest target seen filling fast
  int slowStreak = 0;             // consecutive slow-fill waves
  double bestPosCostUs = 0.0;     // best per-position forward cost (us)

  while (true) {
    Wave wave;
    const size_t cap =
        fixedBatch_ ? target : std::max(target, PREDICTOR_MIN_BATCH);
    const auto settle = std::chrono::microseconds(
        fixedBatch_ ? 500
                    : std::min<size_t>(20000, std::max<size_t>(500, cap * 30)));
    const auto wait = queue_.take(wave, cap, settle, true, !fixedBatch_);
    if (wave.empty())
      break;
    const long n = static_cast<long>(wave.size());
    recordBatch(wave.size());
    const auto fillUs = microseconds(wait);
    settleUs_.fetch_add(fillUs, std::memory_order_relaxed);
    const double settleMs = fillUs / 1000.0;

    double encodeMs = 0.0;
    double inferMs = 0.0;
    std::vector<Eval> evals;
    try {
      applyWeights();
      std::vector<Node *> nodes;
      nodes.reserve(wave.size());
      for (const auto &request : wave) {
        nodes.push_back(request->node);
      }
      torch::Tensor batchedInput;
      const auto encodeBegin = std::chrono::steady_clock::now();
#ifdef HAS_CUDA
      if (device_.is_cuda()) {
        batchedInput = createStateFast(nodes, device_);
      } else
#endif
      {
        batchedInput = torch::empty({n, INPUT_PLANES, 8, 8}, torch::kFloat32);
        for (long j = 0; j < n; ++j) {
          batchedInput[j].copy_(createState(nodes[j], torch::kCPU));
        }
        batchedInput = batchedInput.to(device_);
      }
      const auto inferBegin = std::chrono::steady_clock::now();
      encodeMs =
          std::chrono::duration<double, std::milli>(inferBegin - encodeBegin)
              .count();
      encodeUs_.fetch_add(
          static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::microseconds>(inferBegin -
                                                                    encodeBegin)
                  .count()),
          std::memory_order_relaxed);

      Eval outputs = model_->forward(batchedInput);

      const auto policyCpu = outputs.policy.to(torch::kCPU, torch::kFloat32)
                                 .reshape({n, -1})
                                 .contiguous();
      const auto valueCpu = outputs.value.to(torch::kCPU, torch::kFloat32)
                                .reshape({n})
                                .contiguous();
      evals.reserve(wave.size());
      for (long i = 0; i < n; ++i) {
        evals.emplace_back(valueCpu[i].clone(), policyCpu[i].clone());
      }
      const auto inferEnd = std::chrono::steady_clock::now();
      inferMs = std::chrono::duration<double, std::milli>(inferEnd - inferBegin)
                    .count();
      inferUs_.fetch_add(
          static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::microseconds>(inferEnd -
                                                                    inferBegin)
                  .count()),
          std::memory_order_relaxed);
    } catch (...) {
      // Failed forward (e.g. CUDA error): fail every request of this wave so
      // the owning game threads rethrow instead of blocking forever.
      failWave(wave, std::current_exception());
      continue;
    }

    if (verbose) {
      std::fprintf(stderr,
                   "wave n=%ld settle=%.2fms encode=%.2fms infer=%.2fms "
                   "target=%zu\n",
                   n, settleMs, encodeMs, inferMs, target);
    }

    for (long i = 0; i < n; i++) {
      wave[i]->promise.set_value(std::move(evals[i]));
    }

    if (fixedBatch_)
      continue;

    // --- Adaptive batch-size controller -------------------------------
    // Immediate growth: whenever a wave fills the queue cap quickly (the
    // queue is saturated), double the target right away - no windows, no
    // probing. When filling the queue starts taking significantly longer
    // (games can no longer sustain the target), revert to the last target
    // that filled fast, after a short debounce so game-tail lulls do not
    // cause churn.
    const bool full = wave.size() == cap;
    const bool fastFill =
        full && fillUs <= static_cast<uint64_t>(PREDICTOR_FAST_FILL_RATIO *
                                                settle.count());
    // Very large batches can become bandwidth-bound and cost MORE per
    // position than small ones (measured: 64-batch ~26us/pos, 2048 ~18us/pos,
    // 3900 ~57us/pos). Treat a persistent per-position cost jump like slow
    // fill so the target never grows past the throughput knee.
    const double posCostUs =
        n > 0 ? (inferMs * 1000.0) / static_cast<double>(n) : 0.0;
    if (n >= 256 && (bestPosCostUs <= 0.0 || posCostUs <= bestPosCostUs)) {
      bestPosCostUs = posCostUs; // track the best per-position cost
    }
    const bool posCostBad =
        n >= 256 && bestPosCostUs > 0.0 &&
        posCostUs > PREDICTOR_POS_COST_RATIO * bestPosCostUs;
    const bool slowFill =
        !full || fillUs > static_cast<uint64_t>(PREDICTOR_SLOW_FILL_RATIO *
                                                settle.count());

    if (posCostBad) {
      // Cost overrides fast fill: with a pent-up queue, fills are instant at
      // ANY size, so only the per-position cost can detect the oversized
      // batch. Revert to the last size that was both fast-filled AND cheap.
      slowStreak += 1;
      if (slowStreak >= PREDICTOR_REVERT_WAVES && target != lastGoodTarget) {
        target = lastGoodTarget;
        slowStreak = 0;
      }
    } else if (fastFill) {
      slowStreak = 0;
      if (target < PREDICTOR_MAX_BATCH_CAP) {
        lastGoodTarget = target;
        target = std::min(PREDICTOR_MAX_BATCH_CAP, target * 2);
      }
    } else if (slowFill) {
      // Filling the queue takes significantly longer than it used to: demand
      // can no longer sustain this target.
      slowStreak += 1;
      if (slowStreak >= PREDICTOR_REVERT_WAVES && target != lastGoodTarget) {
        target = lastGoodTarget;
        slowStreak = 0;
      }
    } else {
      // Full but moderately slow to fill: neutral - neither grow nor shrink.
      slowStreak = 0;
    }
    targetBatch_.store(target, std::memory_order_relaxed);
  }
}

#ifdef HAS_CUDA
namespace {
constexpr long binaryPlanes = HISTORY_BOARDS * 14;
constexpr long scalarPlanes = INPUT_PLANES - binaryPlanes;
constexpr long policySize = 4672;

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
  bool ready() const {
    const auto result = cudaEventQuery(event_);
    if (result == cudaErrorNotReady) {
      (void)cudaGetLastError();
      return false;
    }
    C10_CUDA_CHECK(result);
    return true;
  }
  double msSince(const Event &start) const {
    float ms = 0;
    C10_CUDA_CHECK(cudaEventElapsedTime(&ms, start.event_, event_));
    return ms;
  }

private:
  cudaEvent_t event_{};
};

using Time = Clock::time_point;

int64_t tick(Time time) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             time.time_since_epoch())
      .count();
}

struct BatchTiming {
  Time claimed, packed, uploaded, dispatchStart, dispatchEnd, observed;
  size_t count = 0;
};

struct RequestTiming {
  size_t batch;
  Time enqueued, resolved;
};

// A slot is not reused until its completion event and result distribution.
// In particular, pinned input may not be overwritten during asynchronous H2D.
struct Slot {
  Slot(long cap, const c10::cuda::CUDAStream &copy,
       const torch::Device &device) {
    const auto pinned =
        torch::TensorOptions().device(torch::kCPU).pinned_memory(true);
    hostBoards =
        torch::empty({cap, binaryPlanes}, pinned.dtype(torch::kUInt64));
    hostScalars =
        torch::empty({cap, scalarPlanes}, pinned.dtype(torch::kFloat32));
    hostPolicy = torch::empty({cap, policySize}, pinned.dtype(torch::kFloat32));
    hostValue = torch::empty({cap}, pinned.dtype(torch::kFloat32));
    input = torch::empty(
        {cap, INPUT_PLANES, 8, 8},
        torch::TensorOptions().device(device).dtype(torch::kFloat32));
    const c10::cuda::CUDAStreamGuard guard(copy);
    boards = torch::empty(
        {cap, binaryPlanes},
        torch::TensorOptions().device(device).dtype(torch::kUInt64));
    scalars = torch::empty(
        {cap, scalarPlanes},
        torch::TensorOptions().device(device).dtype(torch::kFloat32));
    wave.reserve(cap);
  }

  Wave wave;
  torch::Tensor hostBoards, hostScalars, hostPolicy, hostValue;
  torch::Tensor boards, scalars, input;
  Event h2dStart, h2dEnd, computeStart, computeEnd;
  Event done{cudaEventBlockingSync};
  uint64_t settleUs = 0;
  uint64_t encodeUs = 0;
  BatchTiming timing;
};

uint64_t usFromMs(double ms) {
  return static_cast<uint64_t>(std::max(0.0, ms) * 1000.0);
}
} // namespace

void Predictor::runPipelined() {
  const auto cap = static_cast<long>(maxBatchTarget());
  const bool verbose = std::getenv("PREDICTOR_VERBOSE") != nullptr;
  const c10::cuda::CUDAGuard deviceGuard(device_);
  const auto compute = c10::cuda::getStreamFromPool(false, device_.index());
  const auto copy = c10::cuda::getStreamFromPool(false, device_.index());
  const c10::cuda::CUDAStreamGuard computeGuard(compute);
  const auto computeStream = compute.stream();
  const auto copyStream = copy.stream();
  Slot slots[] = {{cap, copy, device_}, {cap, copy, device_}};
  Event epoch;
  epoch.record(computeStream);
  epoch.waitOn(copyStream);
  double previousComputeStart = 0, previousComputeEnd = 0;
  const bool trace = !timelinePath_.empty();
  std::vector<std::pair<Time, Time>> anchors;
  std::vector<BatchTiming> batches;
  std::vector<RequestTiming> requests;
  if (trace) {
    batches.reserve(4096);
    requests.reserve(65536);
  }
  auto anchor = [&] {
    const auto before = Clock::now();
    predictorClockAnchor(computeStream);
    C10_CUDA_CHECK(cudaStreamSynchronize(computeStream));
    anchors.emplace_back(before, Clock::now());
  };
  if (trace) {
    // Pay any lazy CUDA module load before taking the first clock bracket.
    predictorClockAnchor(computeStream);
    C10_CUDA_CHECK(cudaStreamSynchronize(computeStream));
    anchor();
  }

  auto prepare = [&](Slot &slot) {
    const long n = static_cast<long>(slot.wave.size());
    const auto encodeStart = Clock::now();
    auto *bits = slot.hostBoards.data_ptr<uint64_t>();
    auto *scalars = slot.hostScalars.data_ptr<float>();
    for (const auto &request : slot.wave) {
      const auto features = encodeFeatures(request->node);
      std::copy(features.bitboards.begin(), features.bitboards.end(), bits);
      std::copy(features.scalars.begin(), features.scalars.end(), scalars);
      bits += binaryPlanes;
      scalars += scalarPlanes;
    }
    const auto packed = Clock::now();
    if (trace)
      slot.timing.packed = packed;
    slot.encodeUs = microseconds(packed - encodeStart);
    encodeUs_.fetch_add(slot.encodeUs, std::memory_order_relaxed);
    settleUs_.fetch_add(slot.settleUs, std::memory_order_relaxed);
    slot.h2dStart.record(copyStream);
    slot.boards.narrow(0, 0, n).copy_(slot.hostBoards.narrow(0, 0, n), true);
    slot.scalars.narrow(0, 0, n).copy_(slot.hostScalars.narrow(0, 0, n), true);
    slot.h2dEnd.record(copyStream);
    if (trace)
      slot.timing.uploaded = Clock::now();
  };

  auto submit = [&](Slot &slot) {
    const long n = static_cast<long>(slot.wave.size());
    if (trace)
      slot.timing.dispatchStart = Clock::now();
    applyWeights();
    slot.h2dEnd.waitOn(computeStream);
    slot.computeStart.record(computeStream);
    expandStateBatch(n, slot.boards.data_ptr<uint64_t>(),
                     slot.scalars.data_ptr<float>(),
                     slot.input.data_ptr<float>(), computeStream);
    auto eval = model_->forward(slot.input.narrow(0, 0, n));
    slot.computeEnd.record(computeStream);
    // Keep D2H on compute: issuing it on the H2D stream would block N+1's
    // upload behind N's forward. Both destinations are pinned.
    slot.hostPolicy.narrow(0, 0, n).copy_(eval.policy, true);
    slot.hostValue.narrow(0, 0, n).copy_(eval.value.reshape({n}), true);
    slot.done.record(computeStream);
    if (trace)
      slot.timing.dispatchEnd = Clock::now();
    recordBatch(slot.wave.size());
  };

  auto finish = [&](Slot &slot) {
    slot.done.synchronize();
    if (trace)
      slot.timing.observed = Clock::now();
    const double uploadStart = slot.h2dStart.msSince(epoch);
    const double uploadEnd = slot.h2dEnd.msSince(epoch);
    const double overlap =
        std::max(0.0, std::min(uploadEnd, previousComputeEnd) -
                          std::max(uploadStart, previousComputeStart));
    const double h2d = slot.h2dEnd.msSince(slot.h2dStart);
    const double computeMs = slot.computeEnd.msSince(slot.computeStart);
    const double d2h = slot.done.msSince(slot.computeEnd);
    previousComputeStart = slot.computeStart.msSince(epoch);
    previousComputeEnd = slot.computeEnd.msSince(epoch);
    h2dUs_.fetch_add(usFromMs(h2d), std::memory_order_relaxed);
    computeUs_.fetch_add(usFromMs(computeMs), std::memory_order_relaxed);
    d2hUs_.fetch_add(usFromMs(d2h), std::memory_order_relaxed);
    inferUs_.fetch_add(usFromMs(computeMs + d2h), std::memory_order_relaxed);
    overlapUs_.fetch_add(usFromMs(overlap), std::memory_order_relaxed);
    if (verbose) {
      std::fprintf(
          stderr,
          "wave n=%zu settle=%.2fms encode=%.2fms infer=%.2fms "
          "target=%ld h2d=%.3fms compute=%.3fms d2h=%.3fms overlap=%.3fms\n",
          slot.wave.size(), slot.settleUs / 1000.0, slot.encodeUs / 1000.0,
          computeMs + d2h, cap, h2d, computeMs, d2h, overlap);
    }
    // The pinned output is reused; each future owns its CPU results.
    std::vector<Eval> evals;
    evals.reserve(slot.wave.size());
    for (size_t i = 0; i < slot.wave.size(); ++i) {
      evals.emplace_back(slot.hostValue[i].clone(), slot.hostPolicy[i].clone());
    }
    if (trace) {
      slot.timing.count = slot.wave.size();
      batches.push_back(slot.timing);
      if (requests.capacity() - requests.size() < slot.wave.size())
        requests.reserve(requests.capacity() * 2);
    }
    for (size_t i = 0; i < slot.wave.size(); ++i) {
      if (trace)
        requests.push_back(
            {batches.size() - 1, slot.wave[i]->enqueuedAt, Clock::now()});
      slot.wave[i]->promise.set_value(std::move(evals[i]));
    }
    slot.wave.clear();
  };

  // Stage on a separate host thread: LibTorch may spend time in forward
  // dispatch (or synchronize internally). That must not stall packing/H2D.
  using namespace std::chrono_literals;
  Queue<Slot *> freeSlots, readySlots;
  for (auto &slot : slots)
    freeSlots.push(&slot);
  std::atomic<bool> cancelled{false};
  std::atomic<bool> computing{false};
  std::exception_ptr stagingError;
  std::thread staging([&] {
    try {
      torch::NoGradGuard noGrad;
      const c10::cuda::CUDAStreamGuard guard(copy);
      std::vector<Slot *> next;
      while (!cancelled.load()) {
        next.clear();
        freeSlots.take(next, 1, 0us, true);
        if (cancelled.load() || next.empty())
          break;
        auto &slot = *next.front();
        const auto settle = computing.load() ? 200us : 500us;
        slot.settleUs =
            microseconds(queue_.take(slot.wave, cap, settle, true, false,
                                     trace ? &slot.timing.claimed : nullptr));
        if (cancelled.load() || slot.wave.empty())
          break;
        prepare(slot);
        readySlots.push(&slot);
      }
    } catch (...) {
      stagingError = std::current_exception();
      stop();
    }
    readySlots.close();
  });

  try {
    std::deque<Slot *> running;
    std::vector<Slot *> next;
    auto retire = [&] {
      auto *slot = running.front();
      finish(*slot);
      running.pop_front();
      computing.store(!running.empty());
      freeSlots.push(slot);
    };
    for (;;) {
      if (running.size() == 2)
        retire();
      const bool idle = running.empty();
      next.clear();
      readySlots.take(
          next, 1, !idle && !running.front()->done.ready() ? 200us : 0us, idle);
      if (!next.empty()) {
        computing.store(true);
        submit(*next.front());
        running.push_back(next.front());
      } else if (idle) {
        break; // staging closed the ready queue and all work is complete
      } else {
        retire();
      }
    }
    staging.join();
    if (stagingError)
      std::rethrow_exception(stagingError);
  } catch (...) {
    const auto error = std::current_exception();
    cancelled.store(true);
    stop();
    freeSlots.close();
    if (staging.joinable())
      staging.join();
    // Wait for any already-enqueued transfers/kernels before freeing buffers
    // or allowing the callers to tear down the borrowed nodes.
    (void)cudaStreamSynchronize(copyStream);
    (void)cudaStreamSynchronize(computeStream);
    for (const auto &slot : slots)
      failWave(slot.wave, error);
    throw;
  }
  if (trace) {
    anchor();
    std::ofstream clockFile(timelinePath_ + ".anchors.csv");
    std::ofstream queueFile(timelinePath_ + ".queue.csv");
    std::ofstream batchFile(timelinePath_ + ".batches.csv");
    std::ofstream requestFile(timelinePath_ + ".requests.csv");
    clockFile << "host_before_ns,host_after_ns\n";
    for (auto [before, after] : anchors)
      clockFile << tick(before) << ',' << tick(after) << '\n';
    queueFile << "host_ns,depth\n";
    for (const auto &sample : queue_.depthTrace())
      queueFile << tick(sample.time) << ',' << sample.depth << '\n';
    batchFile << "batch,count,claimed_ns,packed_ns,upload_issued_ns,dispatch_"
                 "start_ns,dispatch_end_ns,completion_observed_ns\n";
    for (size_t i = 0; i < batches.size(); ++i) {
      const auto &b = batches[i];
      batchFile << i << ',' << b.count << ',' << tick(b.claimed) << ','
                << tick(b.packed) << ',' << tick(b.uploaded) << ','
                << tick(b.dispatchStart) << ',' << tick(b.dispatchEnd) << ','
                << tick(b.observed) << '\n';
    }
    requestFile << "batch,enqueued_ns,resolved_ns\n";
    for (const auto &r : requests)
      requestFile << r.batch << ',' << tick(r.enqueued) << ','
                  << tick(r.resolved) << '\n';
    if (!clockFile || !queueFile || !batchFile || !requestFile) {
      std::fprintf(stderr, "could not write predictor timeline: %s\n",
                   timelinePath_.c_str());
    }
  }
}
#endif
