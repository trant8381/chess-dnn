#include "predictor.h"
#include "create_state.h"
#ifdef HAS_CUDA
#include "create_state_fast.h"
#endif
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <utility>

Predictor::Predictor(const torch::Device &device) : device_(device) {
  model_->to(device_);
  model_->eval();
  stagedModel_->to(device_);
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
  {
    std::lock_guard<std::mutex> lock(queueMutex_);
    if (stop_) {
      throw std::logic_error("Cannot enqueue on a stopped predictor");
    }
    queue_.push_back(request);
    pending_.fetch_add(1, std::memory_order_relaxed);
  }
  queueCv_.notify_one();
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

size_t Predictor::pendingRequestCount() const {
  std::lock_guard<std::mutex> lock(queueMutex_);
  return queue_.size();
}

PredictorStatsSnapshot Predictor::stats() const {
  return {forwards_.load(std::memory_order_relaxed),
          positions_.load(std::memory_order_relaxed),
          minBatch_.load(std::memory_order_relaxed),
          maxBatch_.load(std::memory_order_relaxed),
          targetBatch_.load(std::memory_order_relaxed),
          settleUs_.load(std::memory_order_relaxed),
          encodeUs_.load(std::memory_order_relaxed),
          inferUs_.load(std::memory_order_relaxed),
          pending_.load(std::memory_order_relaxed)};
}

void Predictor::stop() {
  {
    std::lock_guard<std::mutex> lock(queueMutex_);
    stop_ = true;
  }
  queueCv_.notify_all();
}

void Predictor::run() {
  torch::NoGradGuard no_grad;
  const bool verbose = std::getenv("PREDICTOR_VERBOSE") != nullptr;

  // Adaptive batching: target starts at INITIAL_BATCH and self-corrects.
  size_t target = PREDICTOR_INITIAL_BATCH;
  size_t lastGoodTarget = target;  // largest target seen filling fast
  int slowStreak = 0;              // consecutive slow-fill waves
  double bestPosCostUs = 0.0;      // best per-position forward cost (us)

  while (true) {
    std::vector<std::shared_ptr<Request>> wave;
    bool shouldStop = false;

    // Settle window scales with the target: bigger targets need more time to
    // collect, otherwise the deadline (not the cap) governs wave size.
    const size_t cap = target > PREDICTOR_MIN_BATCH ? target : PREDICTOR_MIN_BATCH;
    const auto settle =
        std::chrono::microseconds(static_cast<long>(
            std::min<size_t>(20000, std::max<size_t>(500, cap * 30))));

    std::chrono::steady_clock::time_point drainStart;
    {
      std::unique_lock<std::mutex> lock(queueMutex_);
      queueCv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
      drainStart = std::chrono::steady_clock::now();

      if (!stop_ && queue_.size() < cap) {
        // Dynamic batching: give concurrent games a short window to enqueue
        // more requests so small waves coalesce into one forward pass.
        const auto deadline = std::chrono::steady_clock::now() + settle;
        while (!stop_ && queue_.size() < cap &&
               std::chrono::steady_clock::now() < deadline) {
          queueCv_.wait_until(lock, deadline);
        }
      }

      shouldStop = stop_;
      while (!queue_.empty() && wave.size() < cap) {
        wave.push_back(std::move(queue_.front()));
        queue_.pop_front();
      }
      pending_.fetch_sub(wave.size(), std::memory_order_relaxed);
    }

    // Keep wave sizes in a small set (powers of two). cuDNN benchmark
    // autotunes per shape; with adaptive targets the raw drain produces a
    // near-infinite set of partial sizes and re-benchmarks every wave
    // (~200ms each on Blackwell measured). Truncating to a power of two means
    // at most ~8 distinct shapes get tuned once and reused.
    if (!shouldStop && wave.size() > 1) {
      size_t take = 1;
      while (take * 2 <= wave.size()) {
        take *= 2;
      }
      if (take < wave.size()) {
        {
          std::lock_guard<std::mutex> lock(queueMutex_);
          for (size_t i = wave.size(); i > take; --i) {
            queue_.push_front(std::move(wave[i - 1]));
          }
        }
        pending_.fetch_add(wave.size() - take, std::memory_order_relaxed);
        wave.resize(take);
      }
    }

    const auto waveReady = std::chrono::steady_clock::now();

    if (wave.empty()) {
      if (shouldStop) {
        break;
      }
      continue; // spurious wakeup safety net
    }

    const long n = static_cast<long>(wave.size());
    const uint64_t ncast = static_cast<uint64_t>(n);
    forwards_.fetch_add(1, std::memory_order_relaxed);
    positions_.fetch_add(ncast, std::memory_order_relaxed);
    {
      uint64_t mn = minBatch_.load(std::memory_order_relaxed);
      while (mn == 0 || ncast < mn) {
        if (minBatch_.compare_exchange_weak(
                mn, ncast, std::memory_order_relaxed)) {
          break;
        }
      }
      uint64_t mx = maxBatch_.load(std::memory_order_relaxed);
      while (ncast > mx) {
        if (maxBatch_.compare_exchange_weak(
                mx, ncast, std::memory_order_relaxed)) {
          break;
        }
      }
    }

    const double settleMs =
        std::chrono::duration<double, std::milli>(waveReady - drainStart)
            .count();
    settleUs_.fetch_add(static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::microseconds>(
                                waveReady - drainStart)
                                .count()),
                        std::memory_order_relaxed);

    double encodeMs = 0.0;
    double inferMs = 0.0;
    std::vector<Eval> evals;
    try {
      // Only the inference thread writes to the active model.
      {
        std::lock_guard<std::mutex> wlock(weightsMutex_);
        if (weightsStaged_) {
          copyWeights(stagedModel_, model_);
          weightsStaged_ = false;
        }
      }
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
      encodeMs = std::chrono::duration<double, std::milli>(inferBegin -
                                                           encodeBegin)
                     .count();
      encodeUs_.fetch_add(
          static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::microseconds>(
                  inferBegin - encodeBegin)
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
      inferMs = std::chrono::duration<double, std::milli>(inferEnd -
                                                          inferBegin)
                    .count();
      inferUs_.fetch_add(
          static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::microseconds>(
                  inferEnd - inferBegin)
                  .count()),
          std::memory_order_relaxed);
    } catch (...) {
      // Failed forward (e.g. CUDA error): fail every request of this wave so
      // the owning game threads rethrow instead of blocking forever.
      std::exception_ptr eptr = std::current_exception();
      for (const auto &request : wave) {
        request->promise.set_exception(eptr);
      }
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

    // --- Adaptive batch-size controller -------------------------------
    // Immediate growth: whenever a wave fills the queue cap quickly (the
    // queue is saturated), double the target right away - no windows, no
    // probing. When filling the queue starts taking significantly longer
    // (games can no longer sustain the target), revert to the last target
    // that filled fast, after a short debounce so game-tail lulls do not
    // cause churn.
    const auto fillUs =
        std::chrono::duration_cast<std::chrono::microseconds>(waveReady -
                                                              drainStart)
            .count();
    const auto settleUs = std::chrono::duration_cast<std::chrono::microseconds>(
                              settle)
                              .count();
    const bool full = wave.size() == cap;
    const bool fastFill =
        full &&
        fillUs <= static_cast<long>(PREDICTOR_FAST_FILL_RATIO * settleUs);
    // Very large batches can become bandwidth-bound and cost MORE per
    // position than small ones (measured: 64-batch ~26us/pos, 2048 ~18us/pos,
    // 3900 ~57us/pos). Treat a persistent per-position cost jump like slow
    // fill so the target never grows past the throughput knee.
    const double posCostUs =
        n > 0 ? (inferMs * 1000.0) / static_cast<double>(n) : 0.0;
    if (n >= 256 && (bestPosCostUs <= 0.0 || posCostUs <= bestPosCostUs)) {
      bestPosCostUs = posCostUs;  // track the best per-position cost
    }
    const bool posCostBad =
        n >= 256 && bestPosCostUs > 0.0 &&
        posCostUs > PREDICTOR_POS_COST_RATIO * bestPosCostUs;
    const bool slowFill =
        !full || fillUs > static_cast<long>(PREDICTOR_SLOW_FILL_RATIO * settleUs);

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
