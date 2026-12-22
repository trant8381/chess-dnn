#pragma once

#include "dnn.h"
#include "node.h"
#include "queue.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <torch/torch.h>

// Serial reference defaults. It starts at PREDICTOR_INITIAL_BATCH
// and grows the target immediately whenever the queue fills to the cap
// quickly (saturated demand): no windows, no probing. It reverts to the last
// good size once filling the queue starts taking significantly longer.
// PREDICTOR_MAX_BATCH_CAP is a hard OOM guard only; it does not throttle
// growth.
static constexpr size_t PREDICTOR_INITIAL_BATCH = 64;
static constexpr size_t PREDICTOR_MIN_BATCH = 16;        // never go below
static constexpr size_t PREDICTOR_MAX_BATCH_CAP = 8192;  // hard OOM guard
static constexpr double PREDICTOR_FAST_FILL_RATIO = 0.4; // <= 40% of the settle window counts as "filled fast"
static constexpr double PREDICTOR_SLOW_FILL_RATIO = 0.6; // > 60% of the settle window counts as "slow to fill"
static constexpr int PREDICTOR_REVERT_WAVES = 2;         // consecutive slow waves before reverting
static constexpr double PREDICTOR_POS_COST_RATIO = 1.5;  // revert if per-position forward cost grows >1.5x the best seen

struct Request {
  Node *node;
  std::promise<Eval> promise;
  std::future<Eval> future;
  std::chrono::steady_clock::time_point enqueuedAt{};  // opt-in timeline

  explicit Request(Node *_node) : node(_node), future(promise.get_future()) {}
};

// Snapshots of the predictor's running counters, mostly for performance
// investigation: how many positions actually reach each forward pass.
struct PredictorStatsSnapshot {
  uint64_t forwards = 0;  // batch forwards started
  uint64_t positions = 0; // positions evaluated in those forwards
  uint64_t minBatch = 0;  // 0 until the first forward
  uint64_t maxBatch = 0;
  uint64_t targetBatch = 0; // active batch cap
  uint64_t settleUs = 0;    // cumulative queue settle/wait time
  uint64_t encodeUs = 0;    // cumulative state-encode time
  uint64_t inferUs = 0;     // cumulative forward + D2H copy time
  uint64_t pending = 0;     // requests currently queued (live queue depth)
  uint64_t h2dUs = 0;
  uint64_t computeUs = 0;  // CUDA unpack + model forward
  uint64_t d2hUs = 0;
  uint64_t overlapUs = 0;  // batch N+1 H2D overlapping batch N compute
  bool pipelined = false;
};

class Predictor {
public:
  explicit Predictor(const torch::Device &device);
  ~Predictor();

  std::shared_ptr<Request> enqueue(Node *node);

  void publishWeights(const DNN &src);

  void loadCheckpoint(const std::string &path);

  DNN &model();
  const torch::Device &device() const { return device_; }
  // MCTS also caps its per-game request wave at this per-GPU batch size.
  size_t maxBatchTarget() const {
    return targetBatch_.load(std::memory_order_relaxed);
  }
  size_t pendingRequestCount() const;
  PredictorStatsSnapshot stats() const;
  void stop();

private:
  void run();
  void runSerial();
  void runPipelined();
  void applyWeights();
  void recordBatch(size_t count);

  const torch::Device device_;
  const bool pipelined_;
  const std::string timelinePath_;
  const size_t fixedBatch_;  // zero keeps the serial reference adaptive
  DNN model_;
  DNN stagedModel_;
  bool weightsStaged_ = false;

  Queue<std::shared_ptr<Request>> queue_;

  std::mutex weightsMutex_;
  std::thread thread_;

  std::atomic<uint64_t> forwards_{0};
  std::atomic<uint64_t> positions_{0};
  std::atomic<uint64_t> minBatch_{0};
  std::atomic<uint64_t> maxBatch_{0};
  std::atomic<size_t> targetBatch_{PREDICTOR_INITIAL_BATCH};
  std::atomic<uint64_t> settleUs_{0};
  std::atomic<uint64_t> encodeUs_{0};
  std::atomic<uint64_t> inferUs_{0};
  std::atomic<uint64_t> h2dUs_{0};
  std::atomic<uint64_t> computeUs_{0};
  std::atomic<uint64_t> d2hUs_{0};
  std::atomic<uint64_t> overlapUs_{0};
};
