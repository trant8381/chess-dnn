#pragma once

#include "dnn.h"
#include "node.h"
#include "queue.h"
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

// Owns contiguous, CPU FP32 results independently of any reusable DMA slot.
struct PredictionBatch {
  torch::Tensor values;   // [batch]
  torch::Tensor policies; // [batch, stride]
};

struct Prediction {
  std::shared_ptr<const PredictionBatch> batch;
  int64_t row;
  int64_t width;

  float value() const { return batch->values.const_data_ptr<float>()[row]; }
  // Valid for as long as this prediction (or another batch owner) lives.
  std::span<const float> policy() const {
    return {batch->policies.const_data_ptr<float>() + row * batch->policies.size(1),
            static_cast<size_t>(width)};
  }
  Eval asEval() const {
    return Eval(batch->values.select(0, row),
                batch->policies.select(0, row).narrow(0, 0, width));
  }
};

struct Request {
  explicit Request(Node *position, std::vector<int64_t> indices,
                   std::vector<Midnight::Move> moves)
      : node(position), policyIndices(std::move(indices)),
        legalMoves(std::move(moves)), future(promise.get_future()) {}

  Node *node; // Borrowed until the future is fulfilled.
  // Empty indices request the full policy row. Otherwise return logits in the
  // listed order (including duplicates) without changing their precision.
  const std::vector<int64_t> policyIndices;
  const std::vector<Midnight::Move> legalMoves;
  void deliver(const std::shared_ptr<const PredictionBatch> &batch, int64_t row,
               bool compact);
  std::promise<Prediction> promise;
  std::future<Prediction> future;
  std::chrono::steady_clock::time_point enqueuedAt{};
};

struct PredictorStatsSnapshot {
  uint64_t forwards = 0;
  uint64_t positions = 0;
  uint64_t minBatch = 0;
  uint64_t maxBatch = 0;
  uint64_t targetBatch = 0;
  uint64_t settleUs = 0;
  uint64_t encodeUs = 0;
  uint64_t inferUs = 0;
  uint64_t pending = 0;
  uint64_t h2dUs = 0;
  uint64_t computeUs = 0;
  uint64_t d2hUs = 0;
  uint64_t overlapUs = 0;
  bool pipelined = false;
  uint64_t dispatchUs = 0; // CPU time issuing forward and output copying
  uint64_t detachUs = 0;   // bulk CPU copy out of the reusable pinned slot
  uint64_t deliverUs = 0;  // host time publishing results and resolving futures
  uint64_t graphForwards = 0;
};

class Predictor {
public:
  explicit Predictor(const torch::Device &device);
  ~Predictor();

  std::shared_ptr<Request> enqueue(Node *node,
                                   std::vector<int64_t> policyIndices = {},
                                   std::vector<Midnight::Move> legalMoves = {});
  void publishWeights(const DNN &src);
  void loadCheckpoint(const std::string &path);
  DNN &model() {
    return model_;
  } // Offline inspection only; publish to change weights.
  const torch::Device &device() const { return device_; }
  size_t maxBatchTarget() const { return batchSize_; }
  size_t pendingRequestCount() const { return requests_.size(); }
  PredictorStatsSnapshot stats() const;
  void stop(); // Close submissions, drain every accepted request, then join on
               // destruction.

private:
  using Clock = std::chrono::steady_clock;
  using Wave = std::vector<std::shared_ptr<Request>>;

  static void failWave(Wave &wave, const std::exception_ptr &error) noexcept;
  void run();
  void runSerial();
  void runCuda();
  void applyWeights();
  void recordBatch(size_t count);

  const torch::Device device_;
  const bool pipelined_;
  const size_t batchSize_;
  const std::string timelinePath_;
  Queue<std::shared_ptr<Request>> requests_;
  DNN model_;
  DNN stagedModel_;
  std::mutex weightsMutex_;
  bool weightsPending_ = false;
  std::thread worker_;

  std::atomic<uint64_t> forwards_{0}, positions_{0}, minBatch_{0}, maxBatch_{0};
  std::atomic<uint64_t> settleUs_{0}, encodeUs_{0}, inferUs_{0}, h2dUs_{0};
  std::atomic<uint64_t> computeUs_{0}, d2hUs_{0}, overlapUs_{0};
  std::atomic<uint64_t> dispatchUs_{0}, detachUs_{0}, deliverUs_{0};
  std::atomic<uint64_t> graphForwards_{0};
};
