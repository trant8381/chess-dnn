#include "checkpoint.h"
#include "predictor.h"
#include "create_state.h"
#ifdef HAS_CUDA
#include "create_state_fast.h"
#endif
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace {
using namespace std::chrono_literals;

bool usePipeline(const torch::Device &device) {
#ifdef HAS_CUDA
  const char *mode = std::getenv("PREDICTOR_PIPELINE");
  return device.is_cuda() && (!mode || std::string_view(mode) != "0");
#else
  (void)device;
  return false;
#endif
}

size_t batchSize(const torch::Device &device) {
  const char *setting = std::getenv("PREDICTOR_BATCH_SIZE");
  if (!setting)
    return device.is_cuda() ? 128 : 64;
  const std::string_view text(setting);
  size_t cap = 0;
  const auto end = text.data() + text.size();
  const auto parsed = std::from_chars(text.data(), end, cap);
  if (parsed.ec != std::errc{} || parsed.ptr != end || cap == 0 || cap > 1024) {
    throw std::invalid_argument("PREDICTOR_BATCH_SIZE must be in [1, 1024]");
  }
  return cap;
}

std::string timelinePath(bool pipelined, const torch::Device &device) {
  const char *prefix = std::getenv("PREDICTOR_TIMELINE");
  if (!pipelined || !prefix || !*prefix)
    return {};
  return std::string(prefix) + ".cuda" + std::to_string(device.index());
}

uint64_t us(std::chrono::steady_clock::duration duration) {
  return std::chrono::duration_cast<std::chrono::microseconds>(duration)
      .count();
}
} // namespace

Predictor::Predictor(const torch::Device &device)
    : device_(device), pipelined_(usePipeline(device)),
      batchSize_(batchSize(device)),
      timelinePath_(timelinePath(pipelined_, device)) {
  if (!timelinePath_.empty())
    requests_.enableDepthTrace();
  model_->to(device_);
  model_->eval();
  worker_ = std::thread(&Predictor::run, this);
}

Predictor::~Predictor() {
  stop();
  worker_.join();
}

void Request::deliver(const std::shared_ptr<const PredictionBatch> &batch,
                      int64_t row, bool compact) {
  if (compact || policyIndices.empty()) {
    const auto width = compact ? static_cast<int64_t>(policyIndices.size())
                               : batch->policies.size(1);
    promise.set_value(Prediction{batch, row, width});
    return;
  }
  auto policy = batch->policies.select(0, row)
                    .index_select(0, torch::tensor(policyIndices, torch::kInt64))
                    .unsqueeze(0);
  const auto width = policy.size(1);
  auto selected = std::make_shared<const PredictionBatch>(PredictionBatch{
      batch->values.narrow(0, row, 1), std::move(policy)});
  promise.set_value(Prediction{std::move(selected), 0, width});
}

std::shared_ptr<Request> Predictor::enqueue(Node *node,
                                            std::vector<int64_t> policyIndices,
                                            std::vector<Midnight::Move> legalMoves) {
  const int64_t count = POLICY_SIZE;
  for (const auto index : policyIndices) {
    if (index < 0 || index >= count)
      throw std::out_of_range("policy index outside model output");
  }
  // The predictor thread only reads positions; finish lazy materialization
  // on the submitting thread before publishing the request.
  if (node)
    (void)node->board();
  auto request = std::make_shared<Request>(node, std::move(policyIndices),
                                          std::move(legalMoves));
  requests_.push(request,
                 timelinePath_.empty() ? nullptr : &request->enqueuedAt);
  return request;
}

void Predictor::publishWeights(const DNN &src) {
  std::lock_guard lock(weightsMutex_);
  copyWeights(src, stagedModel_);
  weightsPending_ = true;
}

void Predictor::loadCheckpoint(const std::string &path) {
  DNN loaded;
  loadNetworkCheckpoint(loaded, path);
  publishWeights(loaded);
}

void Predictor::applyWeights() {
  std::lock_guard lock(weightsMutex_);
  if (!weightsPending_)
    return;
  // The source is CPU-owned; use blocking copies before releasing it back to
  // publishers. Only the dispatcher writes the live model, on its CUDA stream.
  copyWeights(stagedModel_, model_);
  weightsPending_ = false;
}

void Predictor::stop() { requests_.close(); }

void Predictor::failWave(Wave &wave, const std::exception_ptr &error) noexcept {
  for (const auto &request : wave) {
    try {
      request->promise.set_exception(error);
    } catch (const std::future_error &) {
      // A request that was fulfilled before a worker failed is already done.
    }
  }
  wave.clear();
}

void Predictor::recordBatch(size_t count) {
  constexpr auto order = std::memory_order_relaxed;
  forwards_.fetch_add(1, order);
  positions_.fetch_add(count, order);
  const auto low = minBatch_.load(order);
  if (!low || count < low)
    minBatch_.store(count, order);
  if (count > maxBatch_.load(order))
    maxBatch_.store(count, order);
}

PredictorStatsSnapshot Predictor::stats() const {
  constexpr auto order = std::memory_order_relaxed;
  return {forwards_.load(order),
          positions_.load(order),
          minBatch_.load(order),
          maxBatch_.load(order),
          batchSize_,
          settleUs_.load(order),
          encodeUs_.load(order),
          inferUs_.load(order),
          requests_.size(),
          h2dUs_.load(order),
          computeUs_.load(order),
          d2hUs_.load(order),
          overlapUs_.load(order),
          pipelined_,
          dispatchUs_.load(order),
          detachUs_.load(order),
          deliverUs_.load(order),
          graphForwards_.load(order)};
}

void Predictor::run() {
  torch::NoGradGuard noGrad;
  try {
#ifdef HAS_CUDA
    if (pipelined_) {
      runCuda();
      return;
    }
#endif
    runSerial();
  } catch (...) {
    stop();
    const auto error = std::current_exception();
    Wave pending;
    while (true) {
      requests_.take(pending, batchSize_, 0us, true);
      if (pending.empty())
        return;
      failWave(pending, error);
    }
  }
}

void Predictor::runSerial() {
  const bool verbose = std::getenv("PREDICTOR_VERBOSE") != nullptr;
  Wave wave;
  wave.reserve(batchSize_);
  while (true) {
    const auto settle = requests_.take(wave, batchSize_, 500us, true);
    if (wave.empty())
      return;
    try {
      const auto count = static_cast<int64_t>(wave.size());
      applyWeights();
      const auto start = Clock::now();
      torch::Tensor input;
#ifdef HAS_CUDA
      if (device_.is_cuda()) {
        std::vector<Node *> nodes;
        nodes.reserve(wave.size());
        for (const auto &req : wave)
          nodes.push_back(req->node);
        input = createStateFast(nodes, device_);
      } else
#endif
      {
        std::vector<torch::Tensor> rows;
        rows.reserve(wave.size());
        for (const auto &req : wave)
          rows.push_back(createState(req->node, torch::kCPU));
        input = torch::stack(rows).to(device_);
      }
      const auto encoded = Clock::now();
      recordBatch(wave.size());
      auto output = model_->forward(input);
      auto batch = std::make_shared<const PredictionBatch>(PredictionBatch{
          output.value.reshape({count}).to(torch::kCPU),
          output.policy.to(torch::kCPU).contiguous()});
      const auto ready = Clock::now();
      for (size_t i = 0; i < wave.size(); ++i)
        wave[i]->deliver(batch, i, false);
      settleUs_.fetch_add(us(settle), std::memory_order_relaxed);
      encodeUs_.fetch_add(us(encoded - start), std::memory_order_relaxed);
      inferUs_.fetch_add(us(ready - encoded), std::memory_order_relaxed);
      deliverUs_.fetch_add(us(Clock::now() - ready), std::memory_order_relaxed);
      if (verbose) {
        std::fprintf(
            stderr,
            "wave n=%zu settle=%.2fms encode=%.2fms infer=%.2fms target=%zu\n",
            wave.size(), us(settle) / 1000.0, us(encoded - start) / 1000.0,
            us(ready - encoded) / 1000.0, batchSize_);
      }
      wave.clear();
    } catch (...) {
      failWave(wave, std::current_exception());
      throw;
    }
  }
}
