#include "checkpoint.h"
#include "replay_budget.h"
#include "gradient_probe.h"
#include "constants.h"
#include "ctpl.h"
#include "dnn.h"
#include "mcts.h"
#include "move_gen.h"
#include "predictor.h"
#include <memory>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <ATen/Context.h>
#include <atomic>
#include <charconv>
#include <c10/core/Device.h>
#include <c10/core/DeviceType.h>
#include <chrono>
#include <cmath>
#include <ctime>
#include <cstddef>
#include <deque>
#include <exception>
#include <filesystem>
#include <future>
#include <iostream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <torch/cuda.h>
#include <torch/torch.h>
#include <utility>
#include <vector>
#include <fstream>

static constexpr int TOTAL_GAMES = 100000;         // self-play games to run
static constexpr size_t REPLAY_CAPACITY = 5000000;  // positions kept
static constexpr size_t TRAIN_MIN_SAMPLES = 500000;  // wait for this many first
static constexpr int64_t TRAIN_BATCH_SIZE = 256;
static constexpr int TRAIN_PUBLISH_EVERY = 100;    // steps between publishes
static constexpr int TRAIN_CHECKPOINT_EVERY = 1000;
static constexpr double LEARNING_RATE = 0.001;

// Frequently-tuned knobs, overridable on the command line (see main()).
// Model-size and structural parameters stay compile-time in constants.h.
struct Config {
  int totalGames = TOTAL_GAMES;
  size_t replayCapacity = REPLAY_CAPACITY;
  size_t trainMinSamples = TRAIN_MIN_SAMPLES;
  int64_t trainBatchSize = TRAIN_BATCH_SIZE;
  int parallelGames = PARALLEL_GAMES;
  int simulations = SIMULATIONS; // per-move MCTS search budget
  double learningRate = LEARNING_RATE;
  float cPuct = 3.0f;
  float priorTemperature = 5.0f;
  bool rootNoise = true;
  bool legalPolicyLoss = true;
  uint64_t replayDrawsPerPosition = 4;
  std::string initCheckpoint;
  int gradientProbeBatches = 0;
  int maxTrainSteps = 0;  // optional matched optimizer budget for experiments
  unsigned seed = std::random_device{}();
};

struct State {
  Midnight::Position position;
  float value;
};

class ReplayBuffer {
public:
  ReplayBuffer(size_t capacity, uint64_t drawsPerPosition)
      : capacity_(capacity), budget_(drawsPerPosition) {}

  void add(std::vector<Sample> &&samples) {
    std::lock_guard<std::mutex> lock(mutex_);
    budget_.add(samples.size());
    for (Sample &sample : samples) {
      data_.push_back(std::move(sample));
      if (data_.size() > capacity_) {
        data_.pop_front();
      }
    }
  }

  size_t size() {
    std::lock_guard<std::mutex> lock(mutex_);
    return data_.size();
  }

  std::vector<Sample> sample(size_t n, std::mt19937_64 &rng) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<Sample> out;
    if (data_.empty() || !budget_.charge(n)) {
      return out;
    }
    out.reserve(n);
    std::uniform_int_distribution<size_t> pick(0, data_.size() - 1);
    for (size_t i = 0; i < n; i++) {
      out.push_back(data_[pick(rng)]);
    }
    return out;
  }

  std::pair<uint64_t, uint64_t> counts() {
    std::lock_guard<std::mutex> lock(mutex_);
    return {budget_.added(), budget_.drawn()};
  }

private:
  std::mutex mutex_;
  std::deque<Sample> data_;
  const size_t capacity_;
  ReplayBudget budget_;
};

struct SharedWeights {
  std::mutex mutex;
  DNN model;
  std::atomic<int> version{0};
};

// Shared counters for the training log; self-play workers increment,
// trainLoop samples them each step and on exit.
struct TrainingStats {
  std::atomic<int64_t> gamesCompleted{0};  // games that reached a terminal
  std::atomic<int64_t> gamesDrawn{0};      // terminal value 0 (stalemate,
                                           // fifty-move, threefold,
                                           // insufficient material)
  std::atomic<int64_t> gamesAborted{0};    // ended with no terminal (no
                                           // selectable move)
  std::atomic<int64_t> pliesPlayed{0};     // plies of completed games
};

// Log per-predictor wave statistics (batch sizes actually reaching the
// model, settle/encode/infer time, positions per second).
static void reportPredictorStats(
    std::ostream &out,
    const std::vector<std::unique_ptr<Predictor>> &predictors,
    double elapsed) {
  for (size_t i = 0; i < predictors.size(); i++) {
    const PredictorStatsSnapshot ps = predictors[i]->stats();
    const uint64_t forwards = ps.forwards;
    const uint64_t positions = ps.positions;
    const uint64_t avgBatch = forwards ? positions / forwards : 0;
    const double waveMs =
        forwards
            ? static_cast<double>(ps.settleUs + ps.encodeUs + ps.inferUs) /
                  (1000.0 * static_cast<double>(forwards))
            : 0.0;
    out << "# predictor[" << i << "] mode=" << (ps.pipelined ? "pipeline" : "serial")
        << " forwards=" << forwards
        << " positions=" << positions << " avg_batch=" << avgBatch
        << " min_batch=" << (forwards ? ps.minBatch : 0)
        << " max_batch=" << ps.maxBatch
        << " target_batch=" << ps.targetBatch
        << " pending=" << ps.pending
        << " wave_ms=" << waveMs
        << " (settle="
        << (forwards ? ps.settleUs / (1000.0 * static_cast<double>(forwards))
                     : 0.0)
        << " encode="
        << (forwards ? ps.encodeUs / (1000.0 * static_cast<double>(forwards))
                     : 0.0)
        << " infer="
        << (forwards ? ps.inferUs / (1000.0 * static_cast<double>(forwards))
                     : 0.0)
        << ") pos_per_s="
        << (elapsed > 0.0 ? positions / elapsed : 0.0);
    if (ps.pipelined) {
      out << " h2d_ms=" << ps.h2dUs / 1000.0
          << " compute_ms=" << ps.computeUs / 1000.0
          << " d2h_ms=" << ps.d2hUs / 1000.0
          << " copy_compute_overlap_ms=" << ps.overlapUs / 1000.0
          << " h2d_overlap_pct="
          << (ps.h2dUs ? 100.0 * ps.overlapUs / ps.h2dUs : 0.0)
          << " dispatch_ms=" << ps.dispatchUs / 1000.0
          << " detach_ms=" << ps.detachUs / 1000.0
          << " deliver_ms=" << ps.deliverUs / 1000.0
          << " graph_batches=" << ps.graphForwards;
    }
    out << '\n';
  }
}

static void publishWeights(DNN &trained, SharedWeights &shared) {
  std::lock_guard<std::mutex> lock(shared.mutex);
  copyWeights(trained, shared.model);
  shared.version.fetch_add(1);
}

static void syncWeights(SharedWeights &shared, Predictor &predictor,
                        int &localVersion) {
  if (shared.version.load() == localVersion) {
    return;
  }
  std::lock_guard<std::mutex> lock(shared.mutex);
  predictor.publishWeights(shared.model);
  localVersion = shared.version.load();
}

// Evaluation readers must see a complete old or new checkpoint, never a partial write.
static void saveCheckpoint(DNN &model) {
  saveNetworkCheckpoint(model, "checkpoint.tmp.pt");
  std::filesystem::rename("checkpoint.tmp.pt", "checkpoint.pt");
}

static void trainLoop(ReplayBuffer &buffer, SharedWeights &shared,
                      const torch::Device device, const std::atomic<bool> &stop,
                      const std::atomic<bool> &cancel,
                      TrainingStats &stats,
                      const std::vector<std::unique_ptr<Predictor>>
                          &predictors,
                      const Config &cfg) {
  DNN model;
  model->to(device);
  model->train();
  copyWeights(shared.model, model);

  torch::optim::SGD optimizer(
      model->parameters(),
      torch::optim::SGDOptions(cfg.learningRate).momentum(0.9).weight_decay(1e-4));

  std::mt19937_64 rng(cfg.seed);
  int step = 0;

  // CSV training log, one row per completed train step plus event markers
  // and a final run summary. Rewritten at the start of each run.
  std::ofstream logFile("training.log", std::ios::out | std::ios::trunc);
  if (!logFile) {
    std::cerr << "warning: could not open training.log" << std::endl;
  }
  const auto runStart = std::chrono::steady_clock::now();
  if (logFile) {
    logFile << "# chess-dnn training run " << std::time(nullptr)
            << " total_games=" << cfg.totalGames
            << " replay_capacity=" << cfg.replayCapacity
            << " batch=" << cfg.trainBatchSize
            << " min_samples=" << cfg.trainMinSamples
            << " lr=" << cfg.learningRate
            << " simulations=" << cfg.simulations
            << " parallel_games=" << cfg.parallelGames
            << " c_puct=" << cfg.cPuct
            << " prior_temperature=" << cfg.priorTemperature
            << " root_noise=" << cfg.rootNoise
            << " legal_policy_loss=" << cfg.legalPolicyLoss
            << " replay_draws_per_position=" << cfg.replayDrawsPerPosition
            << " max_train_steps=" << cfg.maxTrainSteps
            << " seed=" << cfg.seed
            << " device=" << device.str() << '\n';
    logFile << "step,policy_loss,value_loss,total_loss,grad_norm,"
               "games_completed,games_aborted,draw_rate,"
               "avg_plies_per_game,replay_samples,replay_fill_pct,"
               "elapsed_s,games_per_s,total_positions,total_draws\n";
    logFile.flush();
  }
  std::ofstream gradientLog;
  if (cfg.gradientProbeBatches) {
    gradientLog.open("gradient-probe.csv");
    if (!gradientLog) throw std::runtime_error("cannot open gradient-probe.csv");
    gradientLog << "step,mode,objective,ce,mse,illegal_mass,value_saturation,"
                   "policy_trunk,policy_head,value_trunk,value_head,trunk_dot,total_norm\n";
  }
  bool reportedReady = false;
  bool attempted = false;
  int fillTick = 0;

  // After the last game, consume remaining credits if bounded. An unbounded
  // control cannot be drained; allow its final warmup-crossing batch only.
  while (!cancel.load() && (!stop.load() || cfg.replayDrawsPerPosition || !attempted)) {
    const bool finished = stop.load();
    if (cfg.maxTrainSteps && step >= cfg.maxTrainSteps) {
      if (finished) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      continue;
    }
    if (buffer.size() < cfg.trainMinSamples) {
      if (finished) break;
      if (!reportedReady && logFile) {
        logFile << "# replay buffer filling: " << buffer.size() << "/"
                << cfg.trainMinSamples << " samples (train waits below this)"
                << '\n';
      }
      // Report live predictor queue usage every ~10 s while filling so the
      // adaptive batch target and queue depth are visible in the log.
      if (logFile && (fillTick++ % 50 == 0)) {
        const double elapsed =
            std::chrono::duration<double>(
                std::chrono::steady_clock::now() - runStart)
                .count();
        reportPredictorStats(logFile, predictors, elapsed);
      }
      logFile.flush();
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      continue;
    }
    if (!reportedReady) {
      reportedReady = true;
      if (logFile) {
        logFile << "# replay buffer reached min size: " << buffer.size()
                << " samples; training starts" << '\n';
        logFile.flush();
      }
    }

    std::vector<Sample> batch = buffer.sample(cfg.trainBatchSize, rng);
    if (batch.empty()) {
      if (finished) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
      continue;
    }

    attempted = true;
    const auto n = static_cast<int64_t>(batch.size());
    std::vector<torch::Tensor> inputs;
    inputs.reserve(n);
    for (const auto &sample : batch) {
      inputs.push_back(expandFeatures(sample.input, torch::kCPU));
    }
    auto input = torch::stack(inputs).to(device);
    const auto targets = makeTrainingTargets(batch, device);
    Eval out = model->forward(input);
    const auto policy = out.policy.reshape({n, POLICY_SIZE});
    const auto value = out.value.reshape({n});
    auto policyLoss = policyCrossEntropy(policy, targets, cfg.legalPolicyLoss);
    auto valueLoss = torch::mse_loss(value, targets.value);
    torch::Tensor loss = policyLoss + valueLoss;

    if (!std::isfinite(loss.item<float>())) {
      std::cerr << "skipping train step: non-finite loss" << std::endl;
      continue;
    }

    if (step < cfg.gradientProbeBatches) {
      probeGradients(model, out, targets, step + 1, "train", gradientLog);
      model->eval();
      probeGradients(model, model->forward(input), targets, step + 1, "eval", gradientLog);
      model->train();
      gradientLog.flush();
    }
    optimizer.zero_grad();
    loss.backward();
    const double gradNorm =
        torch::nn::utils::clip_grad_norm_(model->parameters(), 1.0);
    if (!std::isfinite(gradNorm)) {
      std::cerr << "skipping train step: non-finite gradient" << std::endl;
      optimizer.zero_grad();
      continue;
    }
    if (cancel.load()) break;
    optimizer.step();
    step++;

    if (logFile) {
      const int64_t gc = stats.gamesCompleted.load();
      const double drawRate =
          gc > 0 ? static_cast<double>(stats.gamesDrawn.load()) / gc : 0.0;
      const double avgPlies =
          gc > 0 ? static_cast<double>(stats.pliesPlayed.load()) / gc : 0.0;
      const double elapsed =
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        runStart)
              .count();
      const auto [added, drawn] = buffer.counts();
      logFile << step << ',' << policyLoss.item<float>() << ','
              << valueLoss.item<float>() << ',' << loss.item<float>() << ','
              << gradNorm << ',' << gc << ','
              << stats.gamesAborted.load() << ',' << drawRate << ','
              << avgPlies << ',' << buffer.size() << ','
              << (100.0 * static_cast<double>(buffer.size()) /
                  static_cast<double>(cfg.replayCapacity))
              << ',' << elapsed << ',' << (elapsed > 0 ? gc / elapsed : 0.0)
              << ',' << added << ',' << drawn << '\n';
      logFile.flush();
    }

    if (step % TRAIN_PUBLISH_EVERY == 0) {
      publishWeights(model, shared);
      std::cout << "train step " << step
                << " policy loss " << policyLoss.item<float>()
                << " value loss " << valueLoss.item<float>() << std::endl;
      const double elapsed =
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        runStart)
              .count();
      reportPredictorStats(std::cout, predictors, elapsed);
      if (logFile) {
        reportPredictorStats(logFile, predictors, elapsed);
      }
    }
    if (!cancel.load() && step % TRAIN_CHECKPOINT_EVERY == 0) {
      saveCheckpoint(model);
      if (logFile) {
        logFile << "# checkpoint.pt saved at step " << step << '\n';
        logFile.flush();
      }
    }

  }

  if (cancel.load()) {
    if (logFile) logFile << "# training cancelled; final checkpoint not written\n";
    return;
  }

  if (logFile) {
    const int64_t gc = stats.gamesCompleted.load();
    const double drawRate =
        gc > 0 ? static_cast<double>(stats.gamesDrawn.load()) / gc : 0.0;
    const double avgPlies =
        gc > 0 ? static_cast<double>(stats.pliesPlayed.load()) / gc : 0.0;
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      runStart)
            .count();
    logFile << "# run end: train_steps=" << step
            << " games_completed=" << gc
            << " drawn=" << stats.gamesDrawn.load()
            << " aborted=" << stats.gamesAborted.load()
            << " draw_rate=" << drawRate
            << " avg_plies_per_game=" << avgPlies
            << " elapsed_s=" << elapsed
            << " games_per_s=" << (elapsed > 0 ? gc / elapsed : 0.0) << '\n';
    reportPredictorStats(logFile, predictors, elapsed);
    logFile.flush();
  }
  {
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      runStart)
            .count();
    reportPredictorStats(std::cout, predictors, elapsed);
  }

  if (step == 0) {
    throw std::runtime_error("No optimizer steps completed; checkpoint not written");
  }
  publishWeights(model, shared);
  saveCheckpoint(model);
}

static void playGame(Predictor &predictor, ReplayBuffer &buffer,
                     TrainingStats &stats, const Config &cfg, std::mt19937_64 &rng,
                     const std::atomic<bool> &cancelGames) {
  GlobalData g(predictor.device(), &predictor);
  g.simulations = cfg.simulations;
  g.cPuct = cfg.cPuct;
  g.priorTemperature = cfg.priorTemperature;
  g.rootNoise = cfg.rootNoise;
  g.gameRng = &rng;
  auto tree = std::make_unique<Node>(nullptr, std::set<Node *>{},
                                     Midnight::Position(Midnight::START_FEN));
  Node *root = tree.get();

  float temperature = 1.0f;
  std::vector<Sample> samples; // one per ply, in game order

  while (!isTerminal(root->board())) {
    if (cancelGames.load()) return;
    Node *selected = getNextMove(root, temperature, g);
    if (selected == nullptr) {
      break; // nothing to play
    }

    samples.push_back(makeSample(root));

    root->pruneExcept(selected);
    root = selected;

    // Assumes TEMPERATURE_DECAY is a factor below 1 (e.g. 0.97).
    temperature *= TEMPERATURE_DECAY;
  }

  if (isTerminal(root->board())) {
    const float z = terminalValue(root->board());
    stats.gamesCompleted.fetch_add(1);
    stats.pliesPlayed.fetch_add(static_cast<int64_t>(samples.size()));
    if (z == 0.0f) {
      stats.gamesDrawn.fetch_add(1);
    }
    const size_t plies = samples.size();

    std::vector<Sample> usable;
    usable.reserve(plies);
    for (size_t t = 0; t < plies; t++) {
      Sample &sample = samples[t];
      if (sample.policy.empty()) {
        continue;
      }
      sample.value = ((plies - t) % 2 == 0) ? z : -z;
      usable.push_back(std::move(sample));
    }
    buffer.add(std::move(usable));
  } else {
    stats.gamesAborted.fetch_add(1);
  }
}

static void selfPlayWorker(ReplayBuffer &buffer, SharedWeights &shared,
                           std::atomic<int> &gamesStarted,
                           const std::atomic<bool> &cancelGames,
                           Predictor &predictor, TrainingStats &stats,
                           const Config &cfg) {
  int version = -1;
  while (!cancelGames.load()) {
    const int game = gamesStarted.fetch_add(1);
    if (game >= cfg.totalGames) break;
    std::seed_seq seeds{cfg.seed, static_cast<unsigned>(game)};
    std::mt19937_64 rng(seeds);
    syncWeights(shared, predictor, version);
    playGame(predictor, buffer, stats, cfg, rng, cancelGames);
  }
}

template <typename T>
static void parsePositive(std::string_view flag, std::string_view text, T &value) {
  const auto end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end || value <= 0 ||
      !std::isfinite(static_cast<double>(value))) {
    throw std::invalid_argument(std::string(flag) + " expects a positive number");
  }
}

static bool parseToggle(std::string_view value) {
  if (value == "1") return true;
  if (value == "0") return false;
  throw std::invalid_argument("boolean flags expect 0 or 1");
}

static Config parseConfig(int argc, char **argv) {
  Config cfg;
  for (int i = 1; i < argc; i += 2) {
    const std::string_view flag = argv[i];
    if (i + 1 == argc) throw std::invalid_argument(std::string(flag) + " needs a value");
    const std::string_view value = argv[i + 1];
    if (flag == "--total-games") parsePositive(flag, value, cfg.totalGames);
    else if (flag == "--par-games") parsePositive(flag, value, cfg.parallelGames);
    else if (flag == "--simulations") parsePositive(flag, value, cfg.simulations);
    else if (flag == "--min-samples") parsePositive(flag, value, cfg.trainMinSamples);
    else if (flag == "--train-batch") parsePositive(flag, value, cfg.trainBatchSize);
    else if (flag == "--replay-capacity") parsePositive(flag, value, cfg.replayCapacity);
    else if (flag == "--lr") parsePositive(flag, value, cfg.learningRate);
    else if (flag == "--c-puct") parsePositive(flag, value, cfg.cPuct);
    else if (flag == "--prior-temperature") parsePositive(flag, value, cfg.priorTemperature);
    else if (flag == "--root-noise") cfg.rootNoise = parseToggle(value);
    else if (flag == "--legal-policy-loss") cfg.legalPolicyLoss = parseToggle(value);
    else if (flag == "--replay-draws-per-position") {
      cfg.replayDrawsPerPosition = 0;
      if (value != "0") parsePositive(flag, value, cfg.replayDrawsPerPosition);
    }
    else if (flag == "--init-checkpoint") cfg.initCheckpoint = value;
    else if (flag == "--gradient-probe-batches") parsePositive(flag, value, cfg.gradientProbeBatches);
    else if (flag == "--max-train-steps") parsePositive(flag, value, cfg.maxTrainSteps);
    else if (flag == "--seed") parsePositive(flag, value, cfg.seed);
    else throw std::invalid_argument("Unknown option: " + std::string(flag));
  }
  if (cfg.trainMinSamples > cfg.replayCapacity) {
    throw std::invalid_argument("--min-samples cannot exceed --replay-capacity");
  }
  if (cfg.simulations < 2) {
    throw std::invalid_argument("--simulations must be at least 2 for training");
  }
  return cfg;
}

int main(int argc, char **argv) {
  // Bounded glibc malloc arenas: the parallel game workers churn small
  // allocations (per-descend move lists), and unbounded per-thread
  // arenas retain freed memory as RSS that never returns to the OS.
  // Without this, self-play RSS grows multi-GB (measured 28+ GB).
#ifdef __GLIBC__
  mallopt(M_ARENA_MAX, 4);
#endif
  if (argc > 1 && std::string(argv[1]) == "--help") {
    std::cout << "usage: train [--total-games N] [--par-games N]"
                 " [--simulations N] [--min-samples N] [--train-batch N]"
                 " [--replay-capacity N] [--lr 1e-3]\n"
                 " [--c-puct 3] [--prior-temperature 5] [--root-noise 1]"
                 " [--legal-policy-loss 1] [--replay-draws-per-position 4 (0=unlimited)]\n"
                 " [--init-checkpoint FILE] [--seed N] [--gradient-probe-batches N] [--max-train-steps N]\n";
    return 0;
  }

  Config cfg;
  try {
    cfg = parseConfig(argc, argv);
  } catch (const std::invalid_argument &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }

  torch::manual_seed(cfg.seed);
  ReplayBuffer buffer(cfg.replayCapacity, cfg.replayDrawsPerPosition);
  SharedWeights shared;
  try {
    if (!cfg.initCheckpoint.empty()) loadNetworkCheckpoint(shared.model, cfg.initCheckpoint);
  } catch (const std::exception &error) {
    std::cerr << "cannot initialize weights: " << error.what() << '\n';
    return 1;
  }

  std::atomic<bool> stopTraining{false};
  std::atomic<bool> cancelGames{false};
  std::atomic<int> gamesStarted{0};
  TrainingStats stats;

  torch::Device trainDevice = torch::kCPU;
  if (torch::cuda::is_available()) {
    trainDevice = torch::Device(torch::kCUDA, 0);
    at::globalContext().setBenchmarkCuDNN(false);
    at::globalContext().setAllowTF32CuDNN(true);
    at::globalContext().setAllowTF32CuBLAS(true);
  }

  // One central predictor per GPU (plus a CPU fallback); game workers no
  // longer own model copies.
  std::vector<std::unique_ptr<Predictor>> predictors;
  if (torch::cuda::is_available()) {
    const int64_t numGPUs = torch::getNumGPUs();
    for (int64_t i = 0; i < numGPUs; i++) {
      predictors.push_back(
          std::make_unique<Predictor>(torch::Device(torch::kCUDA, i)));
    }
  } else {
    predictors.push_back(std::make_unique<Predictor>(torch::kCPU));
  }

  std::future<void> trainer = std::async(std::launch::async, [&] {
    try {
      trainLoop(buffer, shared, trainDevice, stopTraining, cancelGames, stats, predictors,
                cfg);
    } catch (...) {
      cancelGames = true;
      throw;
    }
  });

  std::exception_ptr error;
  try {
    ctpl::thread_pool pool(cfg.parallelGames);
    std::vector<std::future<void>> games;
    for (int i = 0; i < cfg.parallelGames; i++) {
      games.push_back(pool.push([&, i](int) {
        try {
          selfPlayWorker(buffer, shared, gamesStarted, cancelGames,
                         *predictors[i % predictors.size()], stats, cfg);
        } catch (...) {
          cancelGames = true;
          throw;
        }
      }));
    }

    for (std::future<void> &game : games) {
      game.get();
    }
  } catch (...) {
    cancelGames = true;
    error = std::current_exception();
  }

  for (auto &predictor : predictors) {
    predictor->stop();  // drains any remaining queued requests
  }

  stopTraining = true;
  try {
    trainer.get();
  } catch (...) {
    if (!error) error = std::current_exception();
  }
  if (error) {
    try {
      std::rethrow_exception(error);
    } catch (const std::exception &failure) {
      std::cerr << "Training failed: " << failure.what() << '\n';
      return 1;
    }
  }
  return 0;
}
