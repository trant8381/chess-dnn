#pragma once

#include "create_state.h"
#include "move_gen.h"
#include "node.h"
#include "predictor.h"
#include <unordered_set>

// Bound work between evaluations when PUCT repeatedly chooses terminals.
constexpr int MAX_DESCENTS = 500;

struct SearchStats {
  int evaluations = 0; // new requests submitted
  int batches = 0;     // nonempty per-game waves, not predictor forwards
  int useful = 0;      // evaluated nodes first visited by real PUCT
  int backups = 0;     // real descents, including terminal visits
};

struct GlobalData {
  uint32_t currBatchNum = 0;
  // This game's pending evaluations for the current collect epoch. Waves
  // may pipeline up to a few deep (see MAX_IN_FLIGHT_WAVES in mcts.cpp): a
  // worker pushes newly found unevaluated leaves here as it discovers them;
  // grouping them into forward passes is decided by the central predictor,
  // never by the game.
  std::vector<std::shared_ptr<Request>> requests;
  std::unordered_set<uint64_t> pendingHashes;
  Evaluator *predictor;
  [[maybe_unused]] const torch::Device device;
  // Runtime-tunable search budget; defaults to constants.h SIMULATIONS.
  int simulations = SIMULATIONS;

  // Zero preserves automatic pipelining. Explicit batches are barriers: no
  // selection for the next batch until this batch has been attached.
  size_t batchSize = 0;
  uint32_t virtualVisits = VL;
  bool virtualLoss = false;
  SearchStats stats;

  GlobalData(const torch::Device &_device, Evaluator *_predictor)
      : predictor(_predictor), device(_device) {};
};

static constexpr bool POLICY_IS_LOGITS = true;
struct Sample {
  StateFeatures input;
  std::vector<std::pair<int, float>> policy;
  float value = 0.0f;
};

Sample makeSample(Node *root);
float terminalValue(Midnight::Position &board);

Node *getNextMove(Node *node, float temperature, GlobalData &g);
bool isTerminal(Midnight::Position &board);
int policyIndex(Midnight::Position &board, Midnight::Move move);
std::vector<Midnight::Move> createMovelistVec(Midnight::Position board);
