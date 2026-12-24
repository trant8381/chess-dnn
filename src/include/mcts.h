#pragma once

#include "create_state.h"
#include "move_gen.h"
#include "node.h"
#include "predictor.h"
#include <random>

struct GlobalData {
  uint32_t currBatchNum = 0;
  // This game's pending evaluations for the current collect epoch. Waves
  // may pipeline up to a few deep (see MAX_IN_FLIGHT_WAVES in mcts.cpp): a
  // worker pushes newly found unevaluated leaves here as it discovers them;
  // grouping them into forward passes is decided by the central predictor,
  // never by the game.
  std::vector<std::shared_ptr<Request>> requests;
  Predictor *predictor;
  [[maybe_unused]] const torch::Device device;
  // Runtime-tunable search budget; defaults to constants.h SIMULATIONS.
  int simulations = SIMULATIONS;
  int lastEvaluations = 0;
  float cPuct = C_PUCT;
  float priorTemperature = 1.0f;
  bool rootNoise = false;  // self-play only
  std::mt19937_64 *gameRng = nullptr;

  GlobalData(const torch::Device &_device, Predictor *_predictor)
      : predictor(_predictor), device(_device) {};
};

static constexpr bool POLICY_IS_LOGITS = true;
struct Sample {
  StateFeatures input;
  // One entry per legal move, including legal moves with zero visits.
  std::vector<std::pair<int, float>> policy;
  float value = 0.0f;
};

Sample makeSample(Node *root);
float terminalValue(const Midnight::Position &board);

Node *getNextMove(Node *node, float temperature, GlobalData &g);
bool isTerminal(const Midnight::Position &board);
int policyIndex(const Midnight::Position &board, Midnight::Move move);
std::vector<Midnight::Move> createMovelistVec(const Midnight::Position &board);
