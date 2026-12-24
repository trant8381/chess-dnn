#pragma once
#include "mcts.h"

// Single descent and wave boundaries, exposed for search invariant tests.
float batchPUCT(Node *node, bool batchMode, GlobalData &g, float ownMean = 0.0f);
int collect(Node *root, GlobalData &g, int quota);
// Returns true when real replay reached another unknown leaf.
bool consumeWave(Node *root, GlobalData &g, size_t n);
