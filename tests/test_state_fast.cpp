// CUDA-only: createStateFast (bit-plane kernels) must produce bit-identical
// inputs to the CPU createState encoder for the same nodes.
#include "test_util.h"
#include "create_state_fast.h"
#include "expand_state.cuh"
#include <algorithm>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

int main() {
  if (!torch::cuda::is_available()) return 77;
  const torch::Device dev(torch::kCUDA, 0);

  const std::string fens[] = {
      START_FEN,
      "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
      "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
      "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 6 4",
      "r3k2r/8/8/8/8/8/8/R3K2R w Qk - 9 12",
      "r3k2r/8/8/8/8/8/8/R3K2R b Kq - 41 34",
  };
  std::vector<Node *> nodes;
  for (const std::string &f : fens) nodes.push_back(testutil::makeNode(f));

  auto cpuPlanes = [](Node *n) {
    return createState(constructHistory(n), torch::kCPU);
  };

  // single-node calls: exact equality with the CPU encoder
  for (size_t i = 0; i < nodes.size(); i++) {
    Node *n = nodes[i];
    torch::Tensor gpu = createStateFast({n}, dev).to(torch::kCPU);
    torch::Tensor cpu = cpuPlanes(n).unsqueeze(0);
    REQUIRE(gpu.sizes() == cpu.sizes());
    const torch::Tensor diff = (gpu - cpu).abs();
    const float maxDiff = diff.max().item<float>();
    if (maxDiff != 0.0f) {
      const int64_t flat = diff.reshape({-1}).argmax().item<int64_t>();
      printf("node %zu fen=%s maxDiff=%g flat=%ld plane=%ld r=%ld f=%ld\n",
             i, fens[i].c_str(), maxDiff, static_cast<long>(flat),
             static_cast<long>(flat / 64), static_cast<long>((flat % 64) / 8),
             static_cast<long>(flat % 8));
      printf("gpu=%g cpu=%g\n",
             static_cast<double>(gpu.reshape({-1})[flat].item<float>()),
             static_cast<double>(cpu.reshape({-1})[flat].item<float>()));
    }
    REQUIRE(maxDiff == 0.0f);
  }

  // Mix unrelated nodes with real move history, beyond one 64-node batch.
  std::vector<Node *> big;
  for (int i = 0; i < 64; i++) big.push_back(nodes[i % nodes.size()]);
  std::set<Node *> empty;
  Midnight::Position position(START_FEN);
  auto history = std::make_unique<Node>(nullptr, empty, position);
  Node *leaf = history.get();
  auto add = [&](Midnight::Move m) {
    if (position.turn() == WHITE) position.play<WHITE>(m);
    else position.play<BLACK>(m);
    auto child = std::make_unique<Node>(leaf, empty, position);
    leaf->children.insert(child.get());
    leaf = child.release();
    big.push_back(leaf);
  };
  for (int i = 0; i < 2; ++i) {
    add(Midnight::Move(Midnight::g1, Midnight::f3));
    add(Midnight::Move(Midnight::g8, Midnight::f6));
    add(Midnight::Move(Midnight::f3, Midnight::g1));
    add(Midnight::Move(Midnight::f6, Midnight::g8));
  }
  REQUIRE(leaf->position.has_repetition(Midnight::Position::THREE_FOLD));
  std::vector<torch::Tensor> singles;
  for (Node *n : big) singles.push_back(cpuPlanes(n));
  torch::Tensor cpuB = torch::stack(singles);
  const auto checkBatch = [&](const torch::Device &device) {
    const auto gpu = createStateFast(big, device);
    REQUIRE_EQ(gpu.device(), device);
    REQUIRE(gpu.to(torch::kCPU).equal(cpuB));
    REQUIRE(createStateFast({}, device).sizes() ==
            torch::IntArrayRef({0, INPUT_PLANES, 8, 8}));
  };
  const c10::cuda::CUDAGuard deviceZero(dev);
  for (int i = 0; i < std::min<int64_t>(torch::cuda::device_count(), 2); ++i) {
    const torch::Device device(torch::kCUDA, i);
    checkBatch(device); // GPU 1 must work even while GPU 0 is current.
    REQUIRE_EQ(c10::cuda::current_device(), 0);
    const auto compute = c10::cuda::getStreamFromPool(false, i);
    const c10::cuda::CUDAStreamGuard stream(compute);
    checkBatch(device);

    // The pipeline's fused expansion has the same exact contract as the
    // serial CUDA encoder, including repetitions and all scalar planes.
    constexpr long binaryPlanes = HISTORY_BOARDS * 14;
    constexpr long scalarPlanes = INPUT_PLANES - binaryPlanes;
    const long n = big.size();
    const auto pinned = torch::TensorOptions().pinned_memory(true);
    auto bits = torch::empty({n, binaryPlanes}, pinned.dtype(torch::kUInt64));
    auto scalars = torch::empty({n, scalarPlanes}, pinned.dtype(torch::kFloat32));
    for (long row = 0; row < n; ++row) {
      const auto features = encodeFeatures(big[row]);
      std::copy(features.bitboards.begin(), features.bitboards.end(),
                bits.data_ptr<uint64_t>() + row * binaryPlanes);
      std::copy(features.scalars.begin(), features.scalars.end(),
                scalars.data_ptr<float>() + row * scalarPlanes);
    }
    const auto deviceBits = bits.to(device, /*non_blocking=*/true);
    const auto deviceScalars = scalars.to(device, /*non_blocking=*/true);
    auto output = torch::empty_like(cpuB, cpuB.options().device(device));
    expandStateBatch(n, deviceBits.data_ptr<uint64_t>(),
                     deviceScalars.data_ptr<float>(), output.data_ptr<float>(),
                     compute.stream());
    REQUIRE(output.to(torch::kCPU).equal(cpuB));
  }

  for (Node *n : nodes) delete n;
  printf("test_state_fast OK\n");
  return 0;
}
