#include "checkpoint.h"
// Predictor queue: eval delivery, tensor shapes, correctness against a
// direct forward on the same weights, weight publishing, thread contention
// and stop() drain semantics. Runs on CPU and GPU (argv: cpu / gpu).
#include "test_util.h"
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <future>
#include <mutex>
#include <thread>

// A repeatable throughput probe: feed identical nodes, keep a bounded
// backlog, and exclude GPU/context warmup from the measured interval.
static int benchmark(const torch::Device &device, size_t positions,
                     size_t depth) {
  if (!positions || !depth)
    return 1;
  using Clock = std::chrono::steady_clock;
  torch::manual_seed(0);
  std::unique_ptr<Node> even(testutil::makeNode(Midnight::START_FEN));
  std::unique_ptr<Node> odd(
      testutil::makeNode("r3k2r/8/8/8/8/8/8/R3K2R b Kq - 9 12"));
  Predictor predictor(device);
  auto run = [&](size_t count) {
    std::deque<std::shared_ptr<Request>> requests;
    for (size_t i = 0; i < count; ++i) {
      requests.push_back(predictor.enqueue(i % 2 ? odd.get() : even.get()));
      if (requests.size() >= depth) {
        requests.front()->future.get();
        requests.pop_front();
      }
    }
    for (const auto &request : requests)
      request->future.get();
  };
  run(4096);
  const auto begin = predictor.stats();
  const auto start = Clock::now();
  run(positions);
  const double seconds =
      std::chrono::duration<double>(Clock::now() - start).count();
  const auto end = predictor.stats();
  const auto h2d = end.h2dUs - begin.h2dUs;
  const auto overlap = end.overlapUs - begin.overlapUs;
  printf(
      "benchmark mode=%s positions=%zu backlog=%zu batches=%lu seconds=%.3f "
      "pos_per_s=%.1f h2d_ms=%.2f compute_ms=%.2f d2h_ms=%.2f "
      "overlap_ms=%.2f overlap_pct=%.1f dispatch_ms=%.2f detach_ms=%.2f "
      "deliver_ms=%.2f graph_batches=%llu\n",
      end.pipelined ? "pipeline" : "serial", positions, depth,
      static_cast<unsigned long>(end.forwards - begin.forwards), seconds,
      positions / seconds, h2d / 1000.0,
      (end.computeUs - begin.computeUs) / 1000.0,
      (end.d2hUs - begin.d2hUs) / 1000.0, overlap / 1000.0,
      h2d ? 100.0 * overlap / h2d : 0.0,
      (end.dispatchUs - begin.dispatchUs) / 1000.0,
      (end.detachUs - begin.detachUs) / 1000.0,
      (end.deliverUs - begin.deliverUs) / 1000.0,
      static_cast<unsigned long long>(end.graphForwards - begin.graphForwards));
  return 0;
}

int main(int argc, char **argv) {
  torch::Device dev = testutil::pickDevice(argc, argv);
  if (dev.is_cuda() && !torch::cuda::is_available())
    return 77;
  printf("device: %s\n", dev.str().c_str());
  if (argc == 5 && std::string_view(argv[2]) == "--bench") {
    return benchmark(dev, std::stoull(argv[3]), std::stoull(argv[4]));
  }

  const std::string fens[] = {
      START_FEN,
      "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
      "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
      "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 6 4",
  };
  std::vector<Node *> nodes;
  for (const std::string &f : fens)
    nodes.push_back(testutil::makeChain(f, 4));
  const size_t nNodes = nodes.size();

  // Reference: CPU clone with the same weights (eval mode is deterministic).
  Predictor predictor(dev);
  DNN refModel;
  copyWeights(predictor.model(), refModel);
  refModel->to(torch::kCPU);
  refModel->eval();

  auto refEval = [&](Node *n) {
    torch::Tensor in =
        createState(constructHistory(n), torch::kCPU).unsqueeze(0);
    return refModel->forward(in);
  };

  // 1) single-wave round trip: every request resolves to a CPU Eval
  std::vector<std::shared_ptr<Request>> reqs;
  for (Node *n : nodes)
    reqs.push_back(predictor.enqueue(n));
  REQUIRE(predictor.pendingRequestCount() <= nNodes);
  std::vector<Eval> evals;
  for (auto &r : reqs)
    evals.push_back(r->future.get().asEval());
  REQUIRE_EQ(evals.size(), nNodes);
  for (size_t i = 0; i < evals.size(); i++) {
    REQUIRE(evals[i].value.device() == torch::kCPU);
    REQUIRE_EQ(evals[i].value.numel(), 1L);
    REQUIRE(evals[i].policy.device() == torch::kCPU);
    REQUIRE(evals[i].policy.sizes() == torch::IntArrayRef({4672}));
    REQUIRE(std::isfinite(evals[i].value.item<float>()));
  }
  REQUIRE_EQ(predictor.pendingRequestCount(), 0UL);

  // 2) queue results match a direct forward on the same weights
  for (size_t i = 0; i < evals.size(); i++) {
    Eval ref = refEval(nodes[i]);
    torch::Tensor pr = ref.policy.to(torch::kCPU).reshape({-1}).contiguous();
    torch::Tensor pg = evals[i].policy.reshape({-1});
    REQUIRE(pr.sizes() == pg.sizes());
    REQUIRE(std::fabs(evals[i].value.item<float>() - ref.value.item<float>()) <
            5e-3);
    REQUIRE(pr.allclose(pg, 1e-2, 1e-3));
  }

  // A compact wave, then a mixed wave, must match the corresponding dense
  // logits in caller order. Retain the first result across slot reuse.
  {
    const std::vector<int64_t> indices{POLICY_SIZE - 1, 3, 0, 3};
    const auto expected = evals[0].policy.index_select(0, torch::tensor(indices));
    const auto compact = predictor.enqueue(nodes[0], indices)->future.get();
    auto shortRow = predictor.enqueue(nodes[0], {3});
    auto longRow = predictor.enqueue(nodes[0], indices);
    REQUIRE(shortRow->future.get().asEval().policy.allclose(expected.narrow(0, 1, 1), 1e-2, 1e-3));
    REQUIRE(longRow->future.get().asEval().policy.allclose(expected, 1e-2, 1e-3));
    auto selected = predictor.enqueue(nodes[0], indices);
    auto dense = predictor.enqueue(nodes[0]);
    REQUIRE(selected->future.get().asEval().policy.allclose(expected, 1e-2, 1e-3));
    REQUIRE(dense->future.get().asEval().policy.allclose(evals[0].policy, 1e-2, 1e-3));
    REQUIRE_EQ(compact.policy().size(), indices.size());
    for (size_t i = 0; i < indices.size(); ++i)
      REQUIRE(std::fabs(compact.policy()[i] - expected[i].item<float>()) < 1e-3);
    REQUIRE(std::fabs(compact.value() - evals[0].value.item<float>()) < 1e-3);
  }

  // With graph padding enabled, warm both slots at full size, then submit
  // a partial wave. Padding must neither expose stale rows nor lose logits.
  const char *pad = std::getenv("PREDICTOR_GRAPH_PAD");
  const char *graph = std::getenv("PREDICTOR_CUDA_GRAPH");
  const auto cap = predictor.maxBatchTarget();
  if (predictor.stats().pipelined && pad && std::string_view(pad) == "1" &&
      graph && std::string_view(graph) == "1" && cap == 2) {
    const std::vector<int64_t> indices{3, 1};
    std::vector<std::shared_ptr<Request>> warm;
    for (size_t i = 0; i < 12 * cap; ++i)
      warm.push_back(predictor.enqueue(nodes[i % nNodes], indices));
    for (const auto &request : warm)
      request->future.get();
    const auto before = predictor.stats().graphForwards;
    REQUIRE(before >= 2);
    const auto expected = evals[0].policy.index_select(0, torch::tensor(indices));
    const auto partial = predictor.enqueue(nodes[0], indices)->future.get().asEval();
    REQUIRE(partial.policy.allclose(expected, 1e-2, 1e-3));
    REQUIRE_EQ(predictor.stats().graphForwards, before + 1);
  }

  // 3) publishWeights changes inference results
  {
    Predictor p2(dev);
    Node *n = nodes[0];
    Eval before = p2.enqueue(n)->future.get().asEval();
    const auto oldValue = before.value.clone();
    const auto oldPolicy = before.policy.clone();
    DNN other;
    {
      torch::NoGradGuard guard;
      for (auto &param : other->parameters())
        param.zero_();
    }
    p2.publishWeights(other);
    Eval after = p2.enqueue(n)->future.get().asEval();
    REQUIRE(!before.policy.allclose(after.policy, 1e-6, 1e-8));
    REQUIRE_EQ(after.value.item<float>(), 0.0f);
    REQUIRE_EQ(after.policy.abs().sum().item<float>(), 0.0f);

    const auto checkpoint =
        std::filesystem::temp_directory_path() /
        ("chess-dnn-predictor-" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()) +
         ".pt");
    saveNetworkCheckpoint(refModel, checkpoint.string());
    p2.loadCheckpoint(checkpoint.string());
    const auto loaded = p2.enqueue(n)->future.get().asEval();
    REQUIRE(loaded.policy.allclose(evals[0].policy, 1e-2, 1e-3));
    const auto rejectsCheckpoint = [&] {
      try {
        p2.loadCheckpoint(checkpoint.string());
      } catch (const std::runtime_error &error) {
        return std::string(error.what()).find("v3 side-to-move weights required") != std::string::npos;
      }
      return false;
    };
    torch::save(refModel, checkpoint.string());  // Untagged v1 archive.
    REQUIRE(rejectsCheckpoint());
    {
      torch::serialize::OutputArchive old;
      torch::serialize::OutputArchive weights(old.compilation_unit());
      refModel->save(weights);
      old.write("weights", weights);
      old.write("policy_encoding_version", torch::tensor(int64_t{2}), true);
      old.save_to(checkpoint.string());
    }
    REQUIRE(rejectsCheckpoint());
    std::filesystem::remove(checkpoint);
    // The first batch survives both slot reuse and later model updates.
    REQUIRE(before.value.equal(oldValue));
    REQUIRE(before.policy.equal(oldPolicy));
    REQUIRE_EQ(after.policy.abs().sum().item<float>(), 0.0f);
  }

  // 4) many threads racing enqueue: all futures resolve, all values finite
  {
    std::vector<std::thread> threads;
    std::vector<std::shared_ptr<Request>> reqs2;
    std::mutex m;
    for (int t = 0; t < 8; t++) {
      threads.emplace_back([&] {
        for (Node *n : nodes) {
          std::shared_ptr<Request> r = predictor.enqueue(n);
          std::lock_guard<std::mutex> lk(m);
          reqs2.push_back(r);
        }
      });
    }
    for (auto &th : threads)
      th.join();
    REQUIRE_EQ(reqs2.size(), 8UL * nNodes);
    for (auto &r : reqs2) {
      Eval e = r->future.get().asEval();
      REQUIRE(std::isfinite(e.value.item<float>()));
      REQUIRE(e.policy.sizes() == torch::IntArrayRef({4672}));
    }
    REQUIRE_EQ(predictor.pendingRequestCount(), 0UL);
  }

  // 5) stop() drains the queue: pending futures still resolve
  {
    Predictor p3(dev);
    std::vector<std::shared_ptr<Request>> reqs3;
    for (size_t i = 0; i < 3; i++) {
      reqs3.push_back(p3.enqueue(nodes[i]));
    }
    p3.stop();
    for (auto &r : reqs3) {
      std::future_status st = r->future.wait_for(std::chrono::seconds(5));
      REQUIRE(st == std::future_status::ready);
      REQUIRE(std::isfinite(r->future.get().asEval().value.item<float>()));
    }
    REQUIRE_EQ(p3.pendingRequestCount(), 0UL);
    bool rejected = false;
    try {
      p3.enqueue(nodes[0]);
    } catch (const std::logic_error &) {
      rejected = true;
    }
    REQUIRE(rejected);
  }

  // Replays must see updates to the existing model's parameter storage.
  const char *graphSetting = std::getenv("PREDICTOR_CUDA_GRAPH");
  if (predictor.stats().pipelined && graphSetting &&
      std::string_view(graphSetting) == "1" &&
      predictor.maxBatchTarget() <= 16) {
    auto fullWaves = [&] {
      std::vector<std::shared_ptr<Request>> pending;
      for (size_t i = 0; i < predictor.maxBatchTarget() * 12; ++i)
        pending.push_back(predictor.enqueue(nodes[0]));
      std::vector<Eval> results;
      for (const auto &r : pending)
        results.push_back(r->future.get().asEval());
      return results;
    };
    const auto before = fullWaves();
    const auto replayed = predictor.stats().graphForwards;
    REQUIRE(replayed > 0);
    for (const auto &result : before) {
      REQUIRE(result.value.allclose(evals[0].value, 1e-2, 1e-3));
      REQUIRE(result.policy.allclose(evals[0].policy, 1e-2, 1e-3));
    }
    DNN zeros;
    {
      torch::NoGradGuard guard;
      for (auto &parameter : zeros->parameters())
        parameter.zero_();
    }
    predictor.publishWeights(zeros);
    for (const auto &result : fullWaves()) {
      REQUIRE_EQ(result.value.item<float>(), 0.0f);
      REQUIRE_EQ(result.policy.abs().sum().item<float>(), 0.0f);
    }
    REQUIRE(predictor.stats().graphForwards > replayed);
  }

  const auto stats = predictor.stats();
  if (stats.pipelined) {
    REQUIRE(stats.maxBatch <= predictor.maxBatchTarget());
    REQUIRE(stats.h2dUs > 0);
    REQUIRE(stats.computeUs > 0);
  }
  for (Node *n : nodes)
    delete testutil::chainTop(n);
  printf("test_predictor OK\n");
  return 0;
}
