#include "queue.h"
#include <atomic>
#include <chrono>
#include <iostream>
#include <set>
#include <thread>
#include <vector>

using namespace std::chrono_literals;

int main() {
  Queue<int> queue;
  queue.enableDepthTrace();
  Queue<int>::Clock::time_point entered, claimed;
  std::vector<int> batch;
  queue.take(batch, 4, 0us, false);
  if (!batch.empty())
    return 1;
  for (int i = 0; i < 7; ++i)
    queue.push(i, &entered);
  queue.take(batch, 6, 0us, true, true, &claimed);
  if (batch != std::vector<int>{0, 1, 2, 3} || queue.size() != 3)
    return 2;
  queue.close();
  batch.clear();
  queue.take(batch, 6, 2s, true, true);
  if (batch != std::vector<int>{4, 5, 6} || queue.size() != 0)
    return 3;
  batch.clear();
  queue.take(batch, 6, 2s, true);
  if (!batch.empty())
    return 4;
  try {
    queue.push(7);
    return 5;
  } catch (const std::logic_error &) {
  }

  const auto depth = queue.depthTrace();
  if (depth.size() != 10 || depth[7].time != entered ||
      depth[8].time != claimed || depth[8].depth != 3 ||
      depth.back().depth != 0)
    return 7;

  Queue<int> concurrent;
  std::set<int> received;
  std::atomic<bool> valid{true};
  std::jthread consumer([&] {
    std::vector<int> wave;
    do {
      wave.clear();
      concurrent.take(wave, 7, 50us, true);
      for (int item : wave) {
        if (!received.insert(item).second)
          valid = false;
      }
    } while (!wave.empty());
  });
  std::vector<std::jthread> producers;
  for (int i = 0; i < 4; ++i) {
    producers.emplace_back([&, i] {
      for (int j = 0; j < 50; ++j)
        concurrent.push(50 * i + j);
    });
  }
  for (auto &producer : producers)
    producer.join();
  concurrent.close();
  consumer.join();
  if (!valid || received.size() != 200)
    return 6;
  std::cout << "test_queue OK\n";
}
