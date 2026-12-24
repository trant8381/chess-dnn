#pragma once

#include <cstdint>

// Charged against lifetime arrivals, not current buffer size (which plateaus
// when eviction starts). Caller serializes access with the replay mutex.
class ReplayBudget {
public:
  explicit ReplayBudget(uint64_t drawsPerPosition) : ratio_(drawsPerPosition) {}
  void add(uint64_t positions) { added_ += positions; }
  bool charge(uint64_t draws) {
    const uint64_t total = drawn_ + draws;
    if (ratio_ && total / ratio_ + (total % ratio_ != 0) > added_) return false;
    drawn_ = total;
    return true;
  }
  uint64_t added() const { return added_; }
  uint64_t drawn() const { return drawn_; }

private:
  uint64_t ratio_;
  uint64_t added_ = 0;
  uint64_t drawn_ = 0;
};
