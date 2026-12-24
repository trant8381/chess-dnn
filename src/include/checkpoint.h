#pragma once

#include "dnn.h"

// The encoding version covers both input features and the policy output slots.
// Keep the model nested so unversioned readers cannot silently use it.
inline constexpr int64_t POLICY_ENCODING_VERSION = 3;

inline void loadNetworkCheckpoint(DNN &model, const std::string &path) {
  torch::serialize::InputArchive archive;
  archive.load_from(path, torch::kCPU);
  torch::Tensor version;
  if (!archive.try_read("policy_encoding_version", version, true) ||
      version.scalar_type() != torch::kInt64 || version.numel() != 1 ||
      version.item<int64_t>() != POLICY_ENCODING_VERSION) {
    throw std::runtime_error("incompatible checkpoint encoding; v3 side-to-move weights required: " + path);
  }
  torch::serialize::InputArchive weights;
  archive.read("weights", weights);
  model->load(weights);
}

inline void saveNetworkCheckpoint(const DNN &model, const std::string &path) {
  torch::serialize::OutputArchive archive;
  torch::serialize::OutputArchive weights(archive.compilation_unit());
  model->save(weights);
  archive.write("weights", weights);
  archive.write("policy_encoding_version", torch::tensor(POLICY_ENCODING_VERSION), true);
  archive.save_to(path);
}
