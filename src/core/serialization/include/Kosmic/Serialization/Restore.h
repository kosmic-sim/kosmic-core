#pragma once

#include <Kosmic/Serialization/CheckpointPayload.h>
#include <Kosmic/Serialization/FieldExport.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace kosmic::core::serialization {

struct RestoredPosition {
  std::size_t stageIndex = 0;
  std::string stageName;
};

/// Validates record metadata & decomposition before mutating `config`, then
/// restores clock, sector parameters, and all owned field blocks.
template <typename Config, unsigned D, typename FieldProvider>
RestoredPosition restoreInto(Config &config, const CheckpointRecord &record,
                             const lattice::DecompositionMetadata<D> &expected,
                             FieldProvider &&provider) {
  const MetadataTree &m = record.metadata;
  const auto version = m.require<std::uint32_t>("kosmic.core/record_version");
  if (version != recordVersion) {
    throw std::invalid_argument("checkpoint incompatible: record version " + std::to_string(version) +
                                " is not supported");
  }
  verifyDecomposition(expected, decompositionFromMetadata<D>(m.subtree("kosmic.core/decomposition")));
  std::vector<std::string> sectors;
  forEachSector(config, [&]<typename S>(auto &) { sectors.emplace_back(S::name); });
  if (m.require<std::vector<std::string>>("kosmic.core/sectors") != sectors) {
    throw std::invalid_argument("checkpoint incompatible: sector lists differ");
  }
  const configuration::Clock clock = clockFromMetadata(m.subtree("kosmic.core/clock"));
  RestoredPosition position;
  position.stageIndex = m.require<std::size_t>("kosmic.core/stage/index");
  position.stageName = m.require<std::string>("kosmic.core/stage/name");

  // Validation complete: mutation starts here.
  config.clock = clock;
  forEachSector(config, [&]<typename S>(auto &storage) {
    parametersFromMetadata(
        storage.parameters,
        m.subtree(std::string("kosmic.core/sectors/") + std::string(S::name) + "/parameters"));
  });
  importFields(config, provider);
  return position;
}

} // namespace kosmic::core::serialization
