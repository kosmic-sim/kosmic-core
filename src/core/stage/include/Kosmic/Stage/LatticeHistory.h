#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

namespace kosmic::core::stage {

/// Which steps are persisted.
struct OutputPolicy {
  std::uint64_t every = 0;              // 0 = disabled
  std::vector<std::uint64_t> steps;     // explicit steps
  bool all = false;

  bool shouldRecord(std::uint64_t step) const {
    if (all) return true;
    if (every != 0 && step % every == 0) return true;
    for (auto s : steps) if (s == step) return true;
    return false;
  }
};

/// One persisted configuration.
struct HistoryEntry {
  std::uint64_t step;
  double t;
  double a;
  std::filesystem::path file;  // <directory>/<stage>_<step>.kdata
};

/// Serialization hook, implemented once .kdata is specified.
template <typename ConfigT>
void writeKData(const ConfigT& config, const std::filesystem::path& file);

template <typename ConfigT>
ConfigT readKData(const std::filesystem::path& file);

/// Ordered record of a stage's configurations on disk.
/// Holds only an index in memory; field data lives in .kdata files.
template <typename ConfigT>
class LatticeHistory {
public:
  LatticeHistory(std::filesystem::path directory, std::string stageName, OutputPolicy policy)
      : directory_(std::move(directory)), stageName_(std::move(stageName)), policy_(policy) {}

  void record(const ConfigT& config) {
    if (!policy_.shouldRecord(config.clock.step)) return;
    auto file = directory_ / (stageName_ + "_" + std::to_string(config.clock.step) + ".kdata");
    writeKData(config, file);
    entries_.push_back({config.clock.step, config.clock.t, config.clock.a, file});
  }

  /// Always persist, regardless of policy (final state, abort checkpoint).
  void recordFinal(const ConfigT& config) {
    auto file = directory_ / (stageName_ + "_final.kdata");
    writeKData(config, file);
    entries_.push_back({config.clock.step, config.clock.t, config.clock.a, file});
  }

  ConfigT load(std::size_t index) const { return readKData<ConfigT>(entries_.at(index).file); }

  const std::vector<HistoryEntry>& entries() const { return entries_; }

private:
  std::filesystem::path directory_;
  std::string stageName_;
  OutputPolicy policy_;
  std::vector<HistoryEntry> entries_;
};

} // namespace kosmic::core::stage
