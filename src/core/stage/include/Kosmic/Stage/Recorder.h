#pragma once

/// Stage output sinks. Snapshot selection policy lives in the recorder, not
/// in the executor. LatticeHistory (.kdata) will implement these concepts.
///
/// Ghost contract: after a step, coordinate ghosts are stale. Recorders write
/// owned physical data, or explicitly request the synchronization a snapshot
/// requires through the context; they never assume ghosts are current.
namespace kosmic::core::stage {

/// Ordinary recording.
///
///   void record(Context& ctx, const Config& config);
///     Called once with the initial configuration, then after every
///     successfully completed, non-aborted step. The recorder decides
///     whether to keep each call (snapshot policy).
///
///   void recordFinal(Context& ctx, const Config& config);
///     Called exactly once per stage run: on normal completion (including a
///     zero-step completion) or on a physics-triggered abort.
template <typename R, typename Config, typename Context>
concept Recorder = requires(R& recorder, Context& ctx, const Config& config) {
  recorder.record(ctx, config);
  recorder.recordFinal(ctx, config);
};

/// Recorder able to write an immediate, restartable checkpoint.
/// Required whenever a constraint policy uses CHECKPOINT_AND_WARN.
///
///   void checkpoint(Context& ctx, const Config& config);
template <typename R, typename Config, typename Context>
concept CheckpointRecorder =
  Recorder<R, Config, Context> &&
  requires(R& recorder, Context& ctx, const Config& config) {
    recorder.checkpoint(ctx, config);
  };

/// Discards everything. For tests and dry runs.
struct NullRecorder {
  template <typename Context, typename Config> void record(Context&, const Config&) {}
  template <typename Context, typename Config> void recordFinal(Context&, const Config&) {}
  template <typename Context, typename Config> void checkpoint(Context&, const Config&) {}
};

} // namespace kosmic::core::stage
