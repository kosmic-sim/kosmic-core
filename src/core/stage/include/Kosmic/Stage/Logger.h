#pragma once

#include <Kosmic/Stage/Constraint.h>

#include <string_view>

/// Run-log sink for the stage executor.
namespace kosmic::core::stage {

enum class LogLevel { INFO, WARNING, ERROR };

/// A logger accepting messages and structured violation records.
///
///   void log(LogLevel level, std::string_view message);
///   void violation(const Violation& v);
template <typename L>
concept Logger = requires(L& logger, LogLevel level, std::string_view message, const Violation& v) {
  logger.log(level, message);
  logger.violation(v);
};

/// Discards everything. For tests and dry runs.
struct NullLogger {
  void log(LogLevel, std::string_view) {}
  void violation(const Violation&) {}
};

} // namespace kosmic::core::stage
