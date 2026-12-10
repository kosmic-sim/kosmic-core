#pragma once

#include <Kosmic/Theory/Field.h>

#include <string_view>
#include <tuple>
#include <type_traits>

namespace kosmic::core::serialization {

namespace detail {

template <typename S, typename Config, typename Fn, typename... Fields>
void forEachFieldOfSector(const Config &config, theory::FieldSet<Fields...>, Fn &fn) {
  (fn(S::name, config.template field<S, Fields>()), ...);
}

} // namespace detail

template <typename Config, typename Fn>
void forEachSector(Config &config, Fn &&fn) {
  [&]<typename... Sectors>(std::type_identity<std::tuple<Sectors...>>) {
    (fn.template operator()<Sectors>(config.template sector<Sectors>()), ...);
  }(std::type_identity<typename std::remove_cvref_t<Config>::sectors>{});
}

template <typename Config, typename Fn>
void forEachField(const Config &config, Fn &&fn) {
  forEachSector(config, [&]<typename S>(const auto &) {
    detail::forEachFieldOfSector<S>(config, typename S::fields{}, fn);
  });
}

} // namespace kosmic::core::serialization
