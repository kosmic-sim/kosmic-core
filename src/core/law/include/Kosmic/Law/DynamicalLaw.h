#pragma once

#include <Kosmic/Theory/Conjugate.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>

#include <cstddef>
#include <tuple>
#include <type_traits>

/// Declarative vocabulary for dynamical laws.
///
/// A law declares what it reads (field + read footprint) and what it
/// accumulates into. It contains no evaluation, no backend, no lattice
/// instance and no communication policy. Halo requirements are derived from
/// these declarations by the lattice/decomposition layer, which knows field
/// placements and domain geometry; nothing placement- or halo-specific is
/// computed here.
///
/// HOMOGENEOUS fields have no ghosts: contexts treat them as always
/// synchronized, and their reads should use the Point footprint.
namespace kosmic::core::law {

// ─── Read footprints ─────────────────────────────────────────────────────────

/// Evaluation point only.
struct Point {
  static constexpr unsigned radius = 0;
  static constexpr bool diagonal = false;
  static constexpr bool collective = false;
};

/// Axis-aligned offsets up to R along each axis (no diagonal neighbours).
/// Example: nearest-neighbour Laplacian = Star<1>.
template <unsigned R>
struct Star {
  static_assert(R >= 1, "Star: radius must be >= 1 (use Point for radius 0)");
  static constexpr unsigned radius = R;
  static constexpr bool diagonal = false;
  static constexpr bool collective = false;
};

/// Full cube of radius R, including edge and corner (diagonal) neighbours.
/// Example: plaquettes and field strengths = Box<1>.
/// Not interchangeable with Star<R>: diagonal reads require corner/edge data.
template <unsigned R>
struct Box {
  static_assert(R >= 1, "Box: radius must be >= 1 (use Point for radius 0)");
  static constexpr unsigned radius = R;
  static constexpr bool diagonal = true;
  static constexpr bool collective = false;
};

template <typename T> struct IsStencil : std::false_type {};
template <> struct IsStencil<Point> : std::true_type {};
template <unsigned R> struct IsStencil<Star<R>> : std::true_type {};
template <unsigned R> struct IsStencil<Box<R>> : std::true_type {};

template <typename T>
concept StencilType = IsStencil<T>::value;

/// Global reduction of a local footprint St over all physical elements of the
/// field (e.g. total gradient energy = Global<Star<1>>).
///
/// Radius and diagonality are those of St, so the halo requirement is
/// unchanged. `collective` marks that evaluation involves a reduction across
/// all ranks: every rank must evaluate the term, in the same order.
/// Nested Global footprints are not allowed.
template <StencilType St = Point>
  requires(!St::collective)
struct Global {
  using local = St;
  static constexpr unsigned radius = St::radius;
  static constexpr bool diagonal = St::diagonal;
  static constexpr bool collective = true;
};

template <StencilType St>
  requires(!St::collective)
struct IsStencil<Global<St>> : std::true_type {};

// ─── Reads ───────────────────────────────────────────────────────────────────

/// Declares that a law term reads field F of sector S with footprint St.
/// The footprint is relative to the evaluation point, in site offsets; the
/// field's placement (carried by F) gives it its geometric meaning.
template <theory::SectorType S, theory::FieldType F, StencilType St>
  requires(S::fields::template has<F>)
struct Reads {
  using sector = S;
  using field = F;
  using stencil = St;
};

template <typename T> struct IsRead : std::false_type {};
template <theory::SectorType S, theory::FieldType F, StencilType St>
  requires(S::fields::template has<F>)
struct IsRead<Reads<S, F, St>> : std::true_type {};

template <typename T>
concept ReadType = IsRead<T>::value;

// ─── Writes (accumulate-only) ────────────────────────────────────────────────

/// What a write accumulates: distinguished at the type level so the
/// Hamiltonian split is enforced, not conventional.
enum class WriteKind {
  MOMENTUM,    // kick contribution: dP += dt * force
  COORDINATE,  // drift contribution: dQ += dt * velocity
  RATE         // general first-order rate: dX += dt * F(X, t)
};

/// Accumulates into the momentum of a canonical pair of S.
template <theory::SectorType S, theory::FieldType F>
  requires(S::conjugates::template hasMomentum<F>)
struct AccumulatesMomentum {
  using sector = S;
  using field = F;
  static constexpr WriteKind kind = WriteKind::MOMENTUM;
};

/// Accumulates into the coordinate of a canonical pair of S.
template <theory::SectorType S, theory::FieldType F>
  requires(S::conjugates::template hasCoordinate<F>)
struct AccumulatesCoordinate {
  using sector = S;
  using field = F;
  static constexpr WriteKind kind = WriteKind::COORDINATE;
};

/// Accumulates a general rate into any field of S (canonical or not).
template <theory::SectorType S, theory::FieldType F>
  requires(S::fields::template has<F>)
struct AccumulatesRate {
  using sector = S;
  using field = F;
  static constexpr WriteKind kind = WriteKind::RATE;
};

template <typename T> struct IsWrite : std::false_type {};

template <theory::SectorType S, theory::FieldType F>
  requires(S::conjugates::template hasMomentum<F>)
struct IsWrite<AccumulatesMomentum<S, F>> : std::true_type {};

template <theory::SectorType S, theory::FieldType F>
  requires(S::conjugates::template hasCoordinate<F>)
struct IsWrite<AccumulatesCoordinate<S, F>> : std::true_type {};

template <theory::SectorType S, theory::FieldType F>
  requires(S::fields::template has<F>)
struct IsWrite<AccumulatesRate<S, F>> : std::true_type {};

template <typename T>
concept WriteType = IsWrite<T>::value;

// ─── Dependency sets ─────────────────────────────────────────────────────────

namespace detail {

template <std::size_t N>
consteval unsigned maxOf(const unsigned (&values)[N]) {
  unsigned m = 0;
  for (std::size_t i = 0; i < N; ++i) m = values[i] > m ? values[i] : m;
  return m;
}

} // namespace detail

/// All reads of a law. Duplicates are allowed (several terms may read the
/// same field). Footprint summaries describe the read footprint only; halo
/// requirements are derived elsewhere.
template <ReadType... R>
struct ReadSet {
  static constexpr std::size_t size = sizeof...(R);

  /// Largest footprint radius over all reads (0 if none).
  static constexpr unsigned maxRadius = [] {
    if constexpr (sizeof...(R) == 0) {
      return 0u;
    } else {
      constexpr unsigned radii[] = {R::stencil::radius...};
      return detail::maxOf(radii);
    }
  }();

  /// True if any read has a diagonal footprint.
  static constexpr bool hasDiagonal = (R::stencil::diagonal || ...);

  /// True if any read is a global reduction (evaluation is collective).
  static constexpr bool collective = (R::stencil::collective || ...);
};

/// All writes of a law.
template <WriteType... W>
struct WriteSet {
  static constexpr std::size_t size = sizeof...(W);

  /// True if every write has kind K (vacuously true for an empty set).
  template <WriteKind K>
  static constexpr bool onlyKind = ((W::kind == K) && ...);
};

template <typename T> struct IsReadSet : std::false_type {};
template <ReadType... R> struct IsReadSet<ReadSet<R...>> : std::true_type {};

template <typename T> struct IsWriteSet : std::false_type {};
template <WriteType... W> struct IsWriteSet<WriteSet<W...>> : std::true_type {};

namespace detail {

template <typename... Sets> struct ConcatReads;
template <> struct ConcatReads<> { using type = ReadSet<>; };
template <typename... A> struct ConcatReads<ReadSet<A...>> { using type = ReadSet<A...>; };
template <typename... A, typename... B, typename... Rest>
struct ConcatReads<ReadSet<A...>, ReadSet<B...>, Rest...> {
  using type = typename ConcatReads<ReadSet<A..., B...>, Rest...>::type;
};

template <typename... Sets> struct ConcatWrites;
template <> struct ConcatWrites<> { using type = WriteSet<>; };
template <typename... A> struct ConcatWrites<WriteSet<A...>> { using type = WriteSet<A...>; };
template <typename... A, typename... B, typename... Rest>
struct ConcatWrites<WriteSet<A...>, WriteSet<B...>, Rest...> {
  using type = typename ConcatWrites<WriteSet<A..., B...>, Rest...>::type;
};

/// True if every element of a dependency set refers to one of Sectors.
template <typename T, typename... Ts>
inline constexpr bool isOneOf = (std::is_same_v<T, Ts> || ...);

template <typename Set, typename... Sectors> struct SetReferencesOnly;

template <typename... R, typename... Sectors>
struct SetReferencesOnly<ReadSet<R...>, Sectors...>
    : std::bool_constant<(isOneOf<typename R::sector, Sectors...> && ...)> {};

template <typename... W, typename... Sectors>
struct SetReferencesOnly<WriteSet<W...>, Sectors...>
    : std::bool_constant<(isOneOf<typename W::sector, Sectors...> && ...)> {};

} // namespace detail

// ─── Law ─────────────────────────────────────────────────────────────────────

/// A dynamical law term or composite: L : C -> TC, declared by its
/// dependencies. Evaluation capabilities (rates, drift/kick, energy,
/// constraints) are separate concepts layered on top of this one.
template <typename L>
concept DynamicalLaw =
  requires {
    typename L::reads;
    typename L::writes;
  } &&
  IsReadSet<typename L::reads>::value &&
  IsWriteSet<typename L::writes>::value;

/// Additive composition L = L_1 + ... + L_n.
///
/// Reads and writes are the concatenation of the terms' declarations.
/// Accumulate-only writes make the sum well-defined in any order
/// mathematically; floating-point summation order remains significant and
/// is fixed by the term order here.
///
/// Holds term instances so later evaluation layers can access per-term
/// configuration. Compatibility with a concrete configuration is checked
/// with referencesOnly<> where the configuration type is known.
template <DynamicalLaw... Terms>
  requires(sizeof...(Terms) >= 1)
struct LawSum {
  using reads = typename detail::ConcatReads<typename Terms::reads...>::type;
  using writes = typename detail::ConcatWrites<typename Terms::writes...>::type;

  std::tuple<Terms...> terms;
};

/// True if law L reads and writes only fields of the given sectors.
/// Used to validate a law against a configuration's sector list.
template <DynamicalLaw L, theory::SectorType... Sectors>
inline constexpr bool referencesOnly =
    detail::SetReferencesOnly<typename L::reads, Sectors...>::value &&
    detail::SetReferencesOnly<typename L::writes, Sectors...>::value;

} // namespace kosmic::core::law
