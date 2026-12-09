#pragma once

#include <Kosmic/Execution/Backend.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <Kosmic/Theory/Field.h>

#include <cstddef>
#include <string_view>

namespace kosmic::core::configuration {

/// Storage for one Field on one lattice, through one backend.
///
///  - Allocates one value per *slot* of F::placement on the lattice.
///  - Accessed only with typed indices of the lattice's index space and the
///    field's placement.
///  - Handle semantics (from Backend::Buffer): copying shares data;
///    clone() deep-copies.
///  - Does not own the lattice; holds a copy of its (small) descriptor so
///    traversals can be launched from the storage alone.
template <theory::FieldType F, lattice::StorageLattice L, execution::BackendType B>
class FieldStorage {
public:
  using field = F;
  using lattice_type = L;
  using backend_type = B;
  using valueType = typename F::valueType;
  using index = lattice::IndexOf<L, F::placement>;
  using Buffer = typename B::template Buffer<valueType>;

  FieldStorage() = default;

  FieldStorage(const B& backend, const L& lattice)
      : lattice_(lattice),
        data_(backend.template allocate<valueType>(
            F::name, lattice::slotRange<F::placement>(lattice).size())) {}

  /// Typed element access. Precondition: i is a slot of this storage's lattice.
  KOSMIC_FUNCTION valueType& operator()(index i) const { return data_[i.value]; }

  KOSMIC_FUNCTION const L& lattice() const { return lattice_; }
  KOSMIC_FUNCTION std::size_t slots() const { return data_.size(); }
  static constexpr std::string_view name() { return F::name; }

  /// Independent copy: shares nothing with *this.
  /// Reuses the copy constructor, then replaces the shared handle with a deep copy;
  /// does not require L or Buffer to be default-constructible.
  FieldStorage clone() const {
    FieldStorage copy(*this);
    copy.data_ = data_.clone();
    return copy;
  }

  /// Raw buffer: for halo packing, I/O and backend interop only.
  const Buffer& buffer() const { return data_; }

private:
  L lattice_{};
  Buffer data_{};
};

} // namespace kosmic::core::configuration
