#pragma once

namespace kosmic::core::lattice {

/// Where degrees of freedom live on a lattice.
///
/// SITE        : nodes.
/// LINK        : edges x -> x + e_axis; position = midpoint. Indexed as site * d + axis.
/// CELL        : d-cubes; position = centre. Indexed by the cube's lower-corner site.
/// HOMOGENEOUS : one value per field for the whole domain (e.g. scale factor).
///               Exactly one slot (index 0) on every lattice; never decomposed,
///               no ghosts, no halos. Replicated identically on every rank:
///               every rank updates its replica, reductions count rank 0's only.
enum class LatticePlacement { SITE, LINK, CELL, HOMOGENEOUS };

} // namespace kosmic::core::lattice
