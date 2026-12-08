#pragma once

#include <limits>
#include <utility>
#include <vector>

// The released Ripser implementation only needs these data types. Keep it
// usable without the rest of TTK and Boost's optional geometry containers.
namespace ttk::rpd {
  using id_t = int;
  using value_t = double;
  constexpr value_t inf = std::numeric_limits<value_t>::infinity();
  using Simplex = std::vector<id_t>;
  using FiltratedSimplex = std::pair<Simplex, value_t>;
  using PersistencePair = std::pair<FiltratedSimplex, FiltratedSimplex>;
  using Diagram = std::vector<PersistencePair>;
  using MultidimensionalDiagram = std::vector<Diagram>;
  using Edge = std::pair<id_t, id_t>;
  using EdgeSet = std::vector<Edge>;
  using EdgeSetSet = std::vector<EdgeSet>;
}
