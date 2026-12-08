#include <ripser.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <set>
#include <stdexcept>

namespace {
using namespace ttk::rpd;

int lower_index(int left, int right) {
  if (left < right) std::swap(left, right);
  return left * (left - 1) / 2 + right;
}

void toggle(std::set<int> &boundary, int edge) {
  auto [it, inserted] = boundary.insert(edge);
  if (!inserted) boundary.erase(it);
}

std::vector<double> refine_equal_edges(const double *distances, int n) {
  EdgeSet edges;
  const auto size = n * (n - 1) / 2;
  edges.reserve(size);
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) edges.emplace_back(i, j);
  }
  std::stable_sort(edges.begin(), edges.end(), [distances](const Edge &a, const Edge &b) {
    return distances[lower_index(a.first, a.second)] < distances[lower_index(b.first, b.second)];
  });
  std::vector<double> ranks(size);
  for (std::size_t rank = 0; rank < edges.size(); ++rank) {
    const auto [i, j] = edges[rank];
    ranks[lower_index(i, j)] = static_cast<double>(rank + 1);
  }
  return ranks;
}

EdgeSetSet source_families(const double *filtration, const double *distances, int n,
                           MultidimensionalDiagram &diagrams) {
  EdgeSetSet families(4);
  for (const auto &pair : diagrams[0]) {
    if (pair.second.second < inf) {
      const auto &edge = pair.second.first;
      families[0].emplace_back(edge[0], edge[1]);
    }
  }
  auto &positive = diagrams[1];
  if (positive.empty()) return families;
  std::sort(positive.begin(), positive.end(), [](const auto &a, const auto &b) {
    if (a.second.second != b.second.second) return a.second.second < b.second.second;
    const auto &x = a.second.first;
    const auto &y = b.second.first;
    return std::lexicographical_compare(y.rbegin(), y.rend(), x.rbegin(), x.rend());
  });

  // Match PairCellsWithOracle's last-death bound and reverse-colex triangle order.
  EdgeSet edges;
  const double bound = positive.back().second.second;
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      if (filtration[lower_index(i, j)] <= bound) edges.emplace_back(i, j);
    }
  }
  std::sort(edges.begin(), edges.end(), [filtration](const Edge &a, const Edge &b) {
    const auto x = filtration[lower_index(a.first, a.second)];
    const auto y = filtration[lower_index(b.first, b.second)];
    return x == y ? a < b : x < y;
  });
  std::vector<int> ranks(n * n, -1);
  for (std::size_t rank = 0; rank < edges.size(); ++rank) {
    auto [i, j] = edges[rank];
    ranks[i * n + j] = ranks[j * n + i] = static_cast<int>(rank);
  }

  std::unordered_map<int, std::set<int>> reduced;
  std::set<int> strict;
  for (const auto &pair : positive) {
    const auto &birth = pair.first.first;
    const auto &death = pair.second.first;
    const int birth_rank = ranks[birth[0] * n + birth[1]];
    std::set<int> boundary{
      ranks[death[0] * n + death[1]], ranks[death[0] * n + death[2]], ranks[death[1] * n + death[2]]
    };
    if (birth_rank < 0 || *boundary.begin() < 0)
      throw std::runtime_error("Rips pair exceeds its distance bound");
    const int death_rank = *boundary.rbegin();
    const auto [u, v] = edges[death_rank];
    const bool nonzero = distances[lower_index(birth[0], birth[1])] < distances[lower_index(u, v)];
    if (nonzero) {
      families[1].emplace_back(birth[0], birth[1]);
      families[2].push_back(edges[death_rank]);
    }
    while (!boundary.empty() && *boundary.rbegin() > birth_rank) {
      const int pivot = *boundary.rbegin();
      if (nonzero && pivot != death_rank) strict.insert(pivot);
      const auto existing = reduced.find(pivot);
      if (existing != reduced.end()) {
        for (const int edge : existing->second) toggle(boundary, edge);
        continue;
      }
      auto [i, j] = edges[pivot];
      bool found = false;
      for (int k = n - 1; k >= 0; --k) {
        const int ik = ranks[i * n + k];
        const int jk = ranks[j * n + k];
        if (ik >= 0 && jk >= 0 && ik < pivot && jk < pivot) {
          toggle(boundary, pivot);
          toggle(boundary, ik);
          toggle(boundary, jk);
          found = true;
          break;
        }
      }
      if (!found) throw std::runtime_error("No apparent triangle for Rips pivot");
    }
    if (boundary.empty() || *boundary.rbegin() != birth_rank)
      throw std::runtime_error("Rips cascade did not reduce to the requested positive birth");
    reduced.emplace(birth_rank, std::move(boundary));
  }
  for (const int rank : strict) families[3].push_back(edges[rank]);
  return families;
}

EdgeSetSet exact_source_families(const double *lower, int n) {
  const int capacity = n * (n - 1) / 2;
  MultidimensionalDiagram diagrams;
  ripser::ripser({std::vector<double>(lower, lower + capacity)}, diagrams, inf, 1, true, false);
  try {
    return source_families(lower, lower, n, diagrams);
  } catch (const std::runtime_error &) {
    // Refine tied edges for reduction and use raw distances to discard zero bars.
    const auto refined = refine_equal_edges(lower, n);
    diagrams.clear();
    ripser::ripser({refined}, diagrams, inf, 1, true, false);
    return source_families(refined.data(), lower, n, diagrams);
  }
}
}

extern "C" int select_rips_families(int n, const double *lower, int32_t *edge_buffer,
                                    int32_t *counts, bool strict) {
  if (n < 2) return 1;
  const int capacity = n * (n - 1) / 2;
  try {
    ttk::rpd::EdgeSetSet families;
    if (strict) {
      families = exact_source_families(lower, n);
    } else {
      ripser::ripser({std::vector<double>(lower, lower + capacity)}, families, ttk::rpd::inf, 1, true);
      families.resize(4);
    }
    // Ripser skips zero-persistence H0 bars. Restore edges through duplicate points.
    if (families[0].size() != static_cast<std::size_t>(n - 1)) {
      for (int i = 1; i < n; ++i) {
        for (int j = 0; j < i; ++j) {
          if (lower[lower_index(i, j)] == 0.0) {
            families[0].emplace_back(j, i);
            break;
          }
        }
      }
    }
    for (int family = 0; family < 4; ++family) {
      if (families[family].size() > static_cast<std::size_t>(capacity)) return 2;
      counts[family] = static_cast<int32_t>(families[family].size());
      for (int index = 0; index < counts[family]; ++index) {
        auto [i, j] = families[family][index];
        edge_buffer[2 * (family * capacity + index)] = i;
        edge_buffer[2 * (family * capacity + index) + 1] = j;
      }
    }
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "Rips backend: %s\n", error.what());
    return 3;
  }
}
