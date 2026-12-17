#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

// All sizes are advisory coverage of original mapped pages. No weight is
// copied, locked or removed from the router. The OS owns physical residency.
namespace evon {
struct Span {
  uintptr_t first;
  size_t size;
};

inline Span PageSpan(uintptr_t mapping, size_t bytes, uintptr_t address,
                     size_t length, size_t page) {
  if (!page || !length || address < mapping || length > bytes ||
      address - mapping > bytes - length ||
      mapping > std::numeric_limits<uintptr_t>::max() - bytes) return {};
  const auto first = address - address % page;
  const auto last = address + length - 1;
  const auto extra = page - last % page;
  if (first < mapping || extra > mapping + bytes - last) return {};
  return {first, last + extra - first};
}

struct Heat {
  explicit Heat(size_t count) : scores(count), tags(count) {
    for (size_t i = 0; i < count; ++i) tags[i] = -float(i + 1);
  }
  void Observe(size_t id) {
    if (id < scores.size()) scores[id] = std::min(65535u, scores[id] + 16);
  }
  // One row per expert, sorted deterministically on ties. A positive tag
  // means admitted to the logical hot set, not a physical page guarantee.
  void Rank(size_t slots, bool decay) {
    hot.clear();
    for (size_t i = 0; i < scores.size(); ++i) {
      if (decay) scores[i] /= 2;
      tags[i] = -float(i + 1);
      if (scores[i] >= 24) hot.push_back(i);
    }
    slots = std::min(slots, hot.size());
    std::partial_sort(hot.begin(), hot.begin() + slots, hot.end(),
                      [&](size_t a, size_t b) {
      return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    hot.resize(slots);
    for (auto i : hot) tags[i] = float(i + 1);
  }
  std::vector<unsigned> scores;
  std::vector<float> tags;
  std::vector<size_t> hot;
};

// Sample again on every task boundary. Seven is coprime with the ten
// four-layer windows so a warm model still checks every layer over time.
inline bool ProbeDue(uint64_t tick, size_t resident_streak, bool new_task) {
  return new_task || resident_streak < 64 || tick % 7 == 0;
}

inline size_t ExpertBudget(size_t cap, int pressure, size_t headroom,
                           size_t hits, size_t lookups) {
  constexpr size_t reserve = 512ull << 20;
  if (pressure != 1 || headroom <= reserve) return 0;
  auto bytes = std::min(cap, headroom - reserve);
  // Keep the bandwidth cost low once the current policy covers most IDs.
  if (lookups && hits * 10 >= lookups * 9) bytes -= bytes / 8;
  return bytes;
}
}  // namespace evon
