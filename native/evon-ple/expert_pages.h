#pragma once

#include <sys/mman.h>

#include <array>

#include "expert_policy.h"

namespace evon {
enum class PageResult { kResident, kCold, kAdvised, kError };

// Scan bounded chunks. Never fault in a page to decide whether to advise it.
inline PageResult InspectPages(Span span, size_t page) {
  std::array<char, 1024> pages{};
  if (!page || !span.size || span.first % page || span.size % page ||
      span.first > std::numeric_limits<uintptr_t>::max() - span.size)
    return PageResult::kError;
  while (span.size) {
    const size_t n = std::min(span.size / page, pages.size());
    const size_t bytes = n * page;
    if (mincore(reinterpret_cast<char*>(span.first), bytes, pages.data()) != 0)
      return PageResult::kError;
    if (!std::all_of(pages.begin(), pages.begin() + n,
                     [](char p) { return (p & 1) != 0; }))
      return PageResult::kCold;
    span.first += bytes;
    span.size -= bytes;
  }
  return PageResult::kResident;
}

// Inspect the original file mapping, never a copied arena. WILLNEED is a
// best-effort request. Its success does not measure completion or disk bytes.
inline PageResult AdviseCold(Span span, size_t page) {
  if (!page || span.size / page > 1024) return PageResult::kError;
  const auto state = InspectPages(span, page);
  if (state != PageResult::kCold) return state;
  auto* addr = reinterpret_cast<char*>(span.first);
  return madvise(addr, span.size, MADV_WILLNEED) == 0
             ? PageResult::kAdvised
             : PageResult::kError;
}
}  // namespace evon
