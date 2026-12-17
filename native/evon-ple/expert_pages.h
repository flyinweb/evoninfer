#pragma once

#include <sys/mman.h>

#include <array>

#include "expert_policy.h"

namespace evon {
enum class PageResult { kResident, kAdvised, kError };

// Inspect the original file mapping, never a copied arena. WILLNEED is a
// best-effort request. Its success does not measure completion or disk bytes.
inline PageResult AdviseCold(Span span, size_t page) {
  std::array<char, 1024> pages{};
  if (!page || !span.size || span.first % page || span.size % page ||
      span.size / page > pages.size()) return PageResult::kError;
  auto* addr = reinterpret_cast<char*>(span.first);
  size_t n = span.size / page;
  if (mincore(addr, span.size, pages.data()) != 0) return PageResult::kError;
  if (std::all_of(pages.begin(), pages.begin() + n,
                  [](char p) { return (p & 1) != 0; }))
    return PageResult::kResident;
  return madvise(addr, span.size, MADV_WILLNEED) == 0
             ? PageResult::kAdvised
             : PageResult::kError;
}
}  // namespace evon
