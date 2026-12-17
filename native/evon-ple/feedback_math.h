#pragma once

#include <cmath>
#include <vector>

// Recirculation, equations 1 and 2, beta = 1. The graph adds the resulting
// correction to the original destination at the same token position.
inline bool EvonMatchNorm(const std::vector<float>& destination,
                          std::vector<float>& source, double alpha) {
  if (destination.empty() || destination.size() != source.size() ||
      !std::isfinite(alpha)) {
    return false;
  }
  double d = 0, s = 0;
  for (size_t i = 0; i < source.size(); ++i) {
    d += double(destination[i]) * destination[i];
    s += double(source[i]) * source[i];
  }
  if (!std::isfinite(d) || !std::isfinite(s) || s == 0) return false;
  const double scale = alpha * std::sqrt(d / s);
  for (auto& x : source) {
    x = static_cast<float>(x * scale);
    if (!std::isfinite(x)) return false;
  }
  return true;
}
