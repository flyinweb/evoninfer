// AX-03. Dispatch policy for the frozen Qwen4 prefill specialization.
#pragma once

#include <atomic>
#include <cstring>

namespace evon {

inline bool allows_matrix(const char *profile, const char *device, bool simd,
                          long long rows, int sparse, int padded) {
    return profile && std::strcmp(profile, "iq1-expert-v1") == 0 &&
           device && std::strcmp(device, "Apple M2 Max") == 0 && simd &&
           (rows == 1024 || rows == 2048) && sparse > 0 && sparse <= 2051 &&
           padded == ((sparse + 31) / 32) * 32;
}

// Never dispatch a vector pipeline with matrix geometry. A missing kernel or
// unsupported threadgroup size disables further compilation in this worker.
template <class Lookup, class Valid, class Fallback>
auto select_pipeline(bool eligible, bool &matrix, std::atomic<bool> &disabled,
                     Lookup lookup, Valid valid, Fallback fallback) -> decltype(fallback()) {
    matrix = false;
    if (eligible && !disabled.load(std::memory_order_relaxed)) {
        auto candidate = lookup();
        if (candidate.pipeline && valid(candidate)) {
            matrix = true;
            return candidate;
        }
        disabled.store(true, std::memory_order_relaxed);
    }
    return fallback();
}

}  // namespace evon
