// AX-03. Enable only shapes calibrated on this Metal device in this launch.
#pragma once

#include <cstring>

namespace evon {

inline bool calibrated_matrix(const char *rows, const char *tested_gpu,
                              const char *actual_gpu, bool unified,
                              bool reduction, bool matrix, long long count,
                              int sparse, int padded) {
    if (!unified || !reduction || !matrix || !rows || !tested_gpu ||
        !actual_gpu || !*actual_gpu || std::strcmp(tested_gpu, actual_gpu) ||
        sparse < 1 || sparse > 2051 || padded != ((sparse + 31) / 32) * 32) {
        return false;
    }
    const bool both = std::strcmp(rows, "1024,2048") == 0;
    return (count == 1024 && (both || std::strcmp(rows, "1024") == 0)) ||
           (count == 2048 && (both || std::strcmp(rows, "2048") == 0));
}

}  // namespace evon
