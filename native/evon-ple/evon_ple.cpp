// Copyright 2026 EvonInfer contributors. Licensed under Apache-2.0.
#include "evon_ple.h"

#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>

#include "model/SparseRowStore.hpp"

namespace {
namespace sm = splash::model;

uint64_t CacheBytes() {
  const char* value = std::getenv("EVONINFER_PLE_MIB");
  if (!value || std::string_view(value) == "0") return 0;
  // These fixed reservations include per-reader scratch and the row index.
  for (uint64_t mib : {32, 64, 128, 256}) {
    if (std::to_string(mib) == value) return mib << 20;
  }
  throw std::invalid_argument("Invalid PLE cache reservation");
}

void CheckSource(int fd, const sm::WeightSource& source) {
  struct stat file {};
  if (fstat(fd, &file) != 0 ||
      source.identity() != std::array<int64_t, 5>{
          file.st_dev, static_cast<int64_t>(file.st_ino), file.st_size,
          file.st_mtimespec.tv_sec, file.st_mtimespec.tv_nsec}) {
    throw std::runtime_error("PLE shard changed during model load");
  }
}
}  // namespace

struct EvonPle {
  EvonPle(sm::SparseRowTable table, std::shared_ptr<sm::WeightSource> source,
          uint64_t budget)
      : rows(table, sm::openRowReader(source),
             {.cacheBytes = budget,
              .readers = std::make_shared<sm::SsdReaders>(sm::kSsdReaders),
              .stageRows = 4096}) {
    rows.commit();
  }

  sm::SparseRowStore rows;
};

std::shared_ptr<EvonPle> OpenEvonPle(const char* path, int fd, uint64_t offset,
                                    uint64_t rows, size_t row_bytes) {
  const uint64_t budget = CacheBytes();
  if (!budget) return {};
  if (!path || !*path || row_bytes == 0 || row_bytes > sm::kSparseRowMaximumBytes) {
    throw std::invalid_argument("Invalid Qwen4 PLE source");
  }
  auto source = std::make_shared<sm::WeightSource>(path);
  CheckSource(fd, *source);
  sm::SparseRowTable table{"per_layer_token_embd.weight", rows,
                           static_cast<uint32_t>(row_bytes), offset};
  return std::make_shared<EvonPle>(table, source, budget);
}

size_t StageEvonPle(EvonPle& store, std::vector<int32_t>& ids,
                    std::vector<uint8_t>& packed, bool prefill) {
  const auto width = store.rows.table().rowBytes;
  if (ids.size() > std::numeric_limits<int32_t>::max() ||
      ids.size() > packed.max_size() / width) {
    throw std::length_error("PLE stage too large");
  }
  packed.resize(ids.size() * width);
  // Preserve the original PLE hash sequence. Only the compact slot indices
  // and one copy of each distinct, still-quantized row reach the graph.
  const std::vector<uint32_t> keys(ids.begin(), ids.end());
  std::vector<uint32_t> slots(ids.size());
  const auto result = store.rows.stage(
      keys, packed, slots,
      prefill ? sm::SparseRowUse::Prefill : sm::SparseRowUse::Decode);
  std::copy(slots.begin(), slots.end(), ids.begin());
  if (std::getenv("EVONINFER_PLE_TRACE")) {
    std::fprintf(stderr, "evon-ple rows=%zu unique=%u hits=%u reads=%u ns=%llu\n",
                 ids.size(), result.uniqueRows, result.hitRows, result.readRows,
                 static_cast<unsigned long long>(result.nanoseconds));
  }
  return static_cast<size_t>(result.uniqueRows) * width;
}
