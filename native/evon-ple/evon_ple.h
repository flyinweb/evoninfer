// Copyright 2026 EvonInfer contributors. Licensed under Apache-2.0.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

// The GGUF reader is C++17. Keep Splash's C++20 types on the other side.
struct EvonPle;

std::shared_ptr<EvonPle> OpenEvonPle(const char* path, int fd, uint64_t offset,
                                    uint64_t rows, size_t row_bytes);

size_t StageEvonPle(EvonPle& store, std::vector<int32_t>& ids,
                    std::vector<uint8_t>& packed, bool prefill);

size_t EvonPleLookahead(const EvonPle& store);
void PrefetchEvonPle(EvonPle& store, const std::vector<uint32_t>& ids);
