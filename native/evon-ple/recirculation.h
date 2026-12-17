#pragma once

// Included by the pinned Qwen graph translation unit only.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "feedback_math.h"
#include "ggml-backend.h"

namespace {
struct EvonStep {
  ggml_tensor* source = nullptr;
  ggml_tensor* destination = nullptr;
  std::vector<float> correction;
  bool injected = false;
};

// Input binding runs on the llama_process thread, including on graph reuse.
// The scope ends before the worker can serve another token or request.
thread_local EvonStep* active_step = nullptr;

struct EvonFeedback final : llm_graph_input_i {
  ggml_tensor* source = nullptr;
  ggml_tensor* destination = nullptr;
  ggml_tensor* delta = nullptr;

  void set_input(const llama_ubatch*) override {
    if (active_step && !active_step->correction.empty() &&
        active_step->correction.size() == size_t(ggml_nelements(delta))) {
      ggml_backend_tensor_set(delta, active_step->correction.data(), 0,
                              ggml_nbytes(delta));
      active_step->injected = true;
    } else {
      ggml_backend_tensor_memset(delta, 0, 0, ggml_nbytes(delta));
    }
    if (active_step) {
      active_step->source = source;
      active_step->destination = destination;
    }
  }

  bool can_reuse(const llm_graph_params& params) override {
    return params.ubatch.n_tokens == 1;
  }
};

bool read_residual(ggml_tensor* tensor, std::vector<float>& values) {
  if (!tensor || tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor))
    return false;
  values.resize(ggml_nelements(tensor));
  ggml_backend_tensor_get(tensor, values.data(), 0, ggml_nbytes(tensor));
  return true;
}

const char* feedback_mode() {
  static const char* mode = std::getenv("EVON_QWEN_FEEDBACK");
  return mode;
}
}  // namespace

bool evon_recirculating() {
  return feedback_mode() != nullptr;
}

int evon_recirculate(llama_context* ctx, llama_batch_ext* batch, llama_pos pos,
                     bool output) {
  const bool sham = std::strcmp(feedback_mode(), "sham") == 0;
  if (!sham && std::strcmp(feedback_mode(), "serial") != 0) return -1;
  auto mem = llama_get_memory(ctx);
  if (!mem || active_step || llama_memory_seq_pos_max(mem, 0) != pos - 1)
    return -1;

  // Mirror b13104's hybrid speculative rollback. Preserve recurrent and
  // sliding-window state, then discard the provisional full-attention tail.
  constexpr auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
  std::vector<uint8_t> checkpoint;
  if (pos > 0) {
    checkpoint.resize(llama_state_seq_get_size_ext(ctx, 0, flags));
    if (checkpoint.empty() ||
        llama_state_seq_get_data_ext(ctx, checkpoint.data(), checkpoint.size(),
                                     0, flags) != checkpoint.size()) return -3;
  }
  EvonStep step;
  struct Reset {
    ~Reset() { active_step = nullptr; }
  } reset;
  active_step = &step;
  auto process = [&]() {
    int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_synchronize(ctx);
    return rc == 0 && llama_memory_seq_pos_max(mem, 0) == pos;
  };
  if (!process()) return -3;
  std::vector<float> original;
  if (output) {
    const float* logits = llama_get_logits_ith(ctx, -1);
    if (!logits) return -3;
    const int n = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    original.assign(logits, logits + n);
  }
  std::vector<float> destination;
  if (!read_residual(step.destination, destination) ||
      !read_residual(step.source, step.correction) ||
      !EvonMatchNorm(destination, step.correction, sham ? 0.0 : 0.07))
    return -3;

  if (pos > 0 &&
      llama_state_seq_set_data_ext(ctx, checkpoint.data(), checkpoint.size(),
                                   0, flags) != checkpoint.size()) return -3;
  if (!llama_memory_seq_rm(mem, 0, pos, -1) ||
      llama_memory_seq_pos_max(mem, 0) != pos - 1 || !process() ||
      !step.injected) return -3;

  // Only future positions use the revised state. Never sample the second pass.
  bool changed = false;
  if (output) {
    float* replay = llama_get_logits_ith(ctx, -1);
    if (!replay) return -3;
    changed = !std::equal(original.begin(), original.end(), replay);
    std::copy(original.begin(), original.end(), replay);
  }
  std::fprintf(stderr, "evon-feedback output=%d changed=%d\n", output, changed);
  return 0;
}
