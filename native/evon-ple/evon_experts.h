#pragma once

#include <memory>

#include "ggml-backend.h"

struct llama_model;
class llm_graph_result;
struct EvonExperts;

std::shared_ptr<EvonExperts> EvonOpenExperts(const llama_model& model);
void EvonBindExperts(EvonExperts& policy, llm_graph_result& result,
                     ggml_context* ctx, ggml_cgraph* graph,
                     ggml_backend_sched_t sched, ggml_tensor* ids, int layer);
