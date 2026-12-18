#include "evon_experts.h"

#include <mach/mach.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <string>
#include <thread>

#include "expert_pages.h"
#include "llama-ext.h"
#include "llama-graph.h"
#include "llama-model.h"

namespace {
using Clock = std::chrono::steady_clock;
constexpr size_t kLayers = 40;
constexpr size_t kMaxRoutes = 32;
constexpr size_t kMiB = 1u << 20;
using Pages = std::vector<evon::Span>;

int Pressure() {
  int value = 0;
  size_t len = sizeof(value);
  return sysctlbyname("kern.memorystatus_vm_pressure_level", &value, &len,
                      nullptr, 0) == 0 ? value : 0;
}

size_t Headroom(size_t limit) {
  mach_task_basic_info_data_t info{};
  mach_msg_type_number_t size = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                reinterpret_cast<task_info_t>(&info), &size) != KERN_SUCCESS ||
      info.resident_size >= limit) return 0;
  return limit - info.resident_size;
}

struct Profile {
  Profile(std::string scope, size_t n) : key(std::move(scope)) {
    for (size_t i = 0; i < kLayers; ++i) layers.emplace_back(n);
  }
  std::string key;
  std::vector<evon::Heat> layers;
  Clock::time_point last = Clock::now();
  uint64_t tick = 0;
  size_t hits = 0, lookups = 0;
  std::shared_ptr<std::atomic<size_t>> streak =
      std::make_shared<std::atomic<size_t>>(0);
};
}  // namespace

struct EvonExperts {
  size_t cap = 0, limit = 0, stride = 0;
  size_t page = getpagesize();
  size_t count = 0;
  std::array<std::vector<Pages>, kLayers> ranges;
  std::list<Profile> profiles;
  std::array<ggml_tensor*, kLayers> results{};
  int task = -1;
  bool active = false, trace = false, routes = false;
  uint64_t fingerprint = 14695981039346656037ull;
  size_t budget = 0, steps = 0, hits = 0, lookups = 0, reuses = 0;
  size_t switches = 0, submitted = 0, skipped = 0, throttles = 0;
  std::atomic<size_t> resident{0}, advised{0}, errors{0}, overlaps{0};
  std::atomic<bool> computing{false}, stop{false};
  std::mutex mutex;
  std::condition_variable ready;
  Pages pending;
  std::shared_ptr<std::atomic<size_t>> pending_streak;
  size_t backoffs = 0;
  std::thread advisor;

  ~EvonExperts() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      stop = true;
      pending.clear();
    }
    ready.notify_one();
    if (advisor.joinable()) advisor.join();
  }

  // The worker owns at most one in-flight prediction and one pending window.
  // All copied objects are addresses and sizes within immutable model maps.
  void Advise() {
    for (;;) {
      Pages job;
      std::shared_ptr<std::atomic<size_t>> streak;
      {
        std::unique_lock<std::mutex> lock(mutex);
        ready.wait(lock, [&] { return stop || !pending.empty(); });
        if (stop) return;
        job.swap(pending);
        streak.swap(pending_streak);
      }
      if (Pressure() != 1 || Headroom(limit) <= 512 * kMiB) continue;
      for (const auto& span : job) {
        if (stop) return;
        const auto state = evon::AdviseCold(span, page);
        if (computing) ++overlaps;
        if (state == evon::PageResult::kResident) {
          ++resident;
          ++(*streak);
        } else {
          *streak = 0;
          if (state == evon::PageResult::kAdvised) ++advised;
          else ++errors;
        }
      }
    }
  }

  void Begin(const std::string& scope, int id) {
    active = true;
    results.fill(nullptr);
    const auto now = Clock::now();
    while (!profiles.empty() && now - profiles.back().last > std::chrono::minutes(15))
      profiles.pop_back();
    auto it = std::find_if(profiles.begin(), profiles.end(),
                           [&](const Profile& item) { return item.key == scope; });
    bool changed = it != profiles.begin() || profiles.empty() || id != task;
    if (it == profiles.end()) {
      if (profiles.size() >= 8) profiles.pop_back();
      profiles.emplace_front(scope, count);
      ++switches;
    } else {
      if (changed) ++reuses;
      profiles.splice(profiles.begin(), profiles, it);
    }
    Profile& p = profiles.front();
    p.last = now;
    task = id;
    if (changed || p.tick % 8 == 0) {
      budget = evon::ExpertBudget(cap, Pressure(), Headroom(limit),
                                  p.hits, p.lookups);
      if (!budget) ++throttles;
      for (auto& heat : p.layers) {
        heat.Rank(budget / stride / kLayers, p.tick && p.tick % 32 == 0);
      }
      p.hits = p.lookups = 0;
    }
    // Issue a rotating window for later layers of this decode step. The
    // previous tokens predict it. No CPU dependency between GPU layers.
    Pages next;
    size_t bytes = 0;
    if (!budget) *p.streak = 0;
    const bool sample = evon::ProbeDue(p.tick, p.streak->load(), changed);
    if (budget && !sample) ++backoffs;
    if (budget && sample) {
      for (size_t offset = 0; offset < 4; ++offset) {
        size_t layer = (8 + 4 * p.tick + offset) % kLayers;
        const auto& hot = p.layers[layer].hot;
        if (hot.empty()) continue;
        auto expert = hot[(p.tick / 10) % hot.size()];
        for (const auto span : ranges[layer][expert]) {
          if (bytes + span.size > std::min(budget, 4 * kMiB)) break;
          next.push_back(span);
          bytes += span.size;
        }
      }
    }
    if (changed || !next.empty() || !budget) {
      std::lock_guard<std::mutex> lock(mutex);
      skipped += pending.size();
      submitted += next.size();
      pending.swap(next);
      pending_streak = p.streak;
      if (!pending.empty()) ready.notify_one();
    }
    computing = true;
  }

  void End(bool ok) {
    computing = false;
    active = false;
    if (!ok) return;
    Profile& p = profiles.front();
    for (size_t i = 0; i < kLayers; ++i) {
      auto* rows = results[i];
      if (!rows || !rows->buffer || !ggml_is_contiguous(rows) ||
          std::strncmp(ggml_backend_buffer_name(rows->buffer), "MTL", 3) != 0)
        continue;
      // Logits have already synchronized. A single-token top-k is a
      // zero-offset view into argsort. Read only its selected I32 prefix.
      const size_t n = ggml_nelements(rows);
      if (!n || n > kMaxRoutes || ggml_nbytes(rows) != n * sizeof(int32_t))
        continue;
      std::array<int32_t, kMaxRoutes> ids{};
      std::array<float, kMaxRoutes> tags{};
      if (routes) {
        if (rows->type != GGML_TYPE_I32) continue;
        ggml_backend_tensor_get(rows, ids.data(), 0, ggml_nbytes(rows));
      } else {
        if (rows->type != GGML_TYPE_F32) continue;
        ggml_backend_tensor_get(rows, tags.data(), 0, ggml_nbytes(rows));
      }
      for (size_t j = 0; j < n; ++j) {
        if (!routes) {
          const float tag = std::abs(tags[j]);
          if (!std::isfinite(tag) || tag < 1 || tag > count) continue;
          ids[j] = static_cast<int32_t>(tag) - 1;
        }
        if (ids[j] < 0 || static_cast<size_t>(ids[j]) >= count) continue;
        const size_t id = ids[j];
        if (trace) fingerprint = (fingerprint ^ id) * 1099511628211ull;
        const bool hot = routes ? p.layers[i].tags[id] > 0 : tags[j] > 0;
        p.layers[i].Observe(id);
        ++lookups;
        ++p.lookups;
        if (hot) {
          ++p.hits;
          ++hits;
        }
      }
    }
    ++p.tick;
    ++steps;
    if (trace) {
      std::fprintf(stderr, "evon-experts steps=%zu lookups=%zu hot=%zu profiles=%zu reuse=%zu budget=%zu queued=%zu resident=%zu advised=%zu errors=%zu overlap=%zu throttled=%zu skipped=%zu backoffs=%zu routes=%d fingerprint=%llu\n",
                   steps, lookups, hits, switches, reuses, budget, submitted,
                   resident.load(), advised.load(), errors.load(), overlaps.load(),
                   throttles, skipped, backoffs, int(routes),
                   static_cast<unsigned long long>(fingerprint));
    }
  }
};

std::shared_ptr<EvonExperts> EvonOpenExperts(const llama_model& model) {
  const char* value = std::getenv("EVON_EXPERT_MIB");
  if (!value) return {};
  const char* limit = std::getenv("EVON_EXPERT_LIMIT_MIB");
  auto policy = std::make_shared<EvonExperts>();
  policy->cap = std::strtoul(value, nullptr, 10) * kMiB;
  policy->limit = limit ? std::strtoul(limit, nullptr, 10) * kMiB : 0;
  policy->trace = std::getenv("EVONINFER_PLE_TRACE") != nullptr;
  policy->routes = std::getenv("EVON_EXPERT_ROUTES") != nullptr;
  policy->count = model.hparams.n_expert;
  if (!policy->cap || policy->cap > 2048 * kMiB || !policy->limit ||
      !policy->count || policy->count > 1024 || model.layers.size() < kLayers)
    return {};
  const auto mappings = model.get_mappings();
  const char* admission = std::getenv("EVON_EXPERT_AUTO");
  const bool automatic = admission != nullptr;
  const bool sample = automatic && !std::strcmp(admission, "sample");
  bool warm = automatic;
  size_t inspected = 0;
  const auto started = Clock::now();
  for (size_t i = 0; i < kLayers; ++i) {
    const auto& layer = model.layers[i];
    auto& rows = policy->ranges[i];
    rows.resize(policy->count);
    if (!layer.ffn_down_exps ||
        !(layer.ffn_gate_up_exps || (layer.ffn_gate_exps && layer.ffn_up_exps)))
      return {};
    for (const auto* tensor : {layer.ffn_down_exps, layer.ffn_gate_up_exps,
                               layer.ffn_up_exps, layer.ffn_gate_exps}) {
      if (!tensor) continue;
      if (!tensor->buffer || tensor->ne[2] != int64_t(policy->count) ||
          !std::strstr(ggml_backend_buffer_name(tensor->buffer), "_Mapped") ||
          !ggml_is_contiguous(tensor)) return {};
      if (warm) {
        evon::Span full{};
        for (const auto& mapping : mappings) {
          full = evon::PageSpan(reinterpret_cast<uintptr_t>(mapping.addr),
              mapping.size, reinterpret_cast<uintptr_t>(tensor->data),
              ggml_nbytes(tensor), policy->page);
          if (full.size) break;
        }
        const auto state = sample ? evon::SamplePages(full, policy->page)
                                  : evon::InspectPages(full, policy->page);
        if (state == evon::PageResult::kError) return {};
        warm = state == evon::PageResult::kResident;
        ++inspected;
      }
      for (size_t e = 0; e < policy->count; ++e) {
        evon::Span span{};
        for (const auto& mapping : mappings) {
          span = evon::PageSpan(reinterpret_cast<uintptr_t>(mapping.addr), mapping.size,
              reinterpret_cast<uintptr_t>(tensor->data) + e * tensor->nb[2],
              tensor->nb[2], policy->page);
          if (span.size) break;
        }
        if (!span.size) return {};
        rows[e].push_back(span);
      }
    }
    for (const auto& row : rows) {
      size_t size = 0;
      for (auto span : row) size += span.size;
      policy->stride = std::max(size, policy->stride);
    }
  }
  if (automatic && policy->trace) {
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
        Clock::now() - started).count();
    std::fprintf(stderr, "evon-admission warm=%d tensors=%zu us=%lld sample=%d\n",
                 int(warm), inspected, static_cast<long long>(us), int(sample));
  }
  // A warm estimate can skip advice. Direct routing always reads real weights.
  if (warm) return {};
  policy->advisor = std::thread(&EvonExperts::Advise, policy.get());
  return policy;
}

namespace {
struct ExpertInput final : llm_graph_input_i {
  EvonExperts& policy;
  size_t layer;
  ggml_tensor* table;
  ggml_tensor* rows;
  std::vector<float> empty;
  ExpertInput(EvonExperts& p, size_t i, ggml_tensor* t, ggml_tensor* r)
      : policy(p), layer(i), table(t), rows(r), empty(t ? p.count : 0) {}
  bool can_reuse(const llm_graph_params& p) override {
    return p.ubatch.n_tokens == 1;
  }
  void set_input(const llama_ubatch*) override {
    if (!table) {
      if (policy.active) policy.results[layer] = rows;
      return;
    }
    const auto& values = policy.active ?
        policy.profiles.front().layers[layer].tags : empty;
    ggml_backend_tensor_set(table, values.data(), 0, ggml_nbytes(table));
    if (policy.active) policy.results[layer] = rows;
  }
};
}  // namespace

void EvonBindExperts(EvonExperts& policy, llm_graph_result& result,
                     ggml_context* ctx, ggml_cgraph* graph,
                     ggml_backend_sched_t sched, ggml_tensor* ids, int layer) {
  if (layer < 0 || layer >= int(kLayers) || !sched ||
      ggml_nelements(ids) > int64_t(kMaxRoutes)) return;
  for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
    auto backend = ggml_backend_sched_get_backend(sched, i);
    if (ggml_backend_dev_type(ggml_backend_get_device(backend)) != GGML_BACKEND_DEVICE_TYPE_GPU)
      continue;
    if (policy.routes) {
      // Materialize just the selected I32 IDs on Metal. Never expose the
      // full argsort tensor or upload a per-layer table in this path.
      if (ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids) ||
          ids->view_offs != 0 || ids->ne[0] != ggml_nelements(ids)) return;
      auto* selected = ggml_dup(ctx, ids);
      ggml_backend_sched_set_tensor_backend(sched, selected, backend);
      ggml_set_output(selected);
      ggml_build_forward_expand(graph, selected);
      result.add_input(std::make_unique<ExpertInput>(policy, layer, nullptr, selected));
      return;
    }
    // Preserve the original Metal top-k and mul_mv_id address calculation.
    // The GPU looks up signed logical hot-set IDs without a host round trip.
    auto* table = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, policy.count);
    ggml_set_input(table);
    auto* rows = ggml_get_rows(ctx, table, ids);
    ggml_set_output(rows);
    ggml_backend_sched_set_tensor_backend(sched, rows, backend);
    ggml_build_forward_expand(graph, rows);
    result.add_input(std::make_unique<ExpertInput>(policy, layer, table, rows));
    return;
  }
}

void evon_expert_begin(const llama_model* model, const std::string& scope, int task) {
  if (model->evon_experts) model->evon_experts->Begin(scope, task);
}

void evon_expert_end(const llama_model* model, bool ok) {
  if (model->evon_experts) model->evon_experts->End(ok);
}
