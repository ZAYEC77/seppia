#include "l1_common.h"

#include "core/cuda_check.h"
#include "core/perf.h"
#include "engine/live.h"
#include "engine/plan.h"
#include "models/common/registry.h"
#include "text/chat.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <vector>

using namespace seppia;
using namespace seppia::test::l1;

namespace {

using Json = nlohmann::ordered_json;

struct PromptCase {
    std::string_view name;
    std::string_view text;
};

constexpr std::array<PromptCase, 4> k_prompts{{
    {"code", "Write a concise Python function `fib(n)` returning the n-th Fibonacci number "
             "iteratively, with a 1-line docstring."},
    {"json", "Return a compact JSON object with keys `slot`, `planet`, `moons`, and `rings` "
             "for Saturn with `slot` set to \"SLOT_TAG_01\". No markdown fences."},
    {"prose", "Explain in three short sentences why L2 cache locality matters for GPU "
              "matrix-vector multiplication."},
    {"math", "Compute 37 * 43 step by step using the distributive property, then state the final integer."},
}};

std::vector<float> read_logits(const models::ModelRuntime& runtime,
                               const models::PrefillResult& result, int prompt_tokens) {
    SEPPIA_TEST_CHECK(!result.cancelled);
    SEPPIA_TEST_EQ(result.processed_tokens, prompt_tokens);
    SEPPIA_TEST_CHECK(result.last_logits_dev != nullptr);
    std::vector<float> logits(static_cast<std::size_t>(runtime.vocab_size()));
    runtime.copy_logits_to_host(result.last_logits_dev, logits);
    return logits;
}

bool compare_logits(std::string_view name, int slot_id, std::span<const float> solo,
                    std::span<const float> packed) {
    SEPPIA_TEST_EQ(solo.size(), packed.size());
    const auto solo_top = std::max_element(solo.begin(), solo.end());
    const auto packed_top = std::max_element(packed.begin(), packed.end());
    const int solo_token = static_cast<int>(solo_top - solo.begin());
    const int packed_token = static_cast<int>(packed_top - packed.begin());
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < solo.size(); ++i) {
        SEPPIA_TEST_CHECK(std::isfinite(solo[i]) && std::isfinite(packed[i]));
        max_diff = std::max(max_diff, std::fabs(solo[i] - packed[i]));
    }
    std::printf("%.*s slot=%d solo_top1=%d packed_top1=%d max_logit_diff=%.6f %s\n",
                static_cast<int>(name.size()), name.data(), slot_id, solo_token, packed_token,
                static_cast<double>(max_diff), max_diff == 0.0f ? "PASS" : "FAIL");
    return max_diff == 0.0f;
}

bool check_pair(models::ModelRuntime& runtime, const text::ChatFormat& format,
                const PromptCase& first, const PromptCase& second,
                std::array<int, 2> tail_tokens = {}) {
    const std::array<const PromptCase*, 2> cases{&first, &second};
    std::array<std::vector<int32_t>, 2> prompts;
    std::array<std::vector<int32_t>, 2> pages;
    std::array<models::PrefillRequest, 2> requests;
    const models::BatchSpec spec = runtime.batch_spec();
    int next_page = 0;
    int total_tokens = 0;
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const Json messages = Json::array({{{"role", "user"}, {"content", cases[i]->text}}});
        prompts[i] = format.render(messages, Json(), text::ChatOptions{}).ids;
        const int tokens = static_cast<int>(prompts[i].size());
        pages[i].resize(static_cast<std::size_t>(math::ceil_div(tokens, spec.page_tokens)));
        std::iota(pages[i].begin(), pages[i].end(), next_page);
        next_page += static_cast<int>(pages[i].size());
        const int tail = tail_tokens[i] == 0 ? tokens : tail_tokens[i];
        SEPPIA_TEST_CHECK(tail > 0 && tail <= tokens);
        total_tokens += tail;
        requests[i] = models::PrefillRequest{
            .tokens = std::span<const int32_t>(prompts[i]).last(static_cast<std::size_t>(tail)),
            .start_pos = tokens - tail,
            .slot_id = static_cast<int>(i),
            .page_ids = pages[i],
            .total_seq_tokens = tokens,
            .wants_logits = true,
        };
        runtime.reset_slot(static_cast<int>(i));
    }
    SEPPIA_TEST_CHECK(next_page <= spec.mapped_kv_pages);
    SEPPIA_TEST_CHECK(total_tokens <= spec.packed_prefill_cap_tokens);

    const auto prefill_prefix = [&](std::size_t i) {
        const auto& req = requests[i];
        if (req.start_pos == 0) return;
        auto prefix = req;
        prefix.tokens = std::span<const int32_t>(prompts[i]).first(static_cast<std::size_t>(req.start_pos));
        prefix.start_pos = 0;
        prefix.total_seq_tokens = req.start_pos;
        prefix.wants_logits = false;
        const auto result = runtime.prefill(prefix, nullptr);
        SEPPIA_TEST_CHECK(!result.cancelled);
        SEPPIA_TEST_EQ(result.processed_tokens, req.start_pos);
    };
    std::array<std::vector<float>, 2> solo;
    for (std::size_t i = 0; i < requests.size(); ++i) {
        prefill_prefix(i);
        solo[i] = read_logits(runtime, runtime.prefill(requests[i], nullptr),
                              static_cast<int>(requests[i].tokens.size()));
    }
    for (const auto& request : requests) runtime.reset_slot(request.slot_id);
    for (std::size_t i = 0; i < requests.size(); ++i) prefill_prefix(i);

    perf::state().reset();
    const auto packed = runtime.prefill_batch(requests, nullptr);
    SEPPIA_TEST_EQ(packed.size(), requests.size());
    {
        std::lock_guard<std::mutex> lock(perf::state().notes_mu);
        SEPPIA_TEST_CHECK(perf::state().notes.count("packed_prefill_fallback") == 0);
        std::printf("local expert GEMM=%d\n",
                    perf::state().notes.count("packed_experts_unavailable") != 0 ? 1 : 0);
    }
    bool equal = true;
    for (std::size_t i = 0; i < requests.size(); ++i) {
        const auto logits = read_logits(runtime, packed[i], static_cast<int>(requests[i].tokens.size()));
        equal &= compare_logits(cases[i]->name, requests[i].slot_id, solo[i], logits);
    }
    return equal;
}

}  // namespace

int main() {
    const auto model_path = skip_unless_gpu_and_model();
    if (!model_path) return seppia::test::k_skip_code;
    register_builtin_models();
    const auto detected = models::detect_model(*model_path);
    if (detected.family != models::ArchFamily::qwen4) {
        std::printf("SKIP: model_packed_prefill_identity requires a Qwen4 checkpoint\n");
        return seppia::test::k_skip_code;
    }

    return seppia::test::run("model_packed_prefill_identity", [&] {
        Options opt = options_from_env(make_base_options(*model_path, 32768, false, false));
        opt.model_path = *model_path;
        opt.overrides.kv = kv::Format::fp8;
        opt.overrides.prefill_chunk_tokens = 1024;
        opt.overrides.drafter = draft::Kind::none;
        opt.overrides.vision_mode = gpu::VisionMode::off;
        opt.overrides.is_embed_host = true;
        opt.use_cuda_graphs = false;
        opt.use_pruned_unembed = false;
        opt.max_batch_slots = 2;
        opt.tier.host_mode = tier::HostMode::disabled;
        CUDA_CHECK(cudaSetDevice(opt.device_index));

        ResolvedOptions resolved;
        gpu::Facts facts;
        const gpu::MemoryPlan memory_plan = plan_engine_memory(opt, false, &resolved, &facts);
        SEPPIA_TEST_CHECK(memory_plan.is_feasible);
        models::RuntimeConfig cfg = make_runtime_config(resolved, facts, memory_plan, false, false);
        cfg.model = detected.config;
        auto runtime = models::open_model(cfg, edit::Plan{});
        std::size_t free_vram = 0;
        std::size_t total_vram = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
        const plan::RuntimePoolOptions pool_options{
            .requested_max_batch_slots = opt.max_batch_slots,
            .plan_recommended_max_slots = memory_plan.recommended_max_slots,
            .target_ctx_tokens = memory_plan.fitted_ctx_tokens,
            .free_vram_bytes = free_vram,
            .vram_floor_bytes = cfg.vram_floor_bytes,
            .host_ram_available_bytes = os::ram_available_bytes(),
            .kv_grow = cfg.kv_grow,
            .use_multi_slot_spec = false,
        };
        const auto pool = plan::init_runtime_pool(*runtime, nullptr, pool_options);
        SEPPIA_TEST_CHECK(pool.pool.max_slots >= 2);
        SEPPIA_TEST_CHECK(runtime->batch_spec().supports_packed_prefill());
        const auto format = models::load_chat_format(*model_path);

        bool equal = true;
        equal &= check_pair(*runtime, format, k_prompts[0], k_prompts[1]);
        equal &= check_pair(*runtime, format, k_prompts[2], k_prompts[3]);
        equal &= check_pair(*runtime, format, k_prompts[3], k_prompts[2]);
        equal &= check_pair(*runtime, format, k_prompts[2], k_prompts[3], {20, 24});
        equal &= check_pair(*runtime, format, k_prompts[3], k_prompts[2], {24, 8});
        equal &= check_pair(*runtime, format, k_prompts[2], k_prompts[3], {8, 24});
        std::string long_text(k_prompts[3].text);
        for (int i = 0; i < 22; ++i) {
            long_text += " Explain the reasoning with another precise example and intermediate calculations.";
        }
        const PromptCase long_prompt{"long", long_text};
        equal &= check_pair(*runtime, format, long_prompt, k_prompts[0]);
        equal &= check_pair(*runtime, format, long_prompt, long_prompt);
        SEPPIA_TEST_CHECK(equal);
    });
}
