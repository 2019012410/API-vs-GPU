// Build against the matching llama.h and libllama. Python owns the handle lifetimes.
#include "llama.h"
#include <cmath>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>

static thread_local std::string error;
extern "C" const char * blue_error() { return error.c_str(); }

extern "C" llama_model * blue_model(const char * path, bool gpu) {
    try {
        llama_backend_init();
        if (gpu && !llama_supports_gpu_offload()) throw std::runtime_error("CUDA backend unavailable");
        auto params = llama_model_default_params();
        params.n_gpu_layers = gpu ? 999 : 0;
        auto * model = llama_model_load_from_file(path, params);
        if (!model) throw std::runtime_error("cannot load GGUF base");
        return model;
    } catch (const std::exception & e) { error = e.what(); return nullptr; }
}

extern "C" llama_context * blue_context(llama_model * model, uint32_t length, int threads) {
    try {
        auto params = llama_context_default_params();
        params.n_ctx = params.n_batch = params.n_ubatch = length;
        params.n_threads = params.n_threads_batch = threads;
        auto * ctx = llama_init_from_model(model, params);
        if (!ctx) throw std::runtime_error("cannot allocate scoring context");
        return ctx;
    } catch (const std::exception & e) { error = e.what(); return nullptr; }
}

extern "C" llama_adapter_lora * blue_adapter(llama_model * model, const char * path) {
    try {
        auto * adapter = llama_adapter_lora_init(model, path);
        if (!adapter) throw std::runtime_error("cannot load GGUF LoRA");
        return adapter;
    } catch (const std::exception & e) { error = e.what(); return nullptr; }
}

extern "C" int blue_bind(llama_context * ctx, llama_adapter_lora * adapter) {
    try {
        llama_synchronize(ctx);
        llama_clear_adapter_lora(ctx);
        llama_memory_clear(llama_get_memory(ctx), true);
        if (adapter && llama_set_adapter_lora(ctx, adapter, 1.f))
            throw std::runtime_error("cannot bind GGUF LoRA");
        return 0;
    } catch (const std::exception & e) { error = e.what(); return -1; }
}

extern "C" int blue_score(llama_model * model, llama_context * ctx, int32_t * tokens, int n,
                          const int32_t * answer_ids, int answers, float * output) {
    try {
        const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        if (n <= 0 || uint32_t(n) > llama_n_ctx(ctx)) throw std::runtime_error("invalid window length");
        for (int i = 0; i < n; ++i)
            if (tokens[i] < 0 || tokens[i] >= vocab) throw std::runtime_error("input ID outside vocabulary");
        llama_memory_clear(llama_get_memory(ctx), false);
        if (llama_decode(ctx, llama_batch_get_one(tokens, n)) != 0) throw std::runtime_error("decode failed");
        auto * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) throw std::runtime_error("missing last-token logits");
        for (int i = 0; i < answers; ++i) {
            if (answer_ids[i] < 0 || answer_ids[i] >= vocab) throw std::runtime_error("invalid answer ID");
            output[i] = logits[answer_ids[i]];
            if (!std::isfinite(output[i])) throw std::runtime_error("nonfinite GGUF logits");
        }
        return 0;
    } catch (const std::exception & e) { error = e.what(); return -1; }
}

extern "C" void blue_free_context(llama_context * ctx) { llama_free(ctx); }
extern "C" void blue_free_adapter(llama_adapter_lora * adapter) { llama_adapter_lora_free(adapter); }
extern "C" void blue_free_model(llama_model * model) { llama_model_free(model); }
