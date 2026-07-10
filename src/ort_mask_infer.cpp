#include "ort_mask_infer.h"

#include <onnxruntime_cxx_api.h>

#include <array>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

struct OrtMaskSession {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "mask_ofa"};
    Ort::SessionOptions options;
    std::unique_ptr<Ort::Session> session;
    Ort::AllocatorWithDefaultOptions allocator;
    std::string input_name;
    std::vector<std::string> output_names;
    std::vector<const char*> output_name_ptrs;
    int input_size = 1312;
    int det_count = 0;
    int proto_count = 0;
    bool uses_cuda = false;
};

namespace {

void set_error(char* error, int error_size, const std::string& message) {
    if (error && error_size > 0) {
        std::strncpy(error, message.c_str(), static_cast<size_t>(error_size) - 1);
        error[error_size - 1] = '\0';
    }
}

bool append_cuda_provider(Ort::SessionOptions& options) {
#if defined(MASK_OFA_USE_CUDA)
    try {
        OrtCUDAProviderOptions cuda_options{};
        cuda_options.device_id = 0;
        options.AppendExecutionProvider_CUDA(cuda_options);
        return true;
    } catch (const Ort::Exception& ex) {
        std::cerr << "CUDA provider unavailable, using CPU: " << ex.what() << '\n';
    }
#endif
    return false;
}

void print_ort_providers(bool cuda_appended) {
    // ORT C++ 1.19 has no Session::GetProviders(); print available + registered EPs.
    const std::vector<std::string> available = Ort::GetAvailableProviders();
    std::cout << "ORT GetAvailableProviders():";
    for (const std::string& provider : available) {
        std::cout << ' ' << provider;
    }
    std::cout << '\n';

    const bool cuda_listed =
        std::find(available.begin(), available.end(), "CUDAExecutionProvider") != available.end();

    std::cout << "ORT session providers (registered order):";
    if (cuda_appended) {
        std::cout << " CUDAExecutionProvider";
    }
    std::cout << " CPUExecutionProvider\n";

    if (cuda_appended && cuda_listed) {
        std::cout << "ORT GPU verification: YES (CUDAExecutionProvider registered and available)\n";
    } else if (cuda_appended && !cuda_listed) {
        std::cout << "ORT GPU verification: NO (CUDA EP appended but not in available providers)\n";
    } else {
        std::cout << "ORT GPU verification: NO (running on CPUExecutionProvider only)\n";
    }
}

void warmup_session(OrtMaskSession* ctx) {
    if (!ctx || !ctx->session) {
        return;
    }
    const size_t input_count = static_cast<size_t>(3) * ctx->input_size * ctx->input_size;
    std::vector<float> dummy(input_count, 0.f);
    std::vector<float> det(static_cast<size_t>(ctx->det_count), 0.f);
    std::vector<float> proto(static_cast<size_t>(ctx->proto_count), 0.f);
    char error[256] = {};
    ort_mask_run(ctx, dummy.data(), det.data(), ctx->det_count, proto.data(), ctx->proto_count,
                 error, sizeof(error), nullptr);
}

}  // namespace

extern "C" OrtMaskSession* ort_mask_create(const char* model_path, char* error, int error_size) {
    try {
        auto* ctx = new OrtMaskSession();
        ctx->options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
        ctx->uses_cuda = append_cuda_provider(ctx->options);
        if (!ctx->uses_cuda) {
            ctx->options.SetIntraOpNumThreads(4);
        }

        ctx->session = std::make_unique<Ort::Session>(ctx->env, model_path, ctx->options);

        Ort::AllocatedStringPtr in_name = ctx->session->GetInputNameAllocated(0, ctx->allocator);
        ctx->input_name = in_name.get();

        const size_t out_count = ctx->session->GetOutputCount();
        ctx->output_names.reserve(out_count);
        ctx->output_name_ptrs.reserve(out_count);
        for (size_t i = 0; i < out_count; ++i) {
            Ort::AllocatedStringPtr out_name = ctx->session->GetOutputNameAllocated(i, ctx->allocator);
            ctx->output_names.emplace_back(out_name.get());
            ctx->output_name_ptrs.push_back(ctx->output_names.back().c_str());
        }

        auto in_shape = ctx->session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (in_shape.size() == 4 && in_shape[2] > 0) {
            ctx->input_size = static_cast<int>(in_shape[2]);
        }

        ctx->det_count = static_cast<int>(
            ctx->session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementCount());
        ctx->proto_count = static_cast<int>(
            ctx->session->GetOutputTypeInfo(1).GetTensorTypeAndShapeInfo().GetElementCount());

        print_ort_providers(ctx->uses_cuda);
        warmup_session(ctx);
        return ctx;
    } catch (const std::exception& ex) {
        set_error(error, error_size, ex.what());
        return nullptr;
    }
}

extern "C" void ort_mask_destroy(OrtMaskSession* session) {
    delete session;
}

extern "C" int ort_mask_input_size(const OrtMaskSession* session) {
    return session ? session->input_size : 0;
}

extern "C" int ort_mask_det_count(const OrtMaskSession* session) {
    return session ? session->det_count : 0;
}

extern "C" int ort_mask_proto_count(const OrtMaskSession* session) {
    return session ? session->proto_count : 0;
}

extern "C" int ort_mask_uses_cuda(const OrtMaskSession* session) {
    return session && session->uses_cuda ? 1 : 0;
}

extern "C" int ort_mask_run(OrtMaskSession* session,
                            const float* nchw_input,
                            float* det_output,
                            int det_capacity,
                            float* proto_output,
                            int proto_capacity,
                            char* error,
                            int error_size,
                            OrtMaskRunTimings* timings) {
    if (!session || !nchw_input || !det_output || !proto_output) {
        set_error(error, error_size, "Invalid inference arguments");
        return 0;
    }
    if (det_capacity < session->det_count || proto_capacity < session->proto_count) {
        set_error(error, error_size, "Output buffer too small");
        return 0;
    }

    if (timings) {
        timings->create_input_tensor_ms = 0.0;
        timings->session_run_ms = 0.0;
        timings->copy_outputs_ms = 0.0;
    }

    try {
        using clock = std::chrono::steady_clock;

        const int size = session->input_size;
        const std::array<int64_t, 4> input_shape{1, 3, size, size};

        const auto t0 = clock::now();
        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            mem_info, const_cast<float*>(nchw_input),
            static_cast<size_t>(3) * size * size, input_shape.data(), input_shape.size());
        const auto t1 = clock::now();

        const char* input_names[] = {session->input_name.c_str()};
        auto outputs = session->session->Run(Ort::RunOptions{nullptr},
                                             input_names, &input_tensor, 1,
                                             session->output_name_ptrs.data(),
                                             session->output_name_ptrs.size());
        const auto t2 = clock::now();

        const float* det_ptr = outputs[0].GetTensorData<float>();
        const float* proto_ptr = outputs[1].GetTensorData<float>();
        std::memcpy(det_output, det_ptr, static_cast<size_t>(session->det_count) * sizeof(float));
        std::memcpy(proto_output, proto_ptr, static_cast<size_t>(session->proto_count) * sizeof(float));
        const auto t3 = clock::now();

        if (timings) {
            timings->create_input_tensor_ms =
                std::chrono::duration<double, std::milli>(t1 - t0).count();
            timings->session_run_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            timings->copy_outputs_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        }
        return 1;
    } catch (const std::exception& ex) {
        set_error(error, error_size, ex.what());
        return 0;
    }
}
